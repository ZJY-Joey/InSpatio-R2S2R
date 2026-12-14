"""Estimate a tapered bin's rectangular hand openings from labelled through-holes."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def checked_apertures(geometry: dict, annotations: dict) -> dict:
    """Validate optional quantitative checks in native phone pixels."""
    import cv2

    checks = {}
    for view, row in annotations["views"].items():
        for name, features in row.get("aperture_checks", {}).items():
            camera = geometry["views"][view]
            if (
                geometry["assets"][name]["kind"] != "open_bin"
                or row.get("sha256") != camera["sha256"]
            ):
                raise ValueError(
                    "aperture checks require an open bin and the registered photograph"
                )
            for feature, spec in features.items():
                end, tol = spec["end"], spec["tolerance_px"]
                if (
                    end not in ("positive_x", "negative_x")
                    or type(tol) not in (float, int)
                    or not np.isfinite(tol)
                    or tol <= 0
                ):
                    raise ValueError("invalid aperture end or pixel tolerance")
                points = np.asarray(row["apertures_px"][name][feature], dtype=float)
                if (
                    points.ndim != 2
                    or points.shape[1] != 2
                    or len(points) < 3
                    or not np.isfinite(points).all()
                    or (points != np.rint(points)).any()
                    or (points < 0).any()
                    or (points >= camera["size"]).any()
                    or cv2.contourArea(points.astype(np.float32)) < 1
                ):
                    raise ValueError("invalid native aperture contour")
                checks[view, name, feature] = (end, float(tol), points)
    for name, asset in geometry["assets"].items():
        for end, handle in asset.get("handle_refinement", {}).items():
            for row in handle["observations"]:
                check = checks.get((row["view"], name, row["feature"]))
                if check is None or check[0] != end or check[1] > row["tolerance_px"]:
                    raise ValueError("inspection lost a fitted opening or widened its tolerance")
    return checks


def _bounds_from_pixels(asset, camera, end, pixels):
    """Intersect the observed rays with both sloped wall faces, in bin coordinates."""
    length, width, height = asset["size_m"]
    x, y, yaw = asset["pose_xy_yaw_rad"]
    base = asset["shape_prior"]["bottom_scale"]
    wall = asset["shape_prior"]["wall_m"]
    c, s = np.cos(yaw), np.sin(yaw)
    world_from_bin = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]])
    optical = np.asarray(camera["optical_from_bases"]) @ world_from_bin
    origin = -optical[:3, :3].T @ optical[:3, 3]
    directions = (
        np.linalg.solve(camera["K"], np.c_[pixels, np.ones(len(pixels))].T).T @ optical[:3, :3]
    )
    sign = 1 if end == "positive_x" else -1
    boundaries = []
    for distance in (length / 2, length / 2 - wall):
        slope = sign * distance * (1 - base) / height
        denominator = directions[:, 0] - slope * directions[:, 2]
        if np.any(np.abs(denominator) < 1e-8):
            raise ValueError("grazing rays cannot constrain the handle")
        depth = (sign * distance * base - origin[0] + slope * origin[2]) / denominator
        if np.any(depth <= 0):
            raise ValueError("aperture is behind the camera")
        hit = origin + depth[:, None] * directions
        z = hit[:, 2] / height
        boundaries.append(np.column_stack((hit[:, 1] / (width * (base + (1 - base) * z)), z)))
    points = np.vstack(boundaries)
    return np.r_[points.min(axis=0), points.max(axis=0)]


def refine_handles(geometry: dict, annotations: dict) -> None:
    """Fit only observed ends. Keep camera, object pose, outer shell and opposite end fixed."""
    checks = checked_apertures(geometry, annotations)
    if not checks:
        raise ValueError("handle refinement needs at least one labelled aperture check")
    estimates = defaultdict(list)
    for (view, name, feature), (end, tolerance, pixels) in checks.items():
        bounds = _bounds_from_pixels(geometry["assets"][name], geometry["views"][view], end, pixels)
        estimates[name, end].append(
            {"view": view, "feature": feature, "bounds": bounds.tolist(), "tolerance_px": tolerance}
        )

    for (name, end), observations in estimates.items():
        asset = geometry["assets"][name]
        shape = asset["shape_prior"]
        limit = 0.5 - shape["corner_radius_fraction"]
        floor = shape["base_m"] / asset["size_m"][2]
        for row in observations:
            left, bottom, right, top = row["bounds"]
            if not (-limit < left < right < limit and floor < bottom < top < 1):
                raise ValueError(f"{name}/{end}: rays do not fit inside the straight end wall")
        left, bottom, right, top = np.median([r["bounds"] for r in observations], axis=0)
        asset.setdefault("handle_refinement", {})[end] = {
            "source": "estimated from visible boundaries on the assumed tapered wall",
            "width_fraction": right - left,
            "center_y_fraction": (right + left) / 2,
            "bottom_fraction": bottom,
            "top_fraction": top,
            "observations": observations,
        }
