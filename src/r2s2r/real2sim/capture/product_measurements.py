"""Measure the three authoring axes of a photographed or scanned object in millimetres."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from r2s2r.real2sim.importers.station_rig import sha256_file


def _positive(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return value


def _board_pose(view, base):
    """Recover the board pose in the camera frame from four ordered corners."""
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    path = base / view["photo"]
    with Image.open(path) as image:
        width, height = ImageOps.exif_transpose(image).size
    sx, sy = (_positive(v, "board edge in mm") for v in view["board_size_mm"])
    world = np.array([[0, 0, 0], [sx, 0, 0], [sx, sy, 0], [0, sy, 0]], dtype=float)
    pixels = np.asarray(view["board_corners_px"], dtype=float)
    if (
        pixels.shape != (4, 2)
        or not np.isfinite(pixels).all()
        or not cv2.isContourConvex(pixels.astype("float32"))
    ):
        raise ValueError("Mark the four board corners in perimeter order on the oriented image")
    focal = _positive(view["focal_px"], "focal length in pixels")
    camera = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    ok, rv, tv = cv2.solvePnP(world, pixels, camera, None)
    if not ok:
        raise ValueError("Cannot determine the board pose from the four corners")
    rotation = cv2.Rodrigues(rv)[0]
    origin = -(rotation.T @ tv.ravel())
    fitted = cv2.projectPoints(world, rv, tv, camera, None)[0].reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((fitted - pixels) ** 2, axis=1))))
    return (
        rotation.T @ np.linalg.inv(camera),
        origin,
        {**view, "photo": path.name, "photo_sha256": sha256_file(path), "reprojection_rms_px": rms},
    )


def _span(transform, origin, item):
    import numpy as np

    ends = np.asarray(item["endpoints_px"], dtype=float)
    height = item.get("above_board_mm", 0)
    if ends.shape != (2, 2) or not np.isfinite(ends).all():
        raise ValueError("A photographed dimension needs two finite pixel coordinates")
    if type(height) not in (float, int) or not math.isfinite(height) or height < 0:
        raise ValueError("above_board_mm must be finite and nonnegative")
    rays = np.c_[ends, np.ones(2)] @ transform.T
    if np.any(np.abs(rays[:, 2]) < 1e-10):
        raise ValueError("Sight ray is parallel to the measurement plane")
    distances = (np.sign(origin[2]) * height - origin[2]) / rays[:, 2]
    if not np.all(distances > 0):
        raise ValueError("Measurement plane lies behind the camera")
    points = origin + rays * distances[:, None]
    return round(float(np.linalg.norm(points[1] - points[0])), 3)


def capture(plan_file: Path) -> dict:
    """Resolve direct, photo-scaled and explicitly inferred width, depth and height."""
    plan = json.loads(plan_file.read_bytes())
    tolerance = _positive(plan["tolerance_mm"], "measurement tolerance")
    poses = {
        key: _board_pose(view, plan_file.parent) for key, view in plan.get("views", {}).items()
    }
    axes = {name: dict(plan["axes"][name]) for name in ("W", "D", "H")}
    for name, axis in axes.items():
        basis = axis["basis"]
        if basis == "scaled_photo":
            transform, origin, _ = poses[axis["view"]]
            axis["mm"] = _span(transform, origin, axis)
        elif basis == "direct_measurement":
            if not isinstance(axis.get("source"), str) or not axis["source"].strip():
                raise ValueError(f"Identify the physical measurement for {name}")
        elif basis == "inferred":
            if not isinstance(axis.get("reason"), str) or not axis["reason"].strip():
                raise ValueError(f"Give the reason for inferring {name}")
        else:
            raise ValueError(f"Unknown measurement basis for {name}: {basis}")
    for name, axis in axes.items():
        if axis["basis"] == "inferred" and "from_axis" in axis:
            source = axes[axis["from_axis"]]
            if source["basis"] == "inferred":
                raise ValueError(f"{name} must reference a measured axis")
            axis["mm"] = source["mm"]
        _positive(axis["mm"], name)
    return {
        "spec": "r2s2r.capture_dimensions/v1",
        "dimensions_mm": [v["mm"] for v in axes.values()],
        "tolerance_mm": tolerance,
        "axes": axes,
        "views": {k: v[2] for k, v in poses.items()},
    }


def ply(scan: Path, selection: Path) -> dict:
    """Project reviewed PLY vertices onto the declared width, depth and height axes."""
    import numpy as np
    import trimesh

    data = selection.read_bytes()
    plan = json.loads(data)
    scale = _positive(plan["mm_per_unit"], "PLY millimetres per source unit")
    tolerance = _positive(plan["tolerance_mm"], "measurement tolerance")
    frame = np.asarray(plan["axes"], dtype=float)
    if frame.shape != (3, 3) or not np.allclose(frame @ frame.T, np.eye(3), atol=1e-6, rtol=0):
        raise ValueError("Define three orthonormal measurement axes in PLY coordinates")
    with scan.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != plan["scan_sha256"]:
            raise ValueError("The reviewed selection refers to a different PLY")
        stream.seek(0)
        cloud = trimesh.load(stream, file_type="ply", process=False)
    points = np.asarray(cloud.vertices)
    if ("vertex_indices" in plan) == ("bounds" in plan):
        raise ValueError("Supply exactly one vertex_indices list or bounds in source coordinates")
    if "vertex_indices" in plan:
        indices = np.asarray(plan["vertex_indices"])
        if (
            indices.ndim != 1
            or indices.dtype.kind not in "iu"
            or indices.size == 0
            or indices.min() < 0
            or indices.max() >= len(points)
            or len(np.unique(indices)) != indices.size
        ):
            raise ValueError("Expected distinct vertex indices within the source PLY")
        points = points[indices]
    else:
        bounds = np.asarray(plan["bounds"], dtype=float)
        if (
            bounds.shape != (2, 3)
            or not np.isfinite(bounds).all()
            or np.any(bounds[0] >= bounds[1])
        ):
            raise ValueError("Expected finite lower and upper XYZ selection bounds")
        points = points[np.all((points >= bounds[0]) & (points <= bounds[1]), axis=1)]
    if len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("Select at least four finite vertices of the object")
    spans = np.ptp(points @ frame.T, axis=0) * scale
    return {
        "spec": "r2s2r.ply_dimensions/v1",
        "scan_sha256": digest.hexdigest(),
        "selection_sha256": hashlib.sha256(data).hexdigest(),
        "selected_vertices": len(points),
        "axes": frame.tolist(),
        "dimensions_mm": [_positive(float(v), "extent") for v in spans],
        "tolerance_mm": tolerance,
    }
