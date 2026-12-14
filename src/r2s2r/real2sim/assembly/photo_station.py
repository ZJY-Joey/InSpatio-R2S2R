"""Metric phone-photo registration using calibrated base centres and a fixed camera landmark.

A rectangular table and a vertical divider share dimensions across views. Independently clicked
product corners estimate each footprint, yaw and height after fitting the phone cameras. Pixels
on unseen faces never enter the texture maps. All dimensions inferred here are estimates.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from r2s2r.real2sim.assembly.bin_handles import refine_handles
from r2s2r.real2sim.assembly.station_layer import canonical_frame
from r2s2r.real2sim.calibration.extrinsics import least_squares, look_at
from r2s2r.real2sim.importers.station_rig import load_calibration, sha256_file


def _station_points(params, anchors):
    left, right, near, far, divider_start, height = params
    return {
        **anchors,
        "near_left": [left, near, 0],
        "near_right": [right, near, 0],
        "far_left": [left, far, 0],
        "far_right": [right, far, 0],
        "divider_foot": [left, divider_start, 0],
        "divider_near_top": [left, divider_start, height],
        "divider_far_top": [left, far, height],
    }


def _project(intrinsic, extrinsic, points):
    xyz = np.asarray(points) @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    uvw = xyz @ intrinsic.T
    return uvw[:, :2] / uvw[:, 2:]


def _camera(params, size):
    import cv2

    width, height = size
    f = np.exp(params[6]) * max(size)
    intrinsic = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]])
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = cv2.Rodrigues(params[:3])[0]
    extrinsic[:3, 3] = params[3:6]
    return intrinsic, extrinsic


def _camera_seed(view):
    import cv2

    pose = np.linalg.inv(look_at(view["eye_seed_m"], view["target_seed_m"]))
    # look_at uses the optical (+z forward, +y down) convention.
    return [*cv2.Rodrigues(pose[:3, :3])[0].ravel(), *pose[:3, 3], np.log(0.85)]


def vertices(params, coordinates):
    """World points in the metric frame of the base centres; local z=0 is the support."""
    x, y, yaw, length, width, height = params
    c, s = np.cos(yaw), np.sin(yaw)
    axes = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return np.asarray(coordinates) * [length, width, height] @ axes + [x, y, 0]


def _sample(image, rect):
    x0, y0, x1, y1 = rect
    sample = image[y0:y1, x0:x1]
    if not sample.size:
        raise ValueError("colour sample lies outside the photograph")
    srgb = np.median(sample.reshape(-1, 3), axis=0)[::-1] / 255
    return np.where(srgb < 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).tolist()


def _single_view_predictions(seed, measurements, cameras):
    """Fit each view alone, then score its cuboid in every other fixed phone camera."""
    by_view, transfer = {}, {}
    for source, rows in measurements.items():
        clicks = np.asarray(rows, float)

        def residual(x, cam=cameras[source], points=clicks):
            return _project(*cam, vertices(x, points[:, :3])) - points[:, 3:]

        fitted, _ = least_squares(np.asarray(seed, float), 6, np.add, residual, 4)
        if not np.isfinite(fitted).all() or min(fitted[3:]) <= 0:
            raise ValueError(f"unusable cuboid estimate from {source}")
        by_view[source] = fitted[3:].tolist()
        transfer[source] = {}
        for target, others in measurements.items():
            if target != source:
                points = np.asarray(others, float)
                delta = _project(*cameras[target], vertices(fitted, points[:, :3])) - points[:, 3:]
                transfer[source][target] = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
    return by_view, transfer


def _texture_size(quad):
    pts = np.asarray(quad, np.float32)
    lengths = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    return np.maximum(2, np.rint([max(lengths[0::2]), max(lengths[1::2])]).astype(int))


def _rectification(quad, w, h):
    import cv2

    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    return cv2.getPerspectiveTransform(np.asarray(quad, np.float32), dst)


def _texture(image, quad, path):
    import cv2

    w, h = _texture_size(quad)
    pixels = cv2.warpPerspective(image, _rectification(quad, w, h), (int(w), int(h)))
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f"cannot write {path}")
    return [int(w), int(h)]


def _observed_face(images, views, sources, path, fallback_rgb, photo_dir=None):
    """Rectify visible source regions in priority order. Each texel has one photographic owner."""
    import cv2

    if not 1 <= len(sources) <= 255:
        raise ValueError("an observed face needs 1 to 255 ordered sources")
    quads = []
    for src in sources:
        image = images[src["view"]]
        q = np.asarray(src["quad_px"], np.float32)
        if (
            q.shape != (4, 2)
            or not np.isfinite(q).all()
            or np.any(q < 0)
            or np.any(q > np.array(image.shape[1::-1]) - 1)
            or not cv2.isContourConvex(q)
            or cv2.contourArea(q) < 1
        ):
            raise ValueError(f"invalid face quad in {src['view']}")
        quads.append(q)
    w, h = map(int, np.max([_texture_size(q) for q in quads], axis=0))
    linear = np.asarray(fallback_rgb)[::-1]
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    pixels = np.empty((h, w, 3), np.uint8)
    pixels[:] = np.rint(255 * np.clip(srgb, 0, 1))
    owner = np.zeros((h, w), np.uint8)
    near_white = np.zeros_like(owner) if any("jpeg_material" in s for s in sources) else None
    evidence = []
    for i, (src, q) in enumerate(zip(sources, quads, strict=True), start=1):
        view = src["view"]
        image = images[view]
        transform = _rectification(q, w, h)
        valid = np.ones((h, w), bool)
        if "visible_px" in src:
            poly = np.asarray(src["visible_px"], np.float32)
            if (
                poly.ndim != 2
                or poly.shape[1] != 2
                or len(poly) < 3
                or not np.isfinite(poly).all()
                or np.any(poly < 0)
                or np.any(poly > np.array(image.shape[1::-1]) - 1)
                or cv2.contourArea(poly) < 1
            ):
                raise ValueError(f"invalid visibility polygon in {view}")
            mask = np.zeros(image.shape[:2], np.float32)
            cv2.fillPoly(mask, [np.rint(poly * 16).astype(np.int32)], 1, shift=4)
            # A bilinear sample is admitted only if its full weighted footprint is visible.
            valid = cv2.warpPerspective(mask, transform, (w, h)) == 1
        observed = cv2.warpPerspective(image, transform, (w, h))
        source_record = dict(src)
        source_record.pop("material_estimate", None)
        if near_white is not None:
            near_white[valid] = np.all(observed[valid] >= 250, axis=1) * 255
        if "jpeg_material" in src:
            from r2s2r.real2sim.assembly.jpeg_material import estimate_panel_material

            if photo_dir is None:
                raise ValueError("JPEG estimation needs the original photograph and ICC profile")
            observed, receipt = estimate_panel_material(
                photo_dir / views[view]["file"], image, q, transform, (w, h), src["jpeg_material"]
            )
            source_record["material_estimate"] = receipt
        pixels[valid] = observed[valid]
        owner[valid] = i
        evidence.append(
            {
                **source_record,
                "photo_sha256": views[view]["sha256"],
                "native_edge_span_px": _texture_size(q).tolist(),
                "projected_area_px2": cv2.contourArea(q),
            }
        )
    if not owner.any():
        raise ValueError(f"no observed pixels for {path.name}")
    for i, entry in enumerate(evidence, start=1):
        entry["assigned_texels"] = int(np.count_nonzero(owner == i))
    mask_path = path.with_suffix(".sources.png")
    for file, raster in ((path, pixels), (mask_path, owner)):
        if not cv2.imwrite(str(file), raster):
            raise OSError(f"cannot write {file}")
    diagnostics = {}
    if near_white is not None:
        flag = path.with_suffix(".near-white.png")
        if not cv2.imwrite(str(flag), near_white):
            raise OSError(f"cannot write {flag.name}")
        diagnostics = {
            "near_white_mask": flag.name,
            "near_white_sha256": sha256_file(flag),
            "near_white_texels": int(np.count_nonzero(near_white)),
        }
    return {
        **diagnostics,
        "pixels": [w, h],
        "sources": evidence,
        "sha256": sha256_file(path),
        "source_map": mask_path.name,
        "source_map_sha256": sha256_file(mask_path),
        "unobserved_texels": int(np.count_nonzero(owner == 0)),
    }


def _photo_inputs(folder, views, closeups):
    """Keep texture-only photographs out of the metric camera fit."""
    import cv2

    if closeups.keys() & views.keys():
        raise ValueError("texture-only photographs need distinct view names")
    images = {}
    for name, view in {**views, **closeups}.items():
        file = folder / view["file"]
        if sha256_file(file) != view["sha256"]:
            raise ValueError(f"photo digest mismatch: {name}")
        images[name] = cv2.imread(str(file))
        if images[name] is None:
            raise ValueError(f"unreadable photograph: {file}")
    return {name: images[name] for name in views}, images


def fit_photos(
    annotation: Path,
    calibration: Path,
    simulation: Path,
    out: Path,
    *,
    aperture_annotation: Path | None = None,
) -> dict:
    """Fit shared phone cameras, table geometry and cuboids.

    Optional head_landmark_optical_m locates an observable point relative to the optical
    centre. Each table_edges entry gives two station-point names and actual pixel samples
    along their line. Only normal error constrains an edge; cropped corners need no clicks.
    Cross-view corner RMS holds out the product clicks, conditional on both fitted cameras.
    """
    import cv2

    if aperture_annotation is not None and (out / "fit.json").exists():
        raise FileExistsError("refine handles into a new photo-fit output directory")
    data = json.loads(annotation.read_text())
    config = json.loads(simulation.read_text())
    rig = load_calibration(calibration)
    t = canonical_frame(rig.bases)
    anchors = {f"{side}_base": (t @ base)[:3, 3] for side, base in rig.bases.items()}
    head = t @ rig.cameras[rig.fixed_camera].pose
    # The annotated housing landmark can differ from the hidden colour optical centre.
    offset = np.asarray(data.get("head_landmark_optical_m", [0.0, 0.0, 0.0]), float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("head_landmark_optical_m must be a finite three-vector")
    anchors["head"] = head[:3, 3] + head[:3, :3] @ offset
    views = data["views"]
    closeups = data.get("texture_views", {})
    images, texture_images = _photo_inputs(annotation.parent, views, closeups)
    texture_views = {**views, **closeups}
    sizes = {k: im.shape[1::-1] for k, im in images.items()}
    seeds = [_camera_seed(v) for v in views.values()]
    initial = np.concatenate([data["station_seed_m"], *seeds])

    def cameras(params):
        return {k: _camera(params[6 + 7 * i : 13 + 7 * i], sizes[k]) for i, k in enumerate(views)}

    def residual(params):
        table = _station_points(params[:6], anchors)
        cams = cameras(params)
        errors = []
        for k, v in views.items():
            errors.extend(
                _project(*cams[k], [table[n] for n in v["anchors_px"]])
                - list(v["anchors_px"].values())
            )
            for edge in v.get("table_edges", []):
                a, b = _project(*cams[k], [table[n] for n in edge["endpoints"]])
                normal = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
                distances = (np.asarray(edge["pixels"]) - a) @ normal
                errors.extend(distances[:, None] * normal)
        return np.asarray(errors)

    params, _ = least_squares(initial, len(initial), np.add, residual, 6)
    cams = cameras(params)
    left, right, near, far, start, height = params[:6]
    if right <= left or far <= near or height <= 0:
        raise ValueError("phone solution has non-physical table extents")
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "r2s2r.phone_station/v1",
        "calibration_sha256": sha256_file(calibration),
        "annotation_sha256": sha256_file(annotation),
        "geometry_source": "prior/estimated from phone pixels and the calibrated base separation",
        "metric_uncertainty": data["metric_uncertainty"],
        "station_parameters_m": params[:6].tolist(),
        "head_landmark_optical_m": offset.tolist(),
        "world_from_bases_frame": np.linalg.inv(t).tolist(),
        "origin_in_bases_m": config.get("collect", {}).get("origin_in_bases_m", [0, 0]),
        "views": {},
        "assets": {},
    }
    if closeups:
        report["texture_views"] = {
            name: {"sha256": view["sha256"], "size": list(texture_images[name].shape[1::-1])}
            for name, view in closeups.items()
        }
    for k, view in views.items():
        err = _project(
            *cams[k], [_station_points(params[:6], anchors)[n] for n in view["anchors_px"]]
        ) - list(view["anchors_px"].values())
        report["views"][k] = {
            "sha256": view["sha256"],
            "size": list(sizes[k]),
            "K": cams[k][0].tolist(),
            "optical_from_bases": cams[k][1].tolist(),
            "anchor_residuals_px": dict(zip(view["anchors_px"], err.tolist(), strict=True)),
            "anchor_rms_px": float(np.sqrt(np.mean(np.sum(err**2, axis=1)))),
        }
    appearance = data["appearance"]
    config["lights"] = dict(appearance["lights"])

    def colour(key):
        view, rect = appearance["samples"][key]
        return _sample(images[view], rect)

    def fixture(spec):
        centre = np.asarray(spec["offset_m"], float).copy()
        if spec.get("anchor") == "head":
            centre += head[:3, 3]
        centre[:2] -= report["origin_in_bases_m"]
        return {
            "name": spec["name"],
            "size_m": spec["size_m"],
            "centre_m": centre.tolist(),
            "rgb": colour(spec["sample"]),
        }

    report["visual_fixtures"] = [fixture(s) for s in appearance.get("fixtures", [])]

    config["robot"]["looks"] = [
        {
            **{k: rule[k] for k in ("prim", "material") if k in rule},
            "diffuse": colour(rule["sample"]),
        }
        for rule in appearance.get("robot_rules", [])
    ]
    config["robot"]["looks_source"] = "Diffuse samples from the input phone photographs."
    config["table"].update(
        frame="bases",
        corners_m=[[left, near], [right, near], [right, far], [left, far]],
        notes="Phone fit; friction and thickness are priors.",
    )
    back = appearance["backdrop"]
    config["surroundings"] = {
        "floor_rgb": colour("floor"),
        "panels": [
            {"foot_m": [[left, start], [left, far]], "height_m": height, "rgb": colour("divider")},
            {
                "foot_m": [[left - back["overhang_m"], far], [right + back["overhang_m"], far]],
                "height_m": back["height_m"],
                "rgb": colour("backdrop"),
            },
        ],
    }
    view, quad = appearance["wood_crop"]
    intrinsic, extrinsic = cams[view]
    origin = np.linalg.inv(extrinsic)[:3, 3]
    ray = extrinsic[:3, :3].T @ np.linalg.solve(intrinsic, [*np.mean(quad, axis=0), 1])
    centre = origin - origin[2] * ray / ray[2]
    dx, dy = np.asarray(appearance["wood_span_prior_m"]) / 2
    corners = centre + np.array([[-dx, -dy, 0], [dx, -dy, 0], [dx, dy, 0], [-dx, dy, 0]])
    quad = _project(intrinsic, extrinsic, corners)
    size = _texture(images[view], quad, out / "wood-patch.png")
    tile = cv2.imread(str(out / "wood-patch.png"))
    repeat = np.ceil(np.array([right - left, far - near]) / appearance["wood_span_prior_m"]).astype(
        int
    )
    tiled = np.tile(
        np.vstack([np.hstack([tile, tile[:, ::-1]]), np.hstack([tile[::-1], tile[::-1, ::-1]])]),
        (max(1, repeat[1] // 2), max(1, repeat[0] // 2), 1),
    )
    cv2.imwrite(str(out / "table.png"), tiled)
    report["wood_crop_resolution"] = size
    (out / "simulation.json").write_text(json.dumps(config, indent=2))
    for name, asset in data["assets"].items():
        measurements = asset["points"]

        def object_errors(x, selected=measurements):
            return np.vstack(
                [
                    _project(*cams[k], vertices(x, [row[:3] for row in rows]))
                    - np.array([row[3:] for row in rows])
                    for k, rows in selected.items()
                ]
            )

        fitted, _ = least_squares(np.array(asset["seed"], float), 6, np.add, object_errors, 4)
        if np.min(fitted[3:]) <= 0:
            raise ValueError(f"invalid dimensions for {name}")
        folder = out / name
        folder.mkdir(exist_ok=True)
        entry = {
            "kind": asset["kind"],
            "pose_xy_yaw_rad": fitted[:3].tolist(),
            "size_m": fitted[3:].tolist(),
            "rgb": colour(asset["sample"]),
            "physics": asset["physics"],
            "shape_prior": asset.get("shape_prior", {}),
            "corner_rms_px": float(np.sqrt(np.mean(np.sum(object_errors(fitted) ** 2, axis=1)))),
            "textures": {},
        }
        entry["size_by_view_m"], entry["cross_view_corner_rms_px"] = _single_view_predictions(
            asset["seed"], measurements, cams
        )
        entry["size_uncertainty"] = (
            "View-to-view sensitivity conditional on fitted camera poses; not a measured tolerance."
        )
        for face, source in asset.get("textures", {}).items():
            path = folder / f"{face}.png"
            if isinstance(source, dict):
                info = _observed_face(
                    texture_images,
                    texture_views,
                    source["sources"],
                    path,
                    entry["rgb"],
                    annotation.parent,
                )
            else:
                k, quad = source
                info = {"pixels": _texture(texture_images[k], quad, path), "view": k}
            entry["textures"][face] = {"file": path.relative_to(out).as_posix(), **info}
        report["assets"][name] = entry
    if aperture_annotation is not None:
        refine_handles(report, json.loads(aperture_annotation.read_text()))
        report["aperture_annotation_sha256"] = sha256_file(aperture_annotation)
    (out / "fit.json").write_text(json.dumps(report, indent=2))
    return report


def describe_photo_station(
    fit: Path, calibration: Path, urdf: Path, usd: Path, aliases: dict[str, str], out: Path
) -> Path:
    """Join the photo appearance and newly solved rigid rig; keep all source hashes."""
    from r2s2r.real2sim.assembly.station_layer import describe
    from r2s2r.real2sim.importers.station_rig import relative

    data = json.loads(fit.read_text())
    if sha256_file(calibration) != data["calibration_sha256"]:
        raise ValueError("phone fit was scaled against a different station calibration")
    rig = load_calibration(calibration)
    descriptions = dict.fromkeys(rig.bases, urdf)
    rig = load_calibration(calibration, descriptions)
    config = json.loads((fit.parent / "simulation.json").read_text())
    config.setdefault("collect", {})["constructor_aliases"] = aliases
    out.mkdir(parents=True, exist_ok=True)
    station = describe(
        rig,
        config,
        descriptions,
        dict.fromkeys(rig.bases, usd),
        out,
        table_texture=relative(fit.parent / "table.png", out),
    )
    station["source"].update(
        phone_fit_sha256=sha256_file(fit), photos={k: v["sha256"] for k, v in data["views"].items()}
    )
    if data.get("texture_views"):
        station["source"]["texture_photos"] = {
            name: view["sha256"] for name, view in data["texture_views"].items()
        }
    station["visual_fixtures"] = data.get("visual_fixtures", [])
    result = out / "station.json"
    result.write_text(json.dumps(station, indent=2))
    return result
