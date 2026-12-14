"""Validation of a PiPER station calibration (numpy; OpenCV only for the overlay images).

- Reprojection errors of every camera on the fit, holdout and repeat captures; only the fit
  captures were fitted. For the wrist cameras also in millimetres: how far the arm's chain puts
  the part of a board a view shows from where the wrist camera itself sees it.
- With several boards: every board in turn kept out of the arms' fits (the front camera still
  places it), to see how well the arms predict a part of the table they were not fitted to.
- Physical checks against the station drawing (`stations/piper_dual/station.json`). Review
  thresholds are this module's own choice (``REVIEW``), not specifications.
- The noise floor of the recordings: frame-to-frame jitter of a corner in a static view, and the
  scatter of repeated arrivals at one pose, in pixels and in measured joint angles.
- Overlay images of measured and reprojected corners.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from r2s2r.real2sim.calibration import extrinsics as ex
from r2s2r.real2sim.calibration.charuco import normalise

REPORT_SPEC = "r2s2r.piper_calibration_report/v0"
SPLITS = {"fit": ex.FIT_KINDS, "holdout": ("holdout",), "repeat": ("repeat",)}
REVIEW = {
    "base_separation_mm": 10.0,
    "base_height_difference_mm": 5.0,
    "base_tilt_deg": 1.0,
    "base_relative_yaw_deg": 1.0,
    "board_shift_px": 1.0,  # a board that moved between captures shifts in the front views
}
SHIFT_MIN_CORNERS = 8  # a board's own pose in one view needs this many of its corners
D435_COLOR_IN_BODY_MM = (0.0, 15.0, 0.0)  # realsense2_description, nominal extrinsics
OVERLAY_GAIN = 10.0
VERDICT_LIMITS = {
    "front_holdout_warn_px": 1.0,
    "front_holdout_fail_px": 3.0,
    "wrist_holdout_warn_mm": 5.0,
    "wrist_holdout_fail_mm": 15.0,
    "hand_eye_translation_warn_mm": 8.0,
    "hand_eye_rotation_warn_deg": 4.0,
    "offset_improvement_ratio": 0.30,
}


def _r(x, n: int = 3) -> float:
    return round(float(x), n)


def urdf_preflight(urdf: Path, packages: dict[str, Path], recordings: list[Path]) -> dict:
    """Check the vendor meshes and the joint order in each capture session before solving."""
    from r2s2r.real2sim.calibration.tour import Chain, sha256_file
    from r2s2r.real2sim.importers.robot_description import audit_urdf_assets

    before = sha256_file(urdf)
    audit = audit_urdf_assets(urdf, packages)
    chain = Chain.load(urdf)
    sessions = {}
    for folder in recordings:
        session = json.loads((folder / "session.json").read_text())
        if tuple(session["joints"]) != chain.joints:
            raise ValueError(f"{folder.name}: recorded joint order differs from the URDF")
        sessions[folder.name] = sha256_file(folder / "session.json")
    after = sha256_file(urdf)
    if before != after:
        raise ValueError("vendor description changed during preflight")
    return {
        **audit,
        "sha256": after,
        "base": chain.base,
        "wrist": chain.wrist,
        "camera_link": chain.tip,
        "joints": list(chain.joints),
        "recording_sessions_sha256": sessions,
    }


def error_stats(e) -> dict:
    e = np.asarray(e, float)
    if not len(e):
        return {"corners": 0}
    return {
        "corners": len(e),
        "rms_px": _r(np.sqrt(np.mean(e**2))),
        "median_px": _r(np.median(e)),
        "p95_px": _r(np.percentile(e, 95)),
        "max_px": _r(np.max(e)),
    }


def reprojection(cal: ex.Calibration, observations: dict, chain) -> dict:
    """Errors by camera and split, overall and per view."""
    kmats = ex.intrinsics(observations)
    out: dict = {}
    for role in ex.ROLES:
        out[role] = {}
        for split, kinds in SPLITS.items():
            views = cal.views(observations, role, kinds)
            r = cal.residuals(role, views, kmats[role], chain)
            e = np.linalg.norm(r, axis=1)
            per_view = []
            for i, (label, kind) in enumerate(zip(views.labels, views.kinds, strict=True)):
                m = views.view == i
                shift = r[m].mean(axis=0)
                per_view.append(
                    {
                        "view": label,
                        "kind": kind,
                        **error_stats(e[m]),
                        "mean_shift_px": [_r(shift[0]), _r(shift[1])],
                    }
                )
            out[role][split] = {"views": len(views), **error_stats(e), "per_view": per_view}
            if len(cal.boards) > 1:
                out[role][split]["by_board"] = {
                    name: error_stats(e[views.board == b]) for b, name in enumerate(cal.boards)
                }
    return out


def board_shifts(cal: ex.Calibration, views: ex.CameraViews, kmat, chain) -> list:
    """For every board in every wrist view with enough of its corners: the distance (mm) between
    the middle of the corners seen as the calibration places it in the camera and as the camera
    sees it (the board's own pose in that view alone)."""
    if not len(views):
        return []
    cam_from_world = ex.inverse(cal.camera_poses(views.camera, views, chain))
    out = []
    for b in range(len(cal.boards)):
        for v in np.unique(views.view[views.board == b]):
            m = (views.view == v) & (views.board == b)
            if m.sum() < SHIFT_MIN_CORNERS:
                continue
            centre = views.points[m].mean(axis=0)
            seen = ex.view_pose(kmat, views.points[m], views.pixels[m], cal.huber_px)
            placed = cam_from_world[v] @ cal.layout[b]
            d = (placed[:3, :3] - seen[:3, :3]) @ centre + placed[:3, 3] - seen[:3, 3]
            out.append(float(np.linalg.norm(d)) * 1e3)
    return out


def _shift_stats(shifts: list) -> dict:
    if not shifts:
        return {"views": 0}
    return {
        "views": len(shifts),
        "median_mm": _r(np.median(shifts), 2),
        "max_mm": _r(max(shifts), 2),
    }


def accuracy_mm(cal: ex.Calibration, observations: dict, chain) -> dict:
    """``board_shifts`` of each arm's wrist views, by split."""
    observations = normalise(observations)
    kmats = ex.intrinsics(observations)
    return {
        arm: {
            split: _shift_stats(
                board_shifts(cal, cal.views(observations, arm, kinds), kmats[arm], chain)
            )
            for split, kinds in SPLITS.items()
        }
        for arm in ex.ARMS
    }


def cross_board(observations: dict, chain, huber_px: float = 3.0, offsets=None) -> dict:
    """Every board in turn kept out of the arms' fits, while the front camera still places it:
    how well the arms then predict that board, in pixels and in millimetres (``board_shifts``),
    over its fit and holdout views. Empty with fewer than two boards."""
    observations = normalise(observations)
    names = ex.board_names(observations)
    if len(names) < 2:
        return {}
    kmats = ex.intrinsics(observations)
    kinds = (*ex.FIT_KINDS, "holdout")
    out: dict = {}
    for name in names:
        try:
            cal = ex.calibrate(observations, chain, huber_px, offsets, without=name)
        except ValueError as error:  # too few views of the other boards for an arm
            out[name] = {"error": str(error)}
            continue
        out[name] = {}
        for arm in ex.ARMS:
            views = cal.views(observations, arm, kinds, [name])
            e = np.linalg.norm(cal.residuals(arm, views, kmats[arm], chain), axis=1)
            shifts = board_shifts(cal, views, kmats[arm], chain)
            out[name][arm] = {"views": len(views), **error_stats(e), "shift": _shift_stats(shifts)}
    return out


def station_frame(cal: ex.Calibration) -> np.ndarray:
    """World-from-station pose of the station drawing's frame, fitted to the two bases: origin
    midway between them, x toward the right base along the table, z the table normal."""
    return station_frame_of(cal.arms["left"].T_world_base, cal.arms["right"].T_world_base)


def station_frame_of(left_base, right_base) -> np.ndarray:
    """``station_frame`` from the two world-from-base poses."""
    left, right = np.asarray(left_base, float)[:3, 3], np.asarray(right_base, float)[:3, 3]
    x = right - left
    x[2] = 0.0
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, 1.0])
    return ex.make_pose(np.column_stack([x, np.cross(z, x), z]), (left + right) / 2.0)


def _check(value: float, nominal: float, limit: float, unit: str) -> dict:
    return {
        "value": _r(value),
        "nominal": nominal,
        "deviation": _r(value - nominal),
        "review_limit": limit,
        "unit": unit,
        "within": bool(abs(value - nominal) <= limit),
    }


def physical(cal: ex.Calibration, observations: dict, station_path, chain) -> dict:
    """Plausibility of the fitted geometry against the station drawing."""
    observations = normalise(observations)
    station = json.loads(Path(station_path).read_text())
    nominal = {a: np.array(station["arms"][a]["base_xyz"], float) for a in ex.ARMS}
    yaw_nominal = {a: float(station["arms"][a]["base_yaw_deg"]) for a in ex.ARMS}
    bases = {a: cal.arms[a].T_world_base for a in ex.ARMS}
    station_from_world = ex.inverse(station_frame(cal))
    base_in_station = {a: station_from_world @ bases[a] for a in ex.ARMS}
    yaw = {
        a: math.degrees(math.atan2(base_in_station[a][1, 0], base_in_station[a][0, 0]))
        for a in ex.ARMS
    }
    separation = np.linalg.norm(bases["left"][:3, 3] - bases["right"][:3, 3]) * 1e3
    checks = {
        "base_separation_mm": _check(
            separation,
            _r(np.linalg.norm(nominal["left"] - nominal["right"]) * 1e3, 1),
            REVIEW["base_separation_mm"],
            "mm",
        ),
        "base_height_difference_mm": _check(
            (bases["left"][2, 3] - bases["right"][2, 3]) * 1e3,
            0.0,
            REVIEW["base_height_difference_mm"],
            "mm (left minus right, along the table normal)",
        ),
        **{
            f"base_tilt_deg_{a}": _check(
                math.degrees(math.acos(min(1.0, bases[a][2, 2]))),
                0.0,
                REVIEW["base_tilt_deg"],
                "deg between the base z axis and the table normal",
            )
            for a in ex.ARMS
        },
        "base_relative_yaw_deg": _check(
            yaw["left"] - yaw["right"],
            yaw_nominal["left"] - yaw_nominal["right"],
            REVIEW["base_relative_yaw_deg"],
            "deg (left minus right, about the table normal)",
        ),
    }
    # Every camera centre must be above the table.
    lowest = {}
    for role in ex.ROLES:
        views = cal.views(observations, role, tuple(k for s in SPLITS.values() for k in s))
        if len(views):
            lowest[role] = _r(np.min(cal.camera_poses(role, views, chain)[:, 2, 3]) * 1e3, 1)
    body = chain.frames(np.zeros((1, chain.dof)), (chain.wrist, ex.CAMERA_BODY))
    wrist_body = ex.inverse(body[chain.wrist][0]) @ body[ex.CAMERA_BODY][0]
    hand_eye = {}
    nominal_color = np.array(D435_COLOR_IN_BODY_MM, float)
    for a in ex.ARMS:
        optical = ex.inverse(wrist_body) @ cal.arms[a].T_wrist_camera
        origin_mm = optical[:3, 3] * 1e3
        hand_eye[a] = {
            "optical_origin_in_camera_body_mm": [_r(x, 2) for x in origin_mm],
            "nominal_color_origin_mm": list(D435_COLOR_IN_BODY_MM),
            "translation_from_nominal_mm": _r(np.linalg.norm(origin_mm - nominal_color), 2),
            "rotation_from_nominal_optical_deg": _r(
                ex.angle_deg(ex.OPTICAL_IN_BODY.T @ optical[:3, :3])
            ),
        }
    # A board that moved between captures (or recordings) shifts as a whole in the front views.
    seen = cal.views(observations, "front", tuple(k for s in SPLITS.values() for k in s))
    r = cal.residuals("front", seen, ex.intrinsics(observations)["front"], chain)
    for b, name in enumerate(cal.boards):
        shifts = [
            float(np.linalg.norm(r[(seen.view == v) & (seen.board == b)].mean(axis=0)))
            for v in np.unique(seen.view[seen.board == b])
        ]
        checks[f"board_shift_px_{name}"] = _check(
            max(shifts, default=0.0),
            0.0,
            REVIEW["board_shift_px"],
            "px, largest shift of the board as a whole in one front view",
        )
    centres = {}
    for name, pose in zip(cal.boards, cal.layout, strict=True):
        centre = pose[:3, :3] @ ex.world_corners(observations["boards"][name]).mean(axis=0)
        centres[name] = (
            station_from_world[:3, :3] @ (centre + pose[:3, 3]) + station_from_world[:3, 3]
        )
    front = station_from_world @ cal.T_world_front
    pillar = np.array(station["obstacles"]["front_camera_pillar"]["axis_xy"], float)
    axis = front[:3, 2]
    return {
        "checks": checks,
        "all_within_review_limits": all(c["within"] for c in checks.values()),
        "cameras_above_table": {
            "lowest_centre_mm": lowest,
            "ok": all(v > 0 for v in lowest.values()),
        },
        "info": {
            "base_height_above_board_mm": {a: _r(bases[a][2, 3] * 1e3, 2) for a in ex.ARMS},
            "base_yaw_in_station_deg": {a: _r(yaw[a], 2) for a in ex.ARMS},
            "base_yaw_nominal_deg": yaw_nominal,
            "hand_eye_vs_vendor_mount": hand_eye,
            "front_camera_in_station_m": [_r(x, 4) for x in front[:3, 3]],
            "front_camera_from_pillar_axis_m": _r(np.linalg.norm(front[:2, 3] - pillar), 4),
            "front_camera_pitch_down_deg": _r(math.degrees(math.asin(-axis[2])), 2),
            "board_centre_in_station_m": [_r(x, 4) for x in centres[cal.boards[0]]],
            "board_centres_in_station_m": {
                name: [_r(x, 4) for x in centre] for name, centre in centres.items()
            },
        },
    }


def noise(observations: dict) -> dict:
    """Noise floor: corner jitter across the frames of a static view, and the scatter of repeated
    arrivals at one pose (pixels of corners every arrival saw; measured joint angles)."""
    views = normalise(observations)["views"]

    def corners(v: dict) -> dict:
        """(board, corner id) -> (pixel, jitter) of one view."""
        return {
            (name, i): (p, j)
            for name, c in v["corners"].items()
            for i, p, j in zip(c["ids"], c["pixels"], c["jitter_px"], strict=True)
        }

    jitter = {}
    for role in ex.ROLES:
        per_view = [
            math.sqrt(float(np.mean(np.square([j for _, j in corners(v).values()]))))
            for v in views
            if v["camera"] == role and corners(v)
        ]
        jitter[role] = {
            "views": len(per_view),
            "median_px": _r(np.median(per_view)) if per_view else None,
            "max_px": _r(np.max(per_view)) if per_view else None,
        }
    groups: dict = {}
    for v in views:
        if v["kind"] == "repeat":
            groups.setdefault((v["arm"], v["id"], v["camera"]), []).append(v)
    repeat = []
    for (arm, gid, role), members in sorted(groups.items()):
        common = sorted(set.intersection(*(set(corners(m)) for m in members)))
        entry = {"arm": arm, "id": gid, "of": members[0]["of"], "camera": role}
        entry["arrivals"] = len(members)
        q = np.degrees(np.array([m["q_rad"] for m in members]))
        sign = np.array([m["direction"] for m in members])
        entry["joint_scatter_deg"] = _r(np.max(np.std(q, axis=0)), 4)
        if len(common) >= 4:
            px = np.array([[corners(m)[c][0] for c in common] for m in members])
            entry["corners"] = len(common)
            entry["pixel_scatter_px"] = _r(np.sqrt(np.mean(np.sum((px - px.mean(0)) ** 2, -1))))
            if {"+", "-"} <= set(sign):
                d = px[sign == "+"].mean(0) - px[sign == "-"].mean(0)
                entry["direction_offset_px"] = _r(np.sqrt(np.mean(np.sum(d**2, -1))))
                dq = q[sign == "+"].mean(0) - q[sign == "-"].mean(0)
                entry["direction_offset_deg"] = [_r(x, 4) for x in dq]
        repeat.append(entry)
    return {"frame_jitter": jitter, "repeat_arrivals": repeat}


def summary(reproj: dict) -> dict:
    return {
        role: {split: reproj[role][split].get("rms_px") for split in SPLITS} for role in ex.ROLES
    }


def overlays(cal: ex.Calibration, observations: dict, chain, out_dir, split="holdout") -> dict:
    """Measured (green) and reprojected (red) corners on the first frame of every ``split`` view,
    with the error drawn ``OVERLAY_GAIN`` times longer (yellow); one contact sheet per camera."""
    import cv2

    out_dir = Path(out_dir)
    roots = {Path(r["path"]).name: Path(r["path"]) for r in observations["recordings"]}
    kmats = ex.intrinsics(observations)
    written: dict = {}
    for role in ex.ROLES:
        views = cal.views(observations, role, SPLITS[split])
        if not len(views):
            continue
        r = cal.residuals(role, views, kmats[role], chain)
        folder = out_dir / split / role
        folder.mkdir(parents=True, exist_ok=True)
        tiles, paths = [], []
        for i, (label, image) in enumerate(zip(views.labels, views.images, strict=True)):
            session, relative = image.split("/", 1)
            img = cv2.imread(str(roots[session] / relative))
            if img is None:
                raise FileNotFoundError(roots[session] / relative)
            m = views.view == i
            _draw(cv2, img, views.pixels[m], r[m], f"{label}  [{role}, {split}]")
            path = folder / f"{label.replace('/', '__')}.png"
            cv2.imwrite(str(path), img)
            tiles.append(img)
            paths.append(str(path))
        sheet = out_dir / f"{split}_{role}.png"
        cv2.imwrite(str(sheet), _sheet(cv2, tiles))
        written[role] = {"sheet": str(sheet), "views": paths}
    return written


def _draw(cv2, img, measured, error, title: str) -> None:
    s = 16  # sub-pixel drawing: coordinates in 1/16 px

    def pt(p):
        return round(float(p[0]) * s), round(float(p[1]) * s)

    aa = cv2.LINE_AA
    for p, d in zip(measured, error, strict=True):
        cv2.line(img, pt(p), pt(p + OVERLAY_GAIN * d), (0, 230, 255), 2, aa, 4)
        cv2.line(img, pt(p), pt(p + d), (40, 40, 255), 1, aa, 4)
        cv2.circle(img, pt(p), 5 * s, (60, 220, 60), 1, aa, 4)
        cv2.circle(img, pt(p + d), 2 * s, (40, 40, 255), -1, aa, 4)
    e = np.linalg.norm(error, axis=1)
    text = (
        f"corners {len(e)}  RMS {np.sqrt(np.mean(e**2)):.2f} px  max {e.max():.2f} px",
        f"green measured, red reprojected, yellow error x{OVERLAY_GAIN:g}",
    )
    cv2.rectangle(img, (0, 0), (img.shape[1], 52), (0, 0, 0), -1)
    for k, line in enumerate((title, *text)):
        cv2.putText(img, line, (6, 15 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255))


def _sheet(cv2, tiles, columns: int = 4):
    h, w = tiles[0].shape[0] // 2, tiles[0].shape[1] // 2
    rows = math.ceil(len(tiles) / columns)
    sheet = np.zeros((rows * h, min(columns, len(tiles)) * w, 3), np.uint8)
    for k, tile in enumerate(tiles):
        r, c = divmod(k, columns)
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = cv2.resize(
            tile, (w, h), interpolation=cv2.INTER_AREA
        )
    return sheet


def urdf_self_check(
    cal: ex.Calibration,
    observations: dict,
    urdf_path: str | Path,
    chain,
    out_dir: str | Path | None = None,
    packages: dict[str, str | Path] | None = None,
) -> dict:
    """Fast offline sanity check of the calibrated wrist hand-eye against the URDF's own distal
    geometry (zero simulator dependency).

    Projects any distal links below ``chain.wrist`` that have resolvable STL/box collision meshes
    into one captured wrist frame per arm (at their open-limit pose when prismatic limits exist,
    plus zero pose when limits are absent) and saves an overlay PNG if ``out_dir`` is given.
    """
    from r2s2r.real2sim.importers.robot_description import Description

    observations = normalise(observations)
    desc = Description(urdf_path, packages=packages)
    distal_joints = desc.movable_below(chain.wrist)
    distal_links = [j.child for j in distal_joints]
    # Collect distal collision triangles if meshes are present on disk.
    meshes_available = True
    triangles_by_link: dict[str, np.ndarray] = {}
    mesh_note = None
    for link in distal_links:
        try:
            triangles_by_link[link] = desc.collision_triangles(link)
        except (FileNotFoundError, ValueError) as exc:
            meshes_available = False
            mesh_note = str(exc)
            triangles_by_link = {}
            break

    # Compute distal links in wrist frame at their outer limit (typical open gripper during tour).
    values: dict[str, np.ndarray] = {}
    for j in distal_joints:
        target = 0.0
        if j.limits is not None:
            lo, hi = j.limits
            target = hi if abs(hi) >= abs(lo) else lo
        values[j.name] = np.array([target], float)
    wrist_pose = desc.pose(chain.wrist, values, 1)[0]
    wrist_inv = ex.inverse(wrist_pose)
    tris_in_wrist: list[np.ndarray] = []
    for link, tris in triangles_by_link.items():
        rel = wrist_inv @ desc.pose(link, values, 1)[0]
        pts = tris.reshape(-1, 3) @ rel[:3, :3].T + rel[:3, 3]
        tris_in_wrist.append(pts.reshape(-1, 3, 3))
    combined = np.concatenate(tris_in_wrist) if tris_in_wrist else np.zeros((0, 3, 3))
    max_reach_mm = (
        _r(float(np.max(np.linalg.norm(combined.reshape(-1, 3), axis=1))) * 1e3, 1)
        if len(combined)
        else None
    )
    max_z_mm = _r(float(np.max(combined[:, :, 2])) * 1e3, 1) if len(combined) else None

    roots = {Path(r["path"]).name: Path(r["path"]) for r in observations.get("recordings", [])}
    kmats = ex.intrinsics(observations)
    arms_out: dict[str, dict] = {}
    for arm in ex.ARMS:
        entry: dict = {"distal_links": distal_links, "meshes_available": meshes_available}
        if not meshes_available:
            entry["note"] = mesh_note or "no distal collision meshes resolved"
            arms_out[arm] = entry
            continue
        views = cal.views(observations, arm, ("holdout",))
        if not len(views):
            views = cal.views(observations, arm, ex.FIT_KINDS)
        if not len(views) or not len(combined):
            entry["note"] = "no wrist view or distal geometry available"
            arms_out[arm] = entry
            continue
        kmat = kmats[arm]
        cam_meta = observations["cameras"][arm]
        width, height = int(cam_meta["width"]), int(cam_meta["height"])
        cam_from_wrist = ex.inverse(cal.arms[arm].T_wrist_camera)
        pts = combined.reshape(-1, 3) @ cam_from_wrist[:3, :3].T + cam_from_wrist[:3, 3]
        tri_cam = pts.reshape(-1, 3, 3)
        valid = (tri_cam[:, :, 2] > 0.02).all(axis=1)
        tri_cam = tri_cam[valid]
        entry["view"] = views.labels[0]
        if not len(tri_cam):
            entry["projected_pixels"] = 0
            arms_out[arm] = entry
            continue
        import cv2

        uv = np.einsum("nij,kj->nik", tri_cam, kmat)
        u = uv[:, :, 0] / uv[:, :, 2]
        v = uv[:, :, 1] / uv[:, :, 2]
        mask = np.zeros((height, width), dtype=np.uint8)
        in_view = ((u >= -50) & (u < width + 50) & (v >= -50) & (v < height + 50)).any(axis=1)
        polys = np.stack([u[in_view], v[in_view]], axis=-1).round().astype(np.int32)
        for poly in polys:
            cv2.fillConvexPoly(mask, poly, 255)
        ys, xs = np.nonzero(mask)
        entry["projected_pixels"] = len(xs)
        entry["projected_bbox_px"] = (
            [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None
        )
        if out_dir is not None and views.images:
            session, relative = views.images[0].split("/", 1)
            img_path = roots.get(session, Path()) / relative
            img = cv2.imread(str(img_path)) if img_path.is_file() else None
            if img is not None:
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cnts, -1, (255, 0, 255), 2)
                cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
                cv2.putText(
                    img,
                    f"{arm} URDF distal check ({views.labels[0]})  magenta=URDF open limit",
                    (6, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (255, 255, 255),
                )
                folder = Path(out_dir)
                folder.mkdir(parents=True, exist_ok=True)
                overlay_path = folder / f"urdf_self_check_{arm}.png"
                cv2.imwrite(str(overlay_path), img)
                entry["overlay"] = str(overlay_path)
        arms_out[arm] = entry
    return {
        "urdf": str(urdf_path),
        "distal_links": distal_links,
        "distal_max_reach_mm": max_reach_mm,
        "distal_max_z_from_wrist_mm": max_z_mm,
        "arms": arms_out,
    }


def verdict(report: dict) -> dict:
    """Three-tier acceptance summary (PASS / WARN / FAIL) with actionable recommendations."""
    rigid = report["models"]["rigid"]
    candidate = report["models"].get("candidate")
    phys = rigid["physical"]
    out_of_limits: list[dict] = []
    failures: list[str] = []
    warnings: list[str] = []
    recommendations: list[str] = []

    if not phys["cameras_above_table"]["ok"]:
        failures.append(
            f"camera centre at or below table plane: {phys['cameras_above_table']['lowest_centre_mm']}"
        )
        recommendations.append(
            "Check camera bindings, board layout and URDF joint sign conventions."
        )

    for key, check in phys["checks"].items():
        if check["within"]:
            continue
        out_of_limits.append(
            {
                "check": key,
                "value": check["value"],
                "nominal": check["nominal"],
                "deviation": check["deviation"],
                "review_limit": check["review_limit"],
                "unit": check["unit"],
            }
        )
        if key.startswith("board_shift_px_"):
            failures.append(
                f"{key}={check['value']} px exceeds {check['review_limit']} px (board moved during capture)"
            )
            recommendations.append("Tape boards flat so they do not shift, then recapture.")
        else:
            warnings.append(
                f"{key}={check['value']} (nominal {check['nominal']} +- {check['review_limit']})"
            )

    front_holdout = rigid["summary"]["front"].get("holdout")
    if front_holdout is not None:
        if front_holdout > VERDICT_LIMITS["front_holdout_fail_px"]:
            failures.append(
                f"front holdout RMS {front_holdout} px > {VERDICT_LIMITS['front_holdout_fail_px']} px"
            )
        elif front_holdout > VERDICT_LIMITS["front_holdout_warn_px"]:
            warnings.append(
                f"front holdout RMS {front_holdout} px > {VERDICT_LIMITS['front_holdout_warn_px']} px"
            )

    acc = rigid.get("accuracy_mm") or {}
    cand_acc = (candidate or {}).get("accuracy_mm") or {}
    hand_eye = phys["info"].get("hand_eye_vs_vendor_mount") or {}
    for arm in ex.ARMS:
        hold = acc.get(arm, {}).get("holdout", {})
        med = hold.get("median_mm")
        if med is not None:
            if med > VERDICT_LIMITS["wrist_holdout_fail_mm"]:
                failures.append(
                    f"{arm} wrist holdout median {med} mm > {VERDICT_LIMITS['wrist_holdout_fail_mm']} mm"
                )
            elif med > VERDICT_LIMITS["wrist_holdout_warn_mm"]:
                warnings.append(
                    f"{arm} wrist holdout median {med} mm > {VERDICT_LIMITS['wrist_holdout_warn_mm']} mm"
                )
        he = hand_eye.get(arm) or {}
        t_mm = he.get("translation_from_nominal_mm")
        r_deg = he.get("rotation_from_nominal_optical_deg")
        if (t_mm is not None and t_mm > VERDICT_LIMITS["hand_eye_translation_warn_mm"]) or (
            r_deg is not None and r_deg > VERDICT_LIMITS["hand_eye_rotation_warn_deg"]
        ):
            warnings.append(
                f"{arm} hand-eye deviates from URDF nominal mount by {t_mm} mm / {r_deg} deg"
            )
            recommendations.append(
                f"{arm} arm: inspect wrist camera mount, distal URDF flange/link lengths and joint zero calibration."
            )
        if candidate is not None and med is not None and med > 0.0:
            c_med = cand_acc.get(arm, {}).get("holdout", {}).get("median_mm")
            if (
                c_med is not None
                and (med - c_med) / med >= VERDICT_LIMITS["offset_improvement_ratio"]
            ):
                offs = candidate["joint_offsets_deg"][arm]
                nonzero = ", ".join(
                    f"J{i + 1} {v:+.2f} deg" for i, v in enumerate(offs) if abs(v) >= 0.05
                )
                pct = round(100.0 * (med - c_med) / med)
                warnings.append(
                    f"{arm} arm: static joint offsets ({nonzero}) reduce wrist holdout by {pct}% "
                    f"({med} -> {c_med} mm)"
                )
                recommendations.append(
                    f"{arm} arm: check hardware zero calibration ({nonzero}); if hardware cannot be "
                    "re-zeroed, inspect calibration_candidate.json as a visual diagnostic."
                )

    status = "FAIL" if failures else ("WARN" if warnings else "PASS")
    dedup_recs = list(dict.fromkeys(recommendations))
    return {
        "status": status,
        "out_of_review_limits": out_of_limits,
        "failures": failures,
        "warnings": warnings,
        "recommendations": dedup_recs,
    }


def markdown(report: dict) -> str:
    """A short human-readable summary of ``report``."""
    models = report["models"]
    names = list(models)
    seen = report["observations"]
    oblique = ""
    if seen.get("max_incidence_deg") is not None:
        oblique = (
            f"; {seen['oblique']} times a board was left out of a view, seen at more than "
            f"{seen['max_incidence_deg']:g} deg from its normal"
        )
    lines = [
        "# PiPER station calibration report",
        "",
        f"- Created (UTC): {report['created_utc']}",
        f"- Observations: {seen['views']} views ({seen['skipped']} skipped: no board with "
        f"{seen['min_corners']} corners or more that could be used{oblique})",
        "- Fitted on `skeleton` + `fit` captures only; `holdout` and `repeat` are never fitted.",
        "- `rigid` (`calibration.json`) is the default calibration. Any offset model "
        "(`calibration_<model>.json`, `--compare-offsets`) is a diagnostic: an external visual "
        "correction at most, never written back to the URDF or to the arm's joint zeros.",
    ]
    v = report.get("verdict")
    if v:
        lines += ["", f"## Verdict: {v['status']}", ""]
        for item in v.get("failures", []):
            lines.append(f"- **FAIL:** {item}")
        for item in v.get("warnings", []):
            lines.append(f"- **WARN:** {item}")
        for item in v.get("recommendations", []):
            lines.append(f"- **Action:** {item}")
        if not v.get("failures") and not v.get("warnings"):
            lines.append("- All reprojection, physical and mount checks are within review limits.")
    self_check = report.get("urdf_self_check")
    if self_check:
        lines += [
            "",
            "## URDF distal self-check",
            "",
            f"- Distal links below wrist: {self_check.get('distal_links')} "
            f"(max z from wrist: {self_check.get('distal_max_z_from_wrist_mm')} mm)",
        ]
        for arm, info in (self_check.get("arms") or {}).items():
            if info.get("meshes_available"):
                lines.append(
                    f"- {arm}: view `{info.get('view')}`, projected {info.get('projected_pixels')} px, "
                    f"bbox {info.get('projected_bbox_px')}"
                    + (f", overlay `{info['overlay']}`" if info.get("overlay") else "")
                )
            else:
                lines.append(f"- {arm}: skipped ({info.get('note')})")
    lines += [
        "",
        "## Reprojection RMS (px)",
        "",
        "| camera | split | " + " | ".join(names) + " |",
        "|---|---|" + "---|" * len(names),
    ]
    for role in ex.ROLES:
        for split in SPLITS:
            cells = [str(models[n]["summary"][role][split]) for n in names]
            lines.append(f"| {role} | {split} | " + " | ".join(cells) + " |")
    if all("accuracy_mm" in models[n] for n in names):
        lines += [
            "",
            "## Wrist chain accuracy (mm)",
            "",
            "The part of a board a view shows, as the calibration places it in the wrist "
            "camera, against that camera's own view of the board: median (largest) over views.",
            "",
            "| arm | split | " + " | ".join(names) + " |",
            "|---|---|" + "---|" * len(names),
        ]
        for arm in ex.ARMS:
            for split in SPLITS:
                stats = [models[n]["accuracy_mm"][arm][split] for n in names]
                cells = [f"{a['median_mm']} ({a['max_mm']})" if a["views"] else "-" for a in stats]
                lines.append(f"| {arm} | {split} | " + " | ".join(cells) + " |")
    cross = report.get("cross_board") or {}
    if cross:
        lines += [
            "",
            "## Each board kept out of the arms' fits (rigid model)",
            "",
            "The front camera places the board; the arms never saw it. Errors over the board's "
            "fit and holdout views.",
            "",
            "| board | arm | views | RMS px | median mm | largest mm |",
            "|---|---|---|---|---|---|",
        ]
        for board, arms in cross.items():
            if "error" in arms:
                lines.append(f"| {board} | - | - | {arms['error']} | - | - |")
                continue
            for arm, a in arms.items():
                c = a["shift"]
                lines.append(
                    f"| {board} | {arm} | {a['views']} | {a.get('rms_px', '-')} | "
                    f"{c.get('median_mm', '-')} | {c.get('max_mm', '-')} |"
                )
    lines += ["", "## Physical checks", "", "| check | " + " | ".join(names) + " | review |"]
    lines.append("|---|" + "---|" * (len(names) + 1))
    first = models[names[0]]["physical"]["checks"]
    for key, check in first.items():
        cells = []
        for n in names:
            c = models[n]["physical"]["checks"][key]
            cells.append(f"{c['value']} ({'ok' if c['within'] else 'OUT'})")
        lines.append(
            f"| {key} | " + " | ".join(cells) + f" | {check['nominal']} ± {check['review_limit']} |"
        )
    for n in names:
        p = models[n]["physical"]
        lines += [
            "",
            f"### {n}: other geometry",
            "",
            f"- Model per arm: {models[n]['model']}",
            f"- Joint offsets (deg): {models[n]['joint_offsets_deg']}",
            f"- Cameras above the table (lowest centre, mm): {p['cameras_above_table']}",
            f"- Base height above the board plane (mm): {p['info']['base_height_above_board_mm']}",
            f"- Base yaw in the station frame (deg): {p['info']['base_yaw_in_station_deg']}",
            f"- Hand-eye vs vendor mount: {p['info']['hand_eye_vs_vendor_mount']}",
            f"- Front camera in the station frame (m): {p['info']['front_camera_in_station_m']}, "
            f"{p['info']['front_camera_from_pillar_axis_m']} m from the pillar axis",
            f"- Board centres in the station frame (m): {p['info']['board_centres_in_station_m']}",
        ]
    selection = report.get("selection")
    if selection:
        lines += ["", "## Offset candidates: 5-fold CV on the fit captures (RMS px)", ""]
        for arm, result in selection["cv"]["arms"].items():
            cells = ", ".join(f"{k} {v['rms_px']}" for k, v in result.items())
            lines.append(f"- {arm}: {cells}; chosen: {selection['chosen'][arm]}")
        lines.append(f"- Rule: {selection['rule']}")
    n = report["noise"]
    lines += [
        "",
        "## Noise floor",
        "",
        f"- Frame-to-frame corner jitter (median RMS per view, px): "
        f"{ {r: v['median_px'] for r, v in n['frame_jitter'].items()} }",
    ]
    for e in n["repeat_arrivals"]:
        lines.append(
            f"- Repeat {e['arm']} {e['id']} (of {e['of']}), {e['camera']}: "
            f"{e['arrivals']} arrivals, pixel scatter {e.get('pixel_scatter_px')} px, "
            f"+/- offset {e.get('direction_offset_px')} px, "
            f"joint scatter {e['joint_scatter_deg']} deg"
        )
    return "\n".join(lines) + "\n"
