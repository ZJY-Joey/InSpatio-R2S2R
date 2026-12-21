"""Render and check a frozen station without starting physics or controlling a robot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def render() -> dict:
    """Isaac worker, operating in the directory containing preview.json."""
    import cv2
    import omni.replicator.core as rep
    from isaacsim.core.utils.stage import open_stage

    from r2s2r.real2sim.qc.isaac_process import probe

    record = json.loads(Path("preview.json").read_text(encoding="utf-8"))
    rep.orchestrator.set_capture_on_play(False)
    files = []
    for scene in record["scenes"]:
        if not open_stage(str(Path(f"{scene}.usdc").resolve())):
            raise OSError(f"Could not open {scene}")
        products = {}
        for name, view in record["cameras"].items():
            product = rep.create.render_product(view["path"], tuple(view["size"]))
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach(product)
            depth = None
            if scene == "empty" and name != "overview":
                depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
                depth.attach(product)
            products[name] = (product, rgb, depth)
        for _ in range(2):
            rep.orchestrator.step(rt_subframes=5, delta_time=0.0, wait_for_render=True)
        for name, (_, rgb, depth) in products.items():
            image = np.asarray(rgb.get_data())
            if image.ndim != 3 or list(image.shape[1::-1]) != record["cameras"][name]["size"]:
                raise ValueError(f"Unexpected frame dimensions for {name}")
            path = f"{scene}_{name}.png"
            if not image[:, :, :3].any() or not cv2.imwrite(
                path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            ):
                raise OSError(f"Empty or missing render {path}")
            files.append(path)
            if depth is not None:
                edges = depth_edges(np.asarray(depth.get_data()))
                path = f"edges_{name}.png"
                _save(Path(path), edges)
                files.append(path)
        for _, rgb, depth in products.values():
            rgb.detach()
            if depth is not None:
                depth.detach()
        for product, _, _ in products.values():
            product.destroy()
    return {**probe(), "status": "provisional", "files": files}


def depth_edges(depth: np.ndarray) -> np.ndarray:
    """Mark depth jumps above 2 cm for display only. Shadows have no depth jump."""
    distance = np.nan_to_num(depth.squeeze(), nan=0, posinf=0, neginf=0)
    edges = np.zeros_like(distance, dtype=np.uint8)
    edges[:, :-1][np.abs(np.diff(distance, axis=1)) > 0.02] = 255
    edges[:-1][np.abs(np.diff(distance, axis=0)) > 0.02] = 255
    return edges


def stats(observed, predicted) -> dict:
    errors = np.linalg.norm(np.subtract(observed, predicted), axis=1)
    if not len(errors) or not np.isfinite(errors).all():
        raise ValueError("Empty or invalid projection sample")
    return {
        "n": len(errors),
        "rms_px": float(np.sqrt(np.mean(errors**2))),
        "p95_px": float(np.percentile(errors, 95)),
        "max_px": float(errors.max()),
    }


def transfer(source, target, pixels) -> np.ndarray:
    """Ray-plane intersection in the source, reprojection in the other optical camera."""
    from r2s2r.real2sim.assembly.silhouette import on_plane, project

    points = on_plane(*source, pixels, 0)
    uv, depth = project(*target, points)
    if (
        not np.isfinite(points).all()
        or np.any(depth <= 0)
        or np.any(project(*source, points)[1] <= 0)
    ):
        raise ValueError("Grid is outside the camera half-space")
    return uv


def _usd_check(stage, view, points, reference):
    """Test serialized aperture offsets, the camera axes and the actual link hierarchy."""
    from pxr import UsdGeom

    camera = UsdGeom.Camera(stage.GetPrimAtPath(view["path"])).GetCamera(0)
    f = camera.frustum
    clip = np.c_[points, np.ones(len(points))] @ np.array(
        f.ComputeViewMatrix() * f.ComputeProjectionMatrix()
    )
    pixels = (clip[:, :2] / clip[:, 3:] * [1, -1] + 1) * np.array(view["size"]) / 2
    return stats(reference, pixels)["max_px"]


def _polygon(image, points, color):
    import cv2

    cv2.polylines(image, [np.rint(points * 16).astype(np.int32)], True, color, 1, cv2.LINE_AA, 4)


def _overlay(image, camera, table, tag, boxes, observed, predicted, edges):
    import cv2

    from r2s2r.real2sim.assembly.silhouette import project

    if edges is not None:
        image[edges > 0] = (243, 204, 69)
    surface = np.c_[table["corners_m"], np.zeros(4)]
    _polygon(image, project(*camera, surface)[0], (243, 204, 69))
    _polygon(image, project(*camera, tag)[0], (243, 204, 69))
    for box in boxes:
        pose = np.array(box["pose"])
        half = np.array(box["size_m"]) / 2
        corners = np.array([[-1, -1, 1], [-1, 1, 1], [1, 1, 1], [1, -1, 1]]) * half
        top = corners @ pose[:3, :3].T + pose[:3, 3]
        foot = top - pose[:3, 2] * 2 * half[2]
        hull = cv2.convexHull(project(*camera, np.vstack([top, foot]))[0].astype(np.float32))
        if box["name"] in ("Base", "Block"):
            _polygon(image, hull, (201, 95, 254))
        if box["name"] != "Base":
            _polygon(image, project(*camera, top)[0], (201, 95, 254))
    for point, estimated in zip(observed, predicted, strict=True):
        x, y = np.rint(point).astype(int)
        cv2.circle(image, (x, y), 5, (22, 34, 46), 2, cv2.LINE_AA)
        cv2.circle(image, (x, y), 5, (65, 244, 156), 1, cv2.LINE_AA)
        cv2.drawMarker(
            image,
            tuple(np.rint(estimated).astype(int)),
            (12, 89, 255),
            cv2.MARKER_CROSS,
            7,
            1,
            cv2.LINE_AA,
        )
    return image


def _panel(image, title):
    import cv2

    panel = cv2.copyMakeBorder(image, 37, 0, 0, 0, cv2.BORDER_CONSTANT, value=(35, 27, 19))
    cv2.putText(
        panel, title, (13, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (232, 240, 248), 1, cv2.LINE_AA
    )
    return panel


def _save(path, image):
    import cv2

    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def check(handoff: Path, out: Path, rendered: bool) -> dict:
    """Separate the per-image fits from a frozen registration across repeated captures."""
    import csv

    import cv2
    from pxr import Usd

    from r2s2r.real2sim.assembly.silhouette import project
    from r2s2r.real2sim.calibration.ur_snapshot import difference
    from r2s2r.real2sim.importers.station_rig import load_calibration, sha256_file

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    params = read(handoff / "parameters.json")
    reg, preview = read(out / "registration.json"), read(out / "preview.json")
    sim = read(out / "simulation.json")
    rig = load_calibration(out / "calibration.json")
    first = reg["frames"][0]
    intrinsics = [rig.cameras[key].kmat for key in ("front", "arm")]
    names = [sim["cameras"][key] for key in ("front", "arm")]
    fixed = rig.cameras["front"].pose
    base = rig.bases["arm"] @ reg["T_root_base"]
    tool_cam = np.array(reg["T_tool0_carrier"]) @ rig.cameras["arm"].pose
    geometry = params["geometry"]
    first_tag = params["observations"][0]["estimates_for_this_pose"]["T_table_tag"]
    corners = (
        np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])
        * geometry["apriltag"]["provisional_detection_side_m"]
        / 2
    )
    tag = (np.c_[corners, np.ones(4)] @ np.array(first_tag).T)[:, :3]
    report = {
        "spec": "static_projection/v0",
        "status": "provisional",
        "source": first["source"],
        "parents": {
            p.name: sha256_file(p)
            for p in [out / "preview.json", out / "registration.json", handoff / "parameters.json"]
        },
        "limits": "No physical acceptance threshold. Coplanar grid, repeated stationary pose. Object outlines use visual estimates.",
        "usd_numerical_tolerance_px": 0.001,
        "usd_max_error_px": {},
        "frames": [],
    }
    details = []
    for index, (frame, obs) in enumerate(zip(reg["frames"], params["observations"], strict=True)):
        grid = obs["grid_intersections_px"]["holdout"]
        pixels = [np.array(grid[key]) for key in ("opst", "wrist")]
        fit = [
            (intrinsics[0], np.array(frame["T_table_opst"])),
            (intrinsics[1], np.array(frame["T_table_wrist"])),
        ]
        frozen = [(intrinsics[0], fixed), (intrinsics[1], base @ frame["T_base_tool0"] @ tool_cam)]
        nominal = (intrinsics[1], base @ frame["T_base_tool0_nominal"] @ tool_cam)
        entry = {
            "frame_pair": frame["frame_pair"],
            "refit_front_to_wrist": stats(pixels[1], transfer(*fit, pixels[0])),
            "frozen_nominal_front_to_wrist": stats(
                pixels[1], transfer(frozen[0], nominal, pixels[0])
            ),
            "frozen_front_tag": stats(
                obs["direct_observation"]["opst_corners_px"], project(*frozen[0], tag)[0]
            ),
            "base_change_from_anchor": difference(first["T_table_base"], frame["T_table_base"]),
            "camera_change_from_anchor": difference(first["T_base_opst"], frame["T_base_opst"]),
        }
        panels = []
        for i, name in enumerate(names):
            pred = transfer(frozen[1 - i], frozen[i], pixels[1 - i])
            observed = pixels[i]
            metric = stats(observed, pred)
            entry[f"frozen_to_{name}"] = metric
            for j, (actual, estimate) in enumerate(zip(observed, pred, strict=True)):
                details.append(
                    [
                        frame["frame_pair"],
                        name,
                        j,
                        *actual,
                        *estimate,
                        float(np.linalg.norm(actual - estimate)),
                    ]
                )
            if index == 0:
                for scene in preview["scenes"]:
                    stage = Usd.Stage.Open(str(out / f"{scene}.usdc"))
                    points = np.vstack(
                        [
                            tag,
                            np.c_[geometry["table"]["corners_m"], np.zeros(4)],
                            tag + np.array([0, 0, 0.1]),
                        ]
                    )
                    error = _usd_check(
                        stage, preview["cameras"][name], points, project(*frozen[i], points)[0]
                    )
                    report["usd_max_error_px"][f"{scene}/{name}"] = error
                    if error > report["usd_numerical_tolerance_px"]:
                        raise ValueError(
                            f"{scene}/{name}: USD and optical projection differ by {error} px"
                        )
            path = handoff / obs["source"] / f"{name}.png"
            image = cv2.imread(str(path))
            if image is None or list(image.shape[1::-1]) != preview["cameras"][name]["size"]:
                raise ValueError(f"Missing or resized image {path}")
            edges = (
                cv2.imread(str(out / f"edges_{name}.png"), cv2.IMREAD_GRAYSCALE)
                if rendered
                else None
            )
            overlay = _overlay(
                image.copy(),
                frozen[i],
                geometry["table"],
                tag,
                preview["scenes"]["start"],
                observed,
                pred,
                edges,
            )
            _save(out / f"overlay_{frame['frame_pair']}_{name}.png", overlay)
            row = [
                _panel(image, f"{name}   /   recorded   {frame['frame_pair']}"),
                _panel(
                    overlay,
                    f"Frozen rig    |    {len(pred)} grid points    |    RMS {metric['rms_px']:.2f} px",
                ),
            ]
            if rendered:
                row.append(
                    _panel(
                        cv2.imread(str(out / f"start_{name}.png")),
                        "Isaac Sim    /    anchor pose, estimated props",
                    )
                )
            panels.append(np.hstack(row))
        sheet = np.vstack(panels)
        caption = "PROVISIONAL     /     green circle = observed     orange + = projected     cyan = rig, table & tag     pink = estimated props"
        sheet = cv2.copyMakeBorder(sheet, 0, 40, 0, 0, cv2.BORDER_CONSTANT, value=(35, 27, 19))
        cv2.putText(
            sheet,
            caption,
            (14, len(sheet) - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (223, 235, 242),
            1,
            cv2.LINE_AA,
        )
        _save(out / f"comparison_{frame['frame_pair']}.png", sheet)
        report["frames"].append(entry)
    with (out / "holdout.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["frame", "target", "point", "u", "v", "predicted_u", "predicted_v", "error_px"]
        )
        writer.writerows(details)
    (out / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
