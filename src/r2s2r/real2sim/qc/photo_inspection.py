"""Render the delivery from the annotated phones and measure unassisted free settling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from r2s2r.real2sim.assembly.bin_handles import checked_apertures
from r2s2r.real2sim.assembly.station_layer import OPTICAL_TO_USD
from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.qc.handle_review import compare_handles, exterior_iou


def _aperture_mask(object_mask, reference):
    """Match a labelled, fully visible through-hole against enclosed background in this view."""
    import cv2

    area = int(reference.sum())
    if not area:
        raise ValueError("aperture annotation has no pixels at this rendering resolution")
    _, labels = cv2.connectedComponents((~object_mask).astype(np.uint8), connectivity=8)
    exterior = set(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]) | {0}
    best = np.zeros_like(reference)
    iou = 0.0
    for index in set(labels[reference]) - exterior:
        candidate = labels == index
        score = float((candidate & reference).sum() / (candidate | reference).sum())
        if score > iou:
            best, iou = candidate, score
    found = bool(best.any())
    offset = np.argwhere(best).mean(axis=0) - np.argwhere(reference).mean(axis=0) if found else None
    return best, {
        "detected": found,
        "iou": iou,
        "reference_area_px": area,
        "render_area_px": int(best.sum()),
        "centroid_error_px": float(np.linalg.norm(offset)) if found else None,
    }


def _aperture_quality(hole, reference, values, tolerance):
    """Compare area, overlap and centre using the declared native-pixel boundary uncertainty."""
    import cv2

    core = (
        cv2.distanceTransform(reference.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        > tolerance
    )
    envelope = (
        cv2.distanceTransform((~reference).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        <= tolerance
    )
    lower, upper = int(core.sum()), int(envelope.sum())
    if not lower:
        raise ValueError("aperture is too small for its declared boundary uncertainty")
    offset = (
        (np.argwhere(hole).mean(axis=0) - np.argwhere(reference).mean(axis=0))[::-1]
        if values["detected"]
        else None
    )
    return {
        "tolerance_px": tolerance,
        "area_limits_px": [lower, upper],
        "min_iou": lower / upper,
        "centroid_offset_xy_px": offset.tolist() if offset is not None else None,
        "passed": bool(
            values["detected"]
            and lower <= values["render_area_px"] <= upper
            and values["iou"] >= lower / upper
            and values["centroid_error_px"] <= tolerance
        ),
    }


def inspect_scene(
    manifest: str,
    fit: str,
    annotation: str,
    out_dir: str,
    native_photos: bool = False,
    baseline_inspection: str | None = None,
) -> dict:
    """Open the actual exported mount and assets, log 4 s of PhysX and render semantic masks."""
    import carb
    import cv2
    import omni.kit.app
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleRigidPrim
    from isaacsim.core.utils.stage import open_stage
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdSemantics

    manifest, fit, annotation = (Path(v).resolve() for v in (manifest, fit, annotation))
    data, geometry, annotations = [json.loads(v.read_text()) for v in (manifest, fit, annotation)]
    checks = checked_apertures(geometry, annotations)
    checked_assets = {name for _, name, _ in checks}
    if (
        baseline_inspection
        and Path(baseline_inspection).resolve().parent == Path(out_dir).resolve()
    ):
        raise ValueError("write the candidate inspection separately from its baseline")
    fit_labels = geometry.get("aperture_annotation_sha256")
    if (fit_labels or checks) and data["provenance"]["station_source"][
        "phone_fit_sha256"
    ] != sha256_file(fit):
        raise ValueError("inspection fit differs from the exported bundle")
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = manifest.parent.parent
    scene = next(iter(data["scenes"].values()))
    mount_file = root / scene["mounts"]
    mount = next(iter(json.loads(mount_file.read_text())["robots"].values()))
    composed = out / "inspection.usda"
    stage = Usd.Stage.CreateNew(str(composed))
    stage.GetRootLayer().subLayerPaths = [str(mount_file.parent / mount["usd"])]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    assets = {
        k: v
        for k, v in {**data["objects"], **data["containers"]}.items()
        if not v.get("constructor_only")
    }
    for name, asset in assets.items():
        prim = UsdGeom.Xform.Define(stage, "/World/Items/" + name).GetPrim()
        prim.GetReferences().AddReference(str(root / asset["usd"]))
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(
            Gf.Matrix4d(*np.array(asset["default_pose"]).T.ravel())
        )
        UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr().Set([name])
    views = {}
    for key, view in geometry["views"].items():
        k = np.array(view["K"])
        w, h = view["size"]
        cam = UsdGeom.Camera.Define(stage, "/World/Inspection/" + key)
        pose = np.linalg.inv(view["optical_from_bases"]) @ OPTICAL_TO_USD
        pose[:2, 3] -= geometry["origin_in_bases_m"]
        cam.AddTransformOp().Set(Gf.Matrix4d(*pose.T.ravel()))
        cam.CreateFocalLengthAttr(18.0)
        cam.CreateHorizontalApertureAttr(w * 18 / k[0, 0])
        cam.CreateVerticalApertureAttr(h * 18 / k[1, 1])
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
        full = native_photos or any(view == key for view, _, _ in checks)
        views[key] = (str(cam.GetPath()), (w, h) if full else (w // 2, h // 2))
    robot = next(iter(data["robots"].values()))
    rig = json.loads((root / robot["calibration"] / "camera_rig.json").read_text())
    for key, camera in rig["cameras"].items():
        profile = camera["profiles"]["vga"]
        views[key] = (profile["prim_path"], tuple(profile["resolution_wh"]))
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    stage.GetRootLayer().Save()
    del stage, cam, prim
    open_stage(str(composed))
    app = omni.kit.app.get_app()
    app.update()
    while omni.usd.get_context().get_stage_loading_status()[2]:
        app.update()
    app.update()
    carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
    sim = World(physics_dt=1 / 250, rendering_dt=1 / 250, stage_units_in_meters=1.0)
    bodies = {
        name: sim.scene.add(SingleRigidPrim(prim_path="/World/Items/" + name, name=name))
        for name in assets
    }
    sim.reset()
    traces = []
    for _ in range(1000):
        sim.step(render=False)
        traces.append(
            [
                np.concatenate((*body.get_world_pose(), body.get_linear_velocity()))
                for body in bodies.values()
            ]
        )
    trace = np.asarray(traces)
    np.savez_compressed(
        out / "settling.npz", names=list(assets), t_s=(1 + np.arange(1000)) / 250, state=trace
    )
    stability = {}
    for i, name in enumerate(assets):
        xyz = trace[:, i, :3]
        q = trace[:, i, 3:7]
        rotated = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)
        tilt = np.rad2deg(np.arccos(np.clip(rotated, -1, 1)))
        drift = float(np.linalg.norm(xyz - xyz[0], axis=1).max())
        # Independent lower support: project ALL corners through the measured rigid orientation.
        extent = geometry["assets"][name]["size_m"]
        if name in data["containers"]:
            scale = geometry["assets"][name]["shape_prior"]["bottom_scale"]
        else:
            scale = 1
        lx, ly = np.array(extent[:2]) * scale * 0.5
        zmin = (
            xyz[:, 2]
            - lx * np.abs(2 * (q[:, 1] * q[:, 3] - q[:, 0] * q[:, 2]))
            - ly * np.abs(2 * (q[:, 2] * q[:, 3] + q[:, 0] * q[:, 1]))
        )
        stability[name] = {
            "max_displacement_m": drift,
            "min_support_z_m": float(zmin.min()),
            "max_tilt_deg": float(tilt.max()),
            "end_speed_m_s": float(np.linalg.norm(trace[-1, i, 7:])),
            "pass": bool(drift <= 0.0005 and zmin.min() >= -0.002 and tilt.max() <= 1),
        }
    rep.orchestrator.set_capture_on_play(False)
    metrics = {}
    missing_apertures = []
    failed_apertures = []
    for key, (cam, size) in views.items():
        product = rep.create.render_product(cam, size)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        ids = rep.AnnotatorRegistry.get_annotator(
            "semantic_segmentation", init_params={"colorize": False}
        )
        rgb.attach(product)
        ids.attach(product)
        rep.orchestrator.step(
            rt_subframes=8, delta_time=0.0, pause_timeline=False, wait_for_render=True
        )
        im = np.asarray(rgb.get_data())[:, :, :3].copy()
        cv2.imwrite(str(out / f"{key}.png"), im[:, :, ::-1])
        if key in geometry["views"]:
            ref = annotations["views"][key]
            source = annotation.parent / ref["file"]
            digest = geometry["views"][key]["sha256"]
            if sha256_file(source) != digest or ref.get("sha256", digest) != digest:
                raise ValueError(f"{key}: inspection photograph differs from fitted photograph")
            if set(ref.get("apertures_px", {})) - assets.keys():
                raise ValueError(f"{key}: aperture annotation names an unknown asset")
            original = cv2.imread(str(source))
            photo = cv2.resize(original, size, interpolation=cv2.INTER_AREA)[:, :, ::-1]
            details = ids.get_data()
            labels = np.asarray(details["data"]).reshape(im.shape[:2])
            metrics[key] = {}
            panel = np.hstack([photo, im]).copy()
            for name in assets:
                expected = np.zeros(original.shape[:2], np.uint8)
                cv2.fillPoly(expected, [np.array(ref["silhouettes_px"][name], np.int32)], 1)
                expected = cv2.resize(expected, size, interpolation=cv2.INTER_NEAREST).astype(bool)
                values = [
                    int(n)
                    for n, v in details["info"]["idToLabels"].items()
                    if name.casefold() in str(v.get("class", "")).casefold().split(",")
                ]
                if not values:
                    raise ValueError(
                        f"{key}: no semantic ID for {name}: {details['info']['idToLabels']}"
                    )
                observed = np.isin(labels, values)
                cv2.imwrite(
                    str(out / f"{key}-{name}-render-mask.png"), observed.astype(np.uint8) * 255
                )
                cv2.imwrite(
                    str(out / f"{key}-{name}-phone-mask.png"), expected.astype(np.uint8) * 255
                )
                overlap = expected & observed
                error = im[overlap].astype(float) - photo[overlap] if overlap.any() else None
                metrics[key][name] = {
                    "iou": float(overlap.sum() / max(1, (expected | observed).sum())),
                    "overlap_px": int(overlap.sum()),
                    "bias_rgb": None if error is None else error.mean(axis=0).tolist(),
                    "luma_bias": None
                    if error is None
                    else float(error.mean(axis=0) @ [0.2126, 0.7152, 0.0722]),
                }
                if name in checked_assets:
                    metrics[key][name]["exterior_iou"] = exterior_iou(observed, expected)
                for feature, contour in ref.get("apertures_px", {}).get(name, {}).items():
                    outline = np.zeros(original.shape[:2], np.uint8)
                    cv2.fillPoly(outline, [np.asarray(contour, np.int32)], 1)
                    reference = cv2.resize(outline, size, interpolation=cv2.INTER_NEAREST)
                    hole, values = _aperture_mask(observed, reference.astype(bool))
                    metrics[key][name].setdefault("apertures", {})[feature] = values
                    if not values["detected"]:
                        missing_apertures.append([key, name, feature])
                    stem = out / f"{key}-{name}-{feature}"
                    cv2.imwrite(f"{stem}-phone.png", reference * 255)
                    cv2.imwrite(f"{stem}-render.png", hole.astype(np.uint8) * 255)
                    if (key, name, feature) in checks:
                        values["render_mask_sha256"] = sha256_file(Path(f"{stem}-render.png"))
                        _, tolerance, _ = checks[key, name, feature]
                        truth = reference.astype(bool)
                        values["quality"] = _aperture_quality(hole, truth, values, tolerance)
                        if not values["quality"]["passed"]:
                            failed_apertures.append([key, name, feature])
                        overlay = photo.copy()
                        overlay[truth & ~hole] = [255, 85, 0]
                        overlay[hole & ~truth] = [0, 190, 255]
                        y, x = np.where(truth | hole)
                        crop = overlay[
                            max(0, y.min() - 12) : y.max() + 13, max(0, x.min() - 12) : x.max() + 13
                        ]
                        if not cv2.imwrite(f"{stem}-difference.png", crop[:, :, ::-1]):
                            raise OSError("could not write aperture difference evidence")
            cv2.imwrite(str(out / f"{key}-comparison.png"), panel[:, :, ::-1])
        rgb.detach(product)
        ids.detach(product)
        product.destroy()
    result = {
        "status": "PASS"
        if all(v["pass"] for v in stability.values())
        and not missing_apertures
        and not failed_apertures
        else "FAIL",
        "missing_apertures": missing_apertures,
        "failed_apertures": failed_apertures,
        "inspection_annotation_sha256": sha256_file(annotation),
        "fit_aperture_annotation_sha256": fit_labels,
        "seconds": 4.0,
        "physics_steps": 1000,
        "stability": stability,
        "photo_metrics": metrics,
        "views": list(views),
        "gravity_m_s2": float(sim.get_physics_context().get_gravity()[1]),
    }
    if checks:
        # Keep the aperture parameters free while freezing the evidence and surrounding geometry.
        context = {
            "labels": result["inspection_annotation_sha256"],
            "calibration": geometry["calibration_sha256"],
            "origin": geometry["origin_in_bases_m"],
            "cameras": geometry["views"],
            "resolutions": {k: views[k][1] for k in geometry["views"]},
            "poses": {k: v["default_pose"] for k, v in assets.items()},
            "assets": {
                k: {
                    field: geometry["assets"][k][field]
                    for field in ("size_m", "physics", "shape_prior")
                }
                for k in assets
            },
        }
        result["aperture_protocol_sha256"] = hashlib.sha256(
            json.dumps(context, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    if baseline_inspection:
        comparison = compare_handles(Path(baseline_inspection), result, out, checks)
        result["handle_comparison"] = comparison
        if not comparison["passed"]:
            result["status"] = "FAIL"
    return result
