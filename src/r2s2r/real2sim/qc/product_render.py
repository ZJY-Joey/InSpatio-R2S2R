"""Render the exported review scene twice with fixed cameras and different lighting."""

from pathlib import Path

import numpy as np


def _class_mask(found, name, size):
    matches = [
        int(k)
        for k, value in found["info"]["idToLabels"].items()
        if name.casefold() in str(value.get("class", "")).casefold().split(",")
    ]
    return np.isin(np.asarray(found["data"]).reshape(size[::-1]), matches)


def render(scene: str, cameras: dict) -> dict:
    import cv2
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.core.utils.stage import open_stage
    from pxr import UsdLux, UsdSemantics

    if not open_stage(str(Path(scene).resolve(strict=True))):
        raise ValueError("cannot open the exported tabletop")
    stage = omni.usd.get_context().get_stage()
    if stage.GetCompositionErrors():
        raise ValueError("the exported scene has unresolved layers")
    stage.SetEditTarget(stage.GetSessionLayer())
    for prim in stage.GetPrimAtPath("/World/Items").GetChildren():
        UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr().Set([prim.GetName()])
    if any(v.get("tabletop_holdout") for v in cameras.values()):
        UsdSemantics.LabelsAPI.Apply(
            stage.GetPrimAtPath("/World/Table"), "class"
        ).CreateLabelsAttr().Set(["__tabletop__"])
    key = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Key"))
    lamp = key.GetPrim().GetAttribute("xformOp:rotateXYZ")
    receipts = {}
    for digest, v in cameras.items():
        w, h = v["size_px"]
        held = v.get("tabletop_holdout", False)
        scale = 1.0 if held else min(1.0, 1200 / max(w, h))
        size = (round(w * scale), round(h * scale))
        product = rep.create.render_product(v["camera"], size)
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach(product)
        ids = rep.AnnotatorRegistry.get_annotator(
            "semantic_segmentation", init_params={"colorize": False}
        )
        ids.attach(product)
        buffers = {}
        depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane") if held else None
        frames = []
        paths = []
        masks = {}
        try:
            if depth is not None:
                depth.attach(product)
            for label, rotation, colour in (
                ("reference", (35.0, -28.0, -15.0), (1.0, 1.0, 1.0)),
                ("relit", (-40.0, 35.0, 30.0), (0.8, 0.9, 1.0)),
            ):
                lamp.Set(rotation)
                key.CreateColorAttr(colour)
                for _ in range(3):
                    rep.orchestrator.step(rt_subframes=4, pause_timeline=True)
                rgb = np.asarray(annotator.get_data())[:, :, :3].copy()
                if rgb.shape[:2] != size[::-1] or rgb.std() < 1.0:
                    raise ValueError(f"empty RGB output for {v['camera']}")
                path = f"{digest[:16]}-{label}.png"
                if not cv2.imwrite(path, rgb[:, :, ::-1]):
                    raise OSError(path)
                paths.append(path)
                frames.append(rgb.astype(float))
                if label == "reference":
                    found = ids.get_data()
                    for name in v["products"]:
                        masks[name] = _class_mask(found, name, size)
                    if depth is not None:
                        buffers = {
                            "table_mask": "tabletop-mask.png",
                            "axial_depth_m": "tabletop-depth-m.npy",
                        }
                        table = _class_mask(found, "__tabletop__", size)
                        if not cv2.imwrite(buffers["table_mask"], table.astype(np.uint8) * 255):
                            raise OSError("could not save native table mask")
                        np.save(
                            buffers["axial_depth_m"],
                            np.asarray(depth.get_data(), dtype=np.float32).reshape(size[::-1]),
                            allow_pickle=False,
                        )
        finally:
            if depth is not None:
                depth.detach(product)
            annotator.detach(product)
            ids.detach(product)
            product.destroy()
        change = float(np.mean(np.abs(frames[0] - frames[1])))
        products = {}
        for name, mask in masks.items():
            path = f"{digest[:16]}-{name}-mask.png"
            if not cv2.imwrite(path, mask.astype(np.uint8) * 255):
                raise OSError(path)
            change_on_object = (
                float(np.mean(np.abs(frames[0][mask] - frames[1][mask]))) if mask.any() else 0.0
            )
            products[name] = {
                "mask": path,
                "rendered_pixels": int(mask.sum()),
                "mean_rgb_change": change_on_object,
            }
        receipts[digest] = {
            **buffers,
            "reference": paths[0],
            "relit": paths[1],
            "size_px": size,
            "mean_rgb_change": change,
            "products": products,
        }
    passed = all(
        p["rendered_pixels"] and p["mean_rgb_change"] > 0
        for v in receipts.values()
        if "table_mask" not in v
        for p in v["products"].values()
    )
    return {
        "views": receipts,
        "status": "PASS" if passed else "FAIL",
        "scope": "fixed-camera render response; phone illumination and real reflectance are unmeasured",
    }


def compare_photos(out: Path, renders: Path, receipt: dict, products: dict) -> dict:
    """Use the phone mask and actual rendered ID mask on the same pixels; never align the crops."""
    import cv2

    from r2s2r.real2sim.assembly.jpeg_material import read_srgb_jpeg

    results = {}
    for name, item in products.items():
        results[name] = []
        for idx, v in enumerate(item["appearance"]["views"], 1):
            data = receipt["views"][v["photo_sha256"]]
            size = tuple(data["size_px"])
            original = out / v["photo"]
            raw, _ = read_srgb_jpeg(original, cv2.imread(str(original)))
            photo = cv2.resize(raw, size, interpolation=cv2.INTER_AREA)
            real_mask = (
                cv2.resize(
                    cv2.imread(str(out / v["mask"]), 0), size, interpolation=cv2.INTER_NEAREST
                )
                > 0
            )
            sim_mask = cv2.imread(str(renders / data["products"][name]["mask"]), 0) > 0
            image, relit = (cv2.imread(str(renders / data[key])) for key in ("reference", "relit"))
            union = sim_mask | real_mask
            common = sim_mask & real_mask
            x, y, w, h = cv2.boundingRect(union.astype(np.uint8))
            pad = max(4, round(max(w, h) * 0.12))
            crop = np.s_[
                max(0, y - pad) : min(size[1], y + h + pad),
                max(0, x - pad) : min(size[0], x + w + pad),
            ]
            path = f"{name}-view-{idx}-comparison.jpg"
            sheet = np.concatenate([img[crop] for img in (photo, image, relit)], axis=1)
            if not cv2.imwrite(str(renders / path), sheet):
                raise OSError(path)
            diff = (image.astype(float) - photo)[common]
            results[name].append(
                {
                    "view": idx,
                    "phone_sha256": v["photo_sha256"],
                    "comparison": path,
                    "columns": ["phone", "render", "same_camera_relit"],
                    "silhouette_iou": float(common.sum() / union.sum()),
                    "overlap_pixels": int(common.sum()),
                    "mean_rgb_bias": diff.mean(axis=0)[::-1].tolist() if len(diff) else None,
                    "mean_abs_rgb": float(np.abs(diff).mean()) if len(diff) else None,
                    "object_relight_rgb_change": data["products"][name]["mean_rgb_change"],
                }
            )
    return results
