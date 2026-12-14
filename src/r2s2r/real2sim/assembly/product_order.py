"""Freeze the product order and the exact inputs used to build each appearance."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np

from r2s2r.real2sim.assembly import product_bundle, product_profile, product_scene
from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.importers.surface_mesh import pinhole_camera

_MISSING = object()


def write(path, document):
    path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def _bounds(item):
    for key in ("dimensions_m", "pose_xy_yaw_rad"):
        v = np.asarray(item[key], float)
        if v.shape != (3,) or not np.isfinite(v).all() or (key == "dimensions_m" and min(v) <= 0):
            raise ValueError(f"invalid {key}")
    mass = item["mass_kg"]
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("expected a positive mass target")
    for field in ("scale", "mass", "inertia", "contact"):
        ref = item["provenance"][field]
        if ref["source"] not in ("prior", "measured") or not str(ref["basis"]).strip():
            raise ValueError(f"record a source and its basis for {field}")
    optics = item["optics"]
    if optics["scope"] not in {"rigid_exterior", "liquid_volume"}:
        raise ValueError("supported claims are rigid_exterior and liquid_volume")
    if optics["scope"] == "liquid_volume" and not optics.get("volume_basis"):
        raise ValueError("record the source of nominal or measured fill")
    budget = item.setdefault("max_parts", 20)
    if type(budget) is not int or not 1 <= budget <= 20:
        raise ValueError("the convex budget must be 1-20")
    if "repair_axis" in item and item["repair_axis"] not in ("x", "y", "z"):
        raise ValueError("repair_axis is x, y or z")
    for k in ("min_photo_area_fraction", "min_holdout_iou"):
        if k in item and not 0 <= item[k] <= 1:
            raise ValueError(f"invalid {k}")
    if item.get("role", "object") != "object":
        raise ValueError("use the open-container workflow for a cavity or receptacle")


def _capture(base, out, name, expected):
    path = (base / name).resolve(strict=True)
    digest = sha256_file(path)
    if expected is not _MISSING and expected != digest:
        raise ValueError(f"changed capture digest for {name}")
    target = out / "inputs" / "images" / (digest + path.suffix.lower())
    if not target.exists():
        shutil.copyfile(path, target)
    if sha256_file(target) != digest:
        raise ValueError("capture changed during intake")
    return target.relative_to(out).as_posix(), digest


def _registered_view(view, cameras, pose):
    if cameras is not None and "camera" in view:
        if view["camera"] not in cameras:
            raise ValueError(f"unknown shared camera {view['camera']!r}")
        cal = cameras[view["camera"]]
        optical = np.asarray(cal["T_optical_world"]) @ product_scene.world_from_asset(pose)
        for key, value in (("K", np.asarray(cal["K"])), ("T_optical_asset", optical)):
            if key in view and (
                np.shape(view[key]) != value.shape
                or not np.allclose(view[key], value, atol=1e-6, rtol=0)
            ):
                raise ValueError(f"view {key} conflicts with the shared camera")
            view[key] = value.tolist()
    pinhole_camera(view)


def _image_size(view, cameras, size):
    view["size_px"] = list(size)
    if (
        cameras is not None
        and "camera" in view
        and cameras[view["camera"]].setdefault("size_px", list(size)) != list(size)
    ):
        raise ValueError("the image grid differs from the registered camera size_px")


def geometry_view(name: str, item: dict, tabletop: dict | None, out: Path) -> dict | None:
    """Resolve the original single-product collider check, optionally from the group photo."""
    from PIL import Image

    hold = item.get("geometry_holdout")
    if hold != "tabletop":
        return item["appearance"]["views"][hold - 1] if hold else None
    shared = tabletop["holdout"]
    view = {"photo": shared["photo"], "mask": shared["masks"][name], "camera": shared["camera"]}
    with Image.open(out / view["mask"]) as mask:
        if mask.getbbox() is None:
            return None
    _registered_view(view, tabletop["cameras"], item["pose_xy_yaw_rad"])
    return view


def _freeze_holdout(table, products, base, out):
    from PIL import Image, ImageOps

    held = table["holdout"]
    if held.get("camera") not in table.get("cameras", {}) or set(held["masks"]) != set(products):
        raise ValueError(
            "the tabletop holdout needs a registered camera and a mask for each product"
        )
    for key in ("photo", "depth_mm", "table_depth_mask"):
        if key in held:
            held[key], held[key + "_sha256"] = _capture(
                base, out, held[key], held.get(key + "_sha256", _MISSING)
            )
    if any(
        held["photo_sha256"] == v["photo_sha256"]
        for item in products.values()
        for v in item["appearance"]["views"]
    ):
        raise ValueError("the tabletop holdout repeats a product input photo")
    hashes = held.setdefault("mask_sha256", {})
    for name, mask in held["masks"].items():
        held["masks"][name], hashes[name] = _capture(base, out, mask, hashes.get(name, _MISSING))

    def capture_pixels(file):
        with Image.open(out / file) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            return rgb.size, hashlib.sha256(rgb.tobytes()).digest()

    pixels = capture_pixels(held["photo"])
    inputs = {v["photo"] for item in products.values() for v in item["appearance"]["views"]}
    if any(capture_pixels(file) == pixels for file in inputs):
        raise ValueError("the tabletop holdout repeats the pixels of a product input photo")
    (width, height), _ = pixels
    _image_size(held, table["cameras"], (width, height))
    edges = np.asarray(held["table_edges_px"], float)
    if (
        edges.ndim != 3
        or edges.shape[1:] != (2, 2)
        or not len(edges)
        or not np.isfinite(edges).all()
        or (edges < 0).any()
        or (edges > [width - 1, height - 1]).any()
        or (np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1) == 0).any()
    ):
        raise ValueError("expected visible tabletop edge segments in original photo pixels")
    for key, value in held.get("limits", {}).items():
        if (
            key
            not in {
                "min_object_iou",
                "max_table_edge_p95_px",
                "max_pair_error_px",
                "max_median_depth_error_mm",
            }
            or type(value) not in (int, float)
            or not np.isfinite(value)
            or value < 0
            or (key == "min_object_iou" and value > 1)
        ):
            raise ValueError(f"invalid tabletop limit {key}")


def freeze(order: Path, out: Path) -> dict:
    """Copy named data, deduplicate photos, validate declared digests and emit a relocatable order."""
    from PIL import Image, ImageOps

    data = json.loads(order.read_text(encoding="utf-8"))
    if (
        data.get("spec") != "r2s2r.product_order/v1"
        or not isinstance(data.get("products"), dict)
        or not data["products"]
    ):
        raise ValueError("expected a nonempty r2s2r.product_order/v1")
    images = out / "inputs" / "images"
    images.mkdir(parents=True)
    table = data.get("tabletop")
    cameras = None
    if table is not None:
        if len({name.casefold() for name in data["products"]}) != len(data["products"]):
            raise ValueError("tabletop semantic IDs must be unique ignoring case")
        product_scene.table_rectangle(table["corners_m"])
        if table["source"] not in ("measured", "prior") or not table["basis"].strip():
            raise ValueError("declare the source and basis of the table footprint")
        cameras = table.get("cameras", {})
        for cal in cameras.values():
            pinhole_camera({"K": cal["K"], "T_optical_asset": cal["T_optical_world"]})
            if not cal["basis"].strip():
                raise ValueError("record the independent camera registration basis")
    for name, item in data["products"].items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError("use portable product identifiers")
        _bounds(item)
        inputs = out / "inputs" / "models" / name
        if ("profile" in item) == ("source_dir" in item):
            raise ValueError("provide a fitted profile or an existing three-format source")
        if "profile" in item:
            profile = item.pop("profile")
            if profile["physics"]["mass_kg"] != item["mass_kg"]:
                raise ValueError("profile mass and work order disagree")
            product_profile.build(
                inputs, name, profile, profile["physics"], item["appearance"]["prior_srgb"]
            )
            write(inputs / "fitted-profile.json", profile)
            item["fitted_profile"] = {
                "file": (inputs / "fitted-profile.json").relative_to(out).as_posix(),
                "sha256": sha256_file(inputs / "fitted-profile.json"),
            }
            item["mesh"] = "/" + name + "/Appearance"
            item["texture"] = "textures/base_color.png"
            files = product_bundle.dependencies(inputs)
            hashes = {p.relative_to(inputs).as_posix(): sha256_file(p) for p in files}
        else:
            source = (order.parent / item["source_dir"]).resolve(strict=True)
            hashes = product_bundle.copy_product(source, inputs)
            if "fitted_profile" in item:
                record = item["fitted_profile"]
                profile_file = (order.parent / record["file"]).resolve(strict=True)
                target = inputs / "fitted-profile.json"
                shutil.copyfile(profile_file, target)
                if sha256_file(target) != record["sha256"]:
                    raise ValueError("the original fit changed")
                record["file"] = target.relative_to(out).as_posix()
        if "source_files" in item and item["source_files"] != hashes:
            raise ValueError(f"source package changed for {name}")
        item["source_dir"] = inputs.relative_to(out).as_posix()
        item["source_files"] = hashes
        texture = (inputs / item["texture"]).resolve(strict=True)
        if texture.suffix.lower() != ".png" or texture.relative_to(inputs).as_posix() not in hashes:
            raise ValueError("declare a packaged base-colour PNG shared by the three formats")
        app = item["appearance"]
        if not app.get("views"):
            raise ValueError("registered product views are required")
        for view in app["views"]:
            _registered_view(view, cameras, item["pose_xy_yaw_rad"])
            for key in ("photo", "mask"):
                view[key], view[key + "_sha256"] = _capture(
                    order.parent, out, view[key], view.get(key + "_sha256", _MISSING)
                )
            with Image.open(out / view["photo"]) as im:
                if im.format != "JPEG":
                    raise ValueError("registered appearance input must be a JPEG")
                size = ImageOps.exif_transpose(im).size
            with Image.open(out / view["mask"]) as mask:
                if mask.size != size:
                    raise ValueError("the mask must use oriented phone pixels")
            _image_size(view, cameras, size)
        fit = item["geometry_views"]
        n = len(app["views"])
        if not fit or any(type(i) is not int or not 1 <= i <= n for i in fit):
            raise ValueError("identify the 1-based views used for the geometric fit")
        hold = item.get("geometry_holdout")
        if hold == "tabletop":
            if not (table and table.get("holdout")):
                raise ValueError("geometry_holdout 'tabletop' requires a separate group holdout")
        elif hold is not None:
            if type(hold) is not int or not 1 <= hold <= n:
                raise ValueError("invalid geometry holdout")
            fit_hashes = {app["views"][i - 1]["photo_sha256"] for i in fit}
            if app["views"][hold - 1]["photo_sha256"] in fit_hashes:
                raise ValueError("the geometry holdout repeats a photo used to fit the geometry")
        if "min_holdout_iou" in item and hold is None:
            raise ValueError("a holdout IoU target needs an independent geometry view")
    if table is not None and "holdout" in table:
        _freeze_holdout(table, data["products"], order.parent, out)
    write(out / "order.json", data)
    return data
