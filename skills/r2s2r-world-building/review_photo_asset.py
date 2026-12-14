"""Prepare or compare a fixed-camera Isaac review of one authored photo asset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from r2s2r.real2sim.assembly.product_bundle import usd_entry
from r2s2r.real2sim.assembly.product_scene import compose
from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.importers.surface_mesh import metric_root
from r2s2r.real2sim.qc.isaac_process import result_path, write_job
from r2s2r.real2sim.qc.product_render import compare_photos


def prepare(run: Path, name: str) -> Path:
    """Compose a view scene and freeze the source photos and masks by hash."""
    import cv2
    from pxr import Sdf, Usd, UsdGeom, UsdUtils

    asset_dir = run / "assets" / name
    model = usd_entry(asset_dir)
    stage = Usd.Stage.Open(str(model))
    root = metric_root(stage)
    layers, textures, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(model)))
    dependencies = [layer.realPath for layer in layers] + list(textures)
    if missing or any(
        not Path(path).is_file() or not Path(path).resolve().is_relative_to(asset_dir)
        for path in dependencies
    ):
        raise ValueError(
            "keep the USD and all referenced layers and textures inside its asset folder"
        )
    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    dimensions = list(bound.ComputeUntransformedBound(root).ComputeAlignedRange().GetSize())
    if min(dimensions) <= 0:
        raise ValueError("expected a model with nonempty three-dimensional bounds")

    views = json.loads((run / "views.json").read_text(encoding="utf-8"))
    if not isinstance(views, list) or not views:
        raise ValueError("views.json must contain a nonempty array of registered views")
    for view in views:
        for key, mode in (("photo", cv2.IMREAD_COLOR), ("mask", cv2.IMREAD_GRAYSCALE)):
            path = (run / view[key]).resolve(strict=True)
            if not path.is_relative_to(run):
                raise ValueError(f"{key} must resolve inside the run folder")
            image = cv2.imread(str(path), mode)
            if image is None or list(image.shape[1::-1]) != view["size_px"]:
                raise ValueError(f"{key} must decode on the declared pixel grid")
            if key == "mask" and not image.any():
                raise ValueError("the foreground mask is empty")
            view[key] = path.relative_to(run).as_posix()
            view[f"{key}_sha256"] = sha256_file(path)

    products = {
        name: {
            "pose_xy_yaw_rad": [0, 0, 0],
            "dimensions_m": dimensions,
            "appearance": {"views": views},
        }
    }
    job = run / "renders" / "product_render.json"
    result_path(job).unlink(missing_ok=True)
    cameras = compose(run, products, {name: views})
    save(run / "registered.json", products)
    return write_job(
        job,
        "product_render",
        {"scene": "../scene.usda", "cameras": cameras},
    )


def save(path: Path, record: dict) -> Path:
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def compare(run: Path, name: str) -> Path:
    """Check the frozen inputs and call the repository's native comparison."""
    products = json.loads((run / "registered.json").read_text(encoding="utf-8"))
    for view in products[name]["appearance"]["views"]:
        for key in ("photo", "mask"):
            if sha256_file(run / view[key]) != view[f"{key}_sha256"]:
                raise ValueError(f"{key} changed since preparation: {view[key]}")
    renders = run / "renders"
    receipt = json.loads(result_path(renders / "product_render.json").read_text(encoding="utf-8"))
    if receipt["status"] != "PASS":
        raise ValueError("expected a successful Isaac Sim render receipt")
    return save(renders / "phone-comparison.json", compare_photos(run, renders, receipt, products))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "compare"))
    parser.add_argument("run", type=Path)
    parser.add_argument("name", help="asset folder and USD prim identifier")
    args = parser.parse_args()
    from pxr import Sdf

    if not Sdf.Path.IsValidIdentifier(args.name):
        parser.error("name must be a valid USD prim identifier")
    action = prepare if args.action == "prepare" else compare
    sys.stdout.write(f"{action(args.run.resolve(strict=True), args.name)}\n")


if __name__ == "__main__":
    main()
