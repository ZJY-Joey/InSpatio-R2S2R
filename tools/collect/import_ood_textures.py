"""Prepare the simulated Environment OOD textures in the workcell asset directory.

    tools/collect/isaac.sh tools/collect/import_ood_textures.py WALLS_DIR
    tools/collect/isaac.sh tools/collect/import_ood_textures.py --from-dir TABLE_TEXTURES_DIR
    tools/collect/isaac.sh tools/collect/import_ood_textures.py SURFACES_DIR WALLS_DIR

By default, download eight table and six basket color maps and check their SHA-256.
The six wall background images are supplied separately. For offline use, copy the prepared
table_textures directory from another installation with --from-dir, or supply the two
original input directories. See docs/collect/tools.md for their layout.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from tools.collect.build_mount import refresh_hashes

from r2s2r.simulators.isaac.assets.registry import get_scene
from r2s2r.simulators.isaac.assets.scenes.workcell_sh.scene_cfg import (
    WALL_FACES,
    AppearanceRandomizationCfg,
)
from r2s2r.tasks.pick_place_basket.task_cfg import (
    APPEARANCE_OOD_BASKET_TEXTURES,
    APPEARANCE_OOD_TEXTURES,
    APPEARANCE_OOD_WALLS,
)

TABLE_SIZE_PX = (512, 256)  # the size of the six collection textures
ROOM_WALLS_M = (3.15, 3.60, 3.15)  # widths of the left, back and right walls in a wall image strip
ROOM_HEIGHT_M = 3.30
# Poly Haven 4K diffuse JPEG (before resizing) and mean roughness.
POLY_HAVEN = {
    "wood_table": ("211e87d6fa7df947a314d76051efcd37255f356e2ee4779c7a3de3f817b007cc", 0.358),
    "wood_table_worn": ("1261fb3ab3fad39259528ea3db8b401fbfa2e09fc833e0913ca489938985cb9d", 0.724),
    "marble_01": ("3c7805a8988323b46d45d747530b659b4aa46e5bfa0b57c3d21083a403de229d", 0.506),
    "terrazzo_tiles": ("e359b1f4e0113eb882561a181558d28d7b631e2991d951fe4e9d5883c5daf12f", 0.283),
}
# Textures used as they are: name -> (page of the material, SHA-256 of its color map, roughness).
IMAGES = {
    "blue_mosaic": (
        "https://3d.freegameui.net/en/materials/wall-tile-sento-mosaic-blue",
        "f53b21dc550577391573e058048ef476b06f0fadc0c3832bfbda9d63f0782464",
        0.576,
    ),
    "checker_tiles": (
        "https://ambientcg.com/view?id=Tiles012",
        "4184f05c38e1c2b4ad3b7082c182f8c4d76055c1303d3ca40e809f88429d03f9",
        0.574,
    ),
    "amber_tortoiseshell": (
        "https://3d.freegameui.net/materials/plastic-resin-tortoiseshell-amber-cognac",
        "f371713ca440058e9a73732e302c9aec9bd884dbd5195c6c5a615484ef0be3c8",
        0.662,
    ),
    "verdigris_copper": (
        "https://3d.freegameui.net/en/materials/metal-copper-patina-verdigris-gutter-chain-weathered",
        "2a195dd60c45eeea3f1e04ae2d993470e6e41565f1ab81780841d8610afa552b",
        0.537,
    ),
    "basket_bamboo_ajiro": (
        "https://3d.freegameui.net/en/materials/wood-bamboo-ajiro-woven-strips-natural",
        "2c9919f86cbbc9eb43e4b0c68b1b5cf10a64eb39ad795c2ac95498b4aa37a89c",
        0.7,
    ),
    "basket_rattan_plain": (
        "https://3d.freegameui.net/en/materials/wicker-rattan-basket-weave-wall-panel-240mm-natural-8mm-plain-weave",
        "877a6dbc43a7c0d69d78e0d0cc4be703c7c2818ad3a39c91e7a2e68a66968dc2",
        0.7,
    ),
    "basket_wicker_checker": (
        "https://ambientcg.com/view?id=Wicker001",
        "ae306bfb80a550f10b212473caae22ed83404e15f4cdd4029e1eddf9b1fc9739",
        0.7,
    ),
    "basket_black_gold_lacquer": (
        "https://3d.freegameui.net/en/materials/wood-butsudan-black-lacquer-gold-maki-e-panel",
        "634969ae7ccfc70df4f419e123fdbfbf52c2d8171e3c76b627dc40c978d4edaa",
        0.7,
    ),
    "basket_blue_painted_wood": (
        "https://ambientcg.com/view?id=PaintedWood007A",
        "a9054c5d310ef208d86873dfb613c523899ac5727558390d5094e00ad7a88286",
        0.7,
    ),
    "basket_wood_parquet": (
        "https://ambientcg.com/view?id=WoodFloor009",
        "6066398da9c4cc515ed1f934017917707ab60c323d80a0faf1ed0c3001ae3b3f",
        0.7,
    ),
}


def verify_color(name: str, data: bytes, digest: str) -> None:
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for the {name} color map")


def download_surfaces(folder: Path) -> None:
    """Populate the same input tree used by the local import. Only read the named ZIP member."""
    from tools.collect.import_rich_textures import fetch_bytes

    for name, (digest, _) in POLY_HAVEN.items():
        url = f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/4k/{name}/{name}_diff_4k.jpg"
        data = fetch_bytes(url)
        verify_color(name, data, digest)
        (folder / name).mkdir()
        (folder / name / "albedo.jpg").write_bytes(data)

    for name, (page, digest, _) in IMAGES.items():
        if page.startswith("https://ambientcg.com/"):
            archive = page.split("id=")[1] + "_1K-JPG"
            data = fetch_bytes(f"https://ambientcg.com/get?file={archive}.zip")
            with zipfile.ZipFile(io.BytesIO(data)) as bundle:
                data = bundle.read(f"{archive}_Color.jpg")
            suffix = ".jpg"
        else:
            slug = page.rsplit("/", 1)[1]
            url = f"https://3d-api.freegameui.net/files/materials/{slug}/{digest[:12]}/map_basecolor.png?dl=1"
            data = fetch_bytes(url)
            suffix = ".png"
        verify_color(name, data, digest)
        (folder / (name + suffix)).write_bytes(data)


def find_image(folder: Path, stem: str) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png"):
        if (folder / f"{stem}{suffix}").is_file():
            return folder / f"{stem}{suffix}"
    return None


def wall_sizes(scene) -> dict:
    """The side of each wall that faces the table: {part: (width, bottom, top)} in metres, with
    the backdrop's lower edge as the floor."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(scene.usd))
    root = stage.GetDefaultPrim().GetPath().pathString
    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    boxes = {
        path: bounds.ComputeWorldBound(stage.GetPrimAtPath(root + path)).ComputeAlignedRange()
        for path in WALL_FACES
    }
    floor = boxes["/Backdrop"].GetMin()[2]
    sizes = {}
    for path, (part, right, _) in WALL_FACES.items():
        low, high, across = boxes[path].GetMin(), boxes[path].GetMax(), right.index(1)
        sizes[part] = (high[across] - low[across], low[2] - floor, high[2] - floor)
    return sizes


def import_textures(
    surfaces: Path, catalog: dict, folder: Path, *, downloaded: bool = False
) -> list[Path]:
    sources_path = surfaces / "surfaces.json"
    sources = json.loads(sources_path.read_text()) if sources_path.is_file() else {}
    written = []
    for name, (digest, default_roughness) in POLY_HAVEN.items():
        albedo = find_image(surfaces / name, "albedo")
        if albedo is None:
            raise FileNotFoundError(f"{surfaces / name} has no albedo.jpg or albedo.png")
        color = albedo.read_bytes()
        if downloaded:
            verify_color(name, color, digest)
        target = folder / f"{name}.png"
        with Image.open(io.BytesIO(color)) as image:
            image.convert("RGB").resize(TABLE_SIZE_PX, Image.LANCZOS).save(target)
        roughness_image = find_image(surfaces / name, "roughness")
        roughness = default_roughness if downloaded else 0.6
        if roughness_image is not None:
            with Image.open(roughness_image) as image:
                values = np.asarray(image.convert("L"), dtype=np.float32)
                roughness = round(float(values.mean()) / 255, 3)
        entry = {
            "file": target.name,
            "dimensions": list(TABLE_SIZE_PX),
            "roughness": roughness,
        }
        if downloaded or hashlib.sha256(color).hexdigest() == digest:
            entry["source"] = f"https://polyhaven.com/a/{name} (CC0-1.0)"
            entry["polyhaven_png_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        else:
            entry["source"] = "local files (unverified)"
            entry["license"] = "NOASSERTION"
            supplied = sources.get("surfaces", {}).get(name) or {}
            if supplied.get("source"):
                entry["declared_source"] = supplied["source"]
            if sources.get("license"):
                entry["declared_license"] = sources["license"]
        catalog["materials"][name] = entry
        written.append(target)
    return written


def import_images(surfaces: Path, catalog: dict, folder: Path) -> list[Path]:
    written = []
    for name, (page, digest, roughness) in IMAGES.items():
        path = find_image(surfaces, name)
        if path is None:
            raise FileNotFoundError(f"{surfaces} has no {name}.jpg or {name}.png ({page})")
        verify_color(name, path.read_bytes(), digest)
        target = folder / f"{name}{path.suffix.lower()}"
        shutil.copyfile(path, target)
        with Image.open(target) as image:
            dimensions = list(image.size)
        catalog["materials"][name] = {
            "file": target.name,
            "dimensions": dimensions,
            "roughness": roughness,
            "source": f"{page} (CC0-1.0)",
        }
        written.append(target)
    return written


def import_walls(rooms: Path, catalog: dict, folder: Path, sizes: dict) -> list[Path]:
    roughness = AppearanceRandomizationCfg().strong_wall_roughness
    corner_m = ROOM_WALLS_M[0]  # where the left and back walls meet, from the image's left edge
    written = []
    for room in APPEARANCE_OOD_WALLS:
        path = find_image(rooms, room)
        if path is None:
            raise FileNotFoundError(f"{rooms} has no {room}.jpg or {room}.png")
        with Image.open(path) as strip:
            per_m = strip.width / sum(ROOM_WALLS_M)
            for part, (width, bottom, top) in sizes.items():
                left = corner_m - width if part == "left" else corner_m
                box = [
                    round(value * per_m)
                    for value in (left, ROOM_HEIGHT_M - top, left + width, ROOM_HEIGHT_M - bottom)
                ]
                name = f"wall_{room}_{part}"
                target = folder / f"{name}.png"
                image = strip.convert("RGB").crop(box)
                image.save(target)
                catalog["materials"][name] = {
                    "file": target.name,
                    "dimensions": list(image.size),
                    "roughness": roughness,
                    "source": f"{path.name}, {part} wall",
                    "license": "NOASSERTION",
                }
                written.append(target)
    return written


def import_from_mirror(mirror: Path, catalog: dict, folder: Path) -> list[Path]:
    """Copy only the evaluation images from a prepared table_textures directory."""
    entries = json.loads((mirror / "catalog.json").read_text(encoding="utf-8"))["materials"]
    walls = [f"wall_{room}_{side}" for room in APPEARANCE_OOD_WALLS for side in ("back", "left")]
    names = {*APPEARANCE_OOD_TEXTURES, *APPEARANCE_OOD_BASKET_TEXTURES, *walls}
    if missing := names.difference(entries):
        raise ValueError(f"Missing evaluation textures in mirror: {', '.join(sorted(missing))}")
    # The manifest hashes catalog.json byte for byte. Keep the mirror's material order.
    written = []
    for name, entry in entries.items():
        if name not in names:
            continue
        filename = entry["file"]
        if filename not in (f"{name}.png", f"{name}.jpg", f"{name}.jpeg"):
            raise ValueError(f"Unexpected file for {name} in {mirror / 'catalog.json'}")
        path = mirror / filename
        data = path.read_bytes()
        # Resized PNGs cannot be checked against the source JPEG pins. Only compare them
        # with a previous verified conversion here, never a digest supplied by the mirror.
        entry.pop("polyhaven_png_sha256", None)
        if name in IMAGES:
            page, digest, _ = IMAGES[name]
            verify_color(name, data, digest)
            entry["source"] = f"{page} (CC0-1.0)"
            entry.pop("license", None)
        elif name in POLY_HAVEN:
            digest = hashlib.sha256(data).hexdigest()
            previous = catalog["materials"].get(name, {})
            if digest == POLY_HAVEN[name][0] or digest == previous.get("polyhaven_png_sha256"):
                entry["source"] = f"https://polyhaven.com/a/{name} (CC0-1.0)"
                entry.pop("license", None)
                if digest == previous.get("polyhaven_png_sha256"):
                    entry["polyhaven_png_sha256"] = digest
            else:
                entry["source"] = "local files (unverified)"
                entry["license"] = "NOASSERTION"
        elif "source" in entry or "license" in entry:
            entry["source"] = "local files (unverified)"
            entry["license"] = "NOASSERTION"
        with Image.open(io.BytesIO(data)) as image:
            if list(image.size) != entry["dimensions"]:
                raise ValueError(f"Incorrect dimensions for {name}")
            image.verify()
        target = folder / filename
        target.write_bytes(data)
        catalog["materials"][name] = entry
        written.append(target)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("surfaces", nargs="?", type=Path, help="local source color maps")
    parser.add_argument("walls", nargs="?", type=Path, help="six wall background images")
    parser.add_argument("--from-dir", type=Path, help="prepared table_textures directory")
    args = parser.parse_args()
    if args.from_dir is not None:
        if args.surfaces is not None:
            parser.error("--from-dir takes the place of both input directories")
    elif args.walls is None:
        args.walls, args.surfaces = args.surfaces, None
        if args.walls is None:
            parser.error("provide WALLS_DIR or --from-dir TABLE_TEXTURES_DIR")

    scene = get_scene()
    folder = scene.table_textures
    catalog_path = folder / "catalog.json"
    raw = catalog_path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    catalog = json.loads(raw)

    # Validate the full set before replacing any installed images.
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        if args.from_dir is not None:
            files = import_from_mirror(args.from_dir, catalog, stage)
        else:
            files = import_walls(args.walls, catalog, stage, wall_sizes(scene))
            surfaces = args.surfaces
            if surfaces is None:
                surfaces = stage / "downloads"
                surfaces.mkdir()
                download_surfaces(surfaces)
            files += import_textures(surfaces, catalog, stage, downloaded=args.surfaces is None)
            files += import_images(surfaces, catalog, stage)
        written = [folder / f.name for f in files]
        for source, dest in zip(files, written, strict=True):
            shutil.copyfile(source, dest)
    catalog_path.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline=newline
    )
    changed = refresh_hashes(folder, required=(catalog_path, *written))
    print(f"imported {len(written)} images into {folder}; {len(changed)} manifest hashes updated")


if __name__ == "__main__":
    main()
