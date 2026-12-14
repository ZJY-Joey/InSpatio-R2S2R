"""Import 1K PBR textures (albedo, roughness, normal_gl, optional metallic) into the scene's
table_textures/pbr/ folder for `pick_place_basket_train_rich_dr`.

Usage:
    # 1. Download the textures named in rich_textures_lock.json from Poly Haven (default). The
    #    lock pins their names, not the bytes Poly Haven serves:
    tools/collect/isaac.sh tools/collect/import_rich_textures.py

    # 2. Offline import from a local mirror, a folder holding `<name>/diffuse.jpg` and the other
    #    maps, for example the `table_textures/pbr/` of a machine that already imported them:
    tools/collect/isaac.sh tools/collect/import_rich_textures.py --from-dir /path/to/pbr

    # 3. Re-curate from the Poly Haven API and refresh rich_textures_lock.json:
    tools/collect/isaac.sh tools/collect/import_rich_textures.py --refresh-lock

All downloaded images stay outside git under `R2S2R_ASSET_ROOT`; only the lightweight JSON lock
file lives in the repository. Strictly excludes all APPEARANCE_OOD_TEXTURES,
APPEARANCE_OOD_BASKET_TEXTURES and APPEARANCE_OOD_WALLS to preserve zero-leakage appearance OOD
evaluation.

Textures already in the asset root are kept, so a second run fetches only what is missing.
Only a direct download or a match against the installed download hashes carries Poly Haven
attribution. When a texture fails, the tool lists every failed name and exits with status 1.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from tools.collect.build_mount import refresh_hashes

from r2s2r.simulators.isaac.assets.registry import get_scene
from r2s2r.simulators.isaac.assets.scenes.workcell_sh import scene_cfg
from r2s2r.tasks.pick_place_basket.task_cfg import (
    APPEARANCE_OOD_BASKET_TEXTURES,
    APPEARANCE_OOD_TEXTURES,
    APPEARANCE_OOD_WALLS,
)

HEADERS = {"User-Agent": "r2s2r-pbr-importer/1.0 (CC0 research texture library)"}
API_ASSETS = "https://api.polyhaven.com/assets?t=textures"
API_FILES = "https://api.polyhaven.com/files/{name}"
LOCK_PATH = Path(scene_cfg.__file__).resolve().parent / "rich_textures_lock.json"
MAP_FILES = ("diffuse.jpg", "roughness.jpg", "normal_gl.jpg", "metallic.jpg")

EXCLUDED_NAMES = (
    set(APPEARANCE_OOD_TEXTURES) | set(APPEARANCE_OOD_BASKET_TEXTURES) | set(APPEARANCE_OOD_WALLS)
)

BAD_CATS = {
    "terrain",
    "aerial",
    "snow",
    "bark",
    "asphalt",
    "road",
    "gravel",
    "sand",
    "cobblestone",
    "roofing",
    "collection: moon",
    "collection: verdant_trail",
    "collection: namaqualand",
    "collection: smugglers_cove",
}

BAD_TOKENS = (
    "mud",
    "dirt",
    "soil",
    "grass",
    "moss",
    "leaf",
    "leaves",
    "forest",
    "ground",
    "snow",
    "ice",
    "bark",
    "tree",
    "cliff",
    "boulder",
    "gravel",
    "pebble",
    "sand",
    "beach",
    "moon",
    "crater",
    "lava",
    "asphalt",
    "road",
    "pavement",
    "cobble",
    "roof",
    "shingle",
    "thatch",
    "sewer",
    "manhole",
    "drain",
    "puddle",
    "hay",
    "straw",
    "mulch",
    "compost",
    "debris",
    "aerial",
    "coast",
    "river",
    "creek",
    "volcanic",
    "coral",
    "seafloor",
    "water",
    "fence",
    "hedge",
    "vine",
    "ivy",
    "foliage",
    "bush",
    "fern",
    "needles",
    "sludge",
    "trash",
    "rubble",
    "ruin",
    "destroyed",
    "burned",
    "burnt",
    "charred",
    "grate",
    "crosswalk",
    "climbing",
    "broken",
    "castle",
    "defense",
    "medieval",
    "gutter",
    "shutter",
    "door",
    "window",
    "sign",
    "graffiti",
    "parking",
    "curb",
    "sidewalk",
    "track",
    "rail",
    "log",
    "stump",
    "peeling",
    "damage",
    "cracked_mud",
    "dry_ground",
    "rock_face",
    "rock_wall",
    "rocks",
    "boulders",
    "quarry",
    "tarmac",
    "vent",
    "wire",
    "mesh_fence",
    "chainlink",
    "barbed",
    "rusty_car",
)

TABLE_QUOTAS = {
    "wood": 56,
    "stone_tile_marble": 42,
    "fabric_leather": 38,
    "concrete_plaster": 30,
    "metal": 16,
}

# A metallic map darker than this on average is left out of the catalog entry: the surface is
# not a metal (fabrics whose map is all but black).
METALLIC_MIN_MEAN = 0.02
# For metals without a metallic map, the blue channel of the "arm" map is used when its average
# is above this.
ARM_METALLIC_MIN_MEAN = 0.05

WALL_QUOTAS = {
    "brick": 32,
    "plaster_paint": 28,
    "concrete_wall": 18,
    "wood_panel_wall": 14,
    "stone_tile_wall": 10,
}


def fetch_bytes(url: str, retries: int = 3, timeout: int = 25) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last_err}")


def fetch_json(url: str) -> dict:
    return json.loads(fetch_bytes(url).decode("utf-8"))


def spaced_pick(items: list[str], limit: int) -> list[str]:
    if len(items) <= limit:
        return list(items)
    if limit <= 0:
        return []
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


def curate_assets(all_assets: dict) -> dict[str, dict]:
    """Curate balanced tabletop + wall Poly Haven assets, strictly OOD-disjoint."""
    table_buckets: dict[str, list[str]] = collections.defaultdict(list)
    wall_buckets: dict[str, list[str]] = collections.defaultdict(list)

    for name, info in sorted(all_assets.items()):
        if name in EXCLUDED_NAMES or name.startswith("wall_"):
            continue
        low = name.lower()
        if any(tok in low for tok in BAD_TOKENS):
            continue
        cats = set(info.get("categories", []))
        if cats & BAD_CATS:
            continue

        # Tabletop candidates exclude explicit *_wall* assets to keep tabletops clean.
        if "wall" not in low:
            if "metal" in cats or any(
                k in low
                for k in (
                    "metal",
                    "steel",
                    "iron",
                    "copper",
                    "brass",
                    "bronze",
                    "aluminum",
                    "plate",
                    "corrugated",
                    "zinc",
                    "galvanized",
                )
            ):
                if "rust_coarse" not in low and "hole" not in low:
                    table_buckets["metal"].append(name)
            elif (
                "wood" in cats
                or "raw wood" in cats
                or any(
                    k in low
                    for k in (
                        "wood",
                        "oak",
                        "pine",
                        "plank",
                        "parquet",
                        "laminate",
                        "plywood",
                        "veneer",
                        "bamboo",
                        "cork",
                        "herringbone",
                        "walnut",
                        "birch",
                        "maple",
                        "teak",
                        "cherry",
                    )
                )
            ):
                if "siding" not in low and "cladding" not in low:
                    table_buckets["wood"].append(name)
            elif cats & {
                "fabric",
                "leather",
                "cotton",
                "denim",
                "wool",
                "fleece",
                "stretchy",
            } or any(
                k in low
                for k in (
                    "fabric",
                    "cloth",
                    "linen",
                    "canvas",
                    "carpet",
                    "rug",
                    "velvet",
                    "denim",
                    "leather",
                    "burlap",
                    "towel",
                    "knitted",
                    "woven",
                    "felt",
                    "silk",
                    "tartan",
                    "plaid",
                    "suede",
                    "curtain",
                )
            ):
                table_buckets["fabric_leather"].append(name)
            elif (
                (
                    "tiles" in cats
                    or any(
                        k in low
                        for k in (
                            "marble",
                            "granite",
                            "terrazzo",
                            "tile",
                            "ceramic",
                            "porcelain",
                            "slate",
                            "travertine",
                            "quartz",
                            "onyx",
                            "mosaic",
                            "checker",
                            "stone_tile",
                        )
                    )
                )
                and "brick" not in cats
                and "rock" not in cats
            ):
                table_buckets["stone_tile_marble"].append(name)
            elif (
                cats & {"plaster", "concrete", "plaster-concrete"}
                and "brick" not in cats
                and "rock" not in cats
                and (
                    "floor" in cats
                    or "indoor" in cats
                    or "clean" in cats
                    or "smooth" in low
                    or "polished" in low
                    or "concrete" in low
                )
            ):
                table_buckets["concrete_plaster"].append(name)

        # Wall candidates
        if "brick" in cats or "brick" in low:
            if "floor" not in low and "paver" not in low and "paving" not in low:
                wall_buckets["brick"].append(name)
        elif (
            "plaster" in cats
            or any(
                k in low
                for k in (
                    "plaster",
                    "stucco",
                    "wallpaper",
                    "painted_wall",
                    "beige_wall",
                    "yellow_wall",
                    "grey_wall",
                    "white_wall",
                    "blue_wall",
                    "green_wall",
                )
            )
        ) and "floor" not in cats:
            wall_buckets["plaster_paint"].append(name)
        elif "wall" in cats and (cats & {"concrete", "plaster-concrete"}):
            wall_buckets["concrete_wall"].append(name)
        elif "wall" in cats and (
            "wood" in cats or "wood" in low or "plank" in low or "bamboo" in low or "siding" in low
        ):
            wall_buckets["wood_panel_wall"].append(name)
        elif "wall" in cats and (
            "tiles" in cats or "tile" in low or "slate" in low or "stone" in low or "block" in low
        ):
            wall_buckets["stone_tile_wall"].append(name)

    selected_table: dict[str, str] = {}
    for cat, quota in TABLE_QUOTAS.items():
        for name in spaced_pick(table_buckets[cat], quota):
            selected_table[name] = cat

    selected_wall: dict[str, str] = {}
    for cat, quota in WALL_QUOTAS.items():
        fresh = [n for n in wall_buckets[cat] if n not in selected_table]
        overlap = [n for n in wall_buckets[cat] if n in selected_table]
        picked = spaced_pick(fresh, quota)
        if len(picked) < quota:
            picked += spaced_pick(overlap, quota - len(picked))
        for name in picked:
            selected_wall[name] = cat

    curated: dict[str, dict] = {}
    for name in sorted(set(selected_table) | set(selected_wall)):
        roles = []
        cat = ""
        if name in selected_table:
            roles.append("table")
            cat = selected_table[name]
        if name in selected_wall:
            roles.append("wall")
            if not cat:
                cat = selected_wall[name]
        curated[name] = {"roles": sorted(roles), "category": cat}

    if set(curated) & EXCLUDED_NAMES:
        raise ValueError("appearance OOD leakage detected in curated assets")
    return curated


def pick_1k_url(files_data: dict, map_key: str) -> tuple[str, str] | None:
    node = files_data.get(map_key)
    if not isinstance(node, dict):
        return None
    res = node.get("1k") or node.get("2k")
    if not isinstance(res, dict):
        return None
    for fmt in ("jpg", "png"):
        if fmt in res and isinstance(res[fmt], dict) and "url" in res[fmt]:
            return res[fmt]["url"], fmt
    return None


def download_and_save_image(url: str, dest: Path, mode: str = "RGB", max_size: int = 1024) -> None:
    raw = fetch_bytes(url)
    with Image.open(io.BytesIO(raw)) as img:
        img.load()
        converted = img.convert(mode)
        if max(converted.size) > max_size:
            converted = converted.resize((max_size, max_size), Image.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        converted.save(dest, format="JPEG", quality=90, optimize=True)


def _entry_from_local_dir(
    name: str,
    meta: dict,
    asset_dir: Path,
    *,
    downloaded: bool = False,
    previous: dict | None = None,
) -> dict | None:
    """Index the maps in one directory. A texture name alone cannot establish provenance.

    Only use the installed catalog for previous download hashes. Never accept a mirror's
    own claims as evidence. Match the entire set of maps, including optional ones.
    """
    diff_path = asset_dir / "diffuse.jpg"
    if not diff_path.is_file():
        return None
    with Image.open(diff_path) as im:
        dims = list(im.size)
    entry: dict = {
        "file": f"pbr/{name}/diffuse.jpg",
        "dimensions": dims,
        "roughness": 0.65,
        "roles": sorted(meta["roles"]),
        "category": meta["category"],
        "source": "local files (unverified)",
        "license": "NOASSERTION",
    }
    prior_hashes = (previous or {}).get("polyhaven_sha256")
    if downloaded or prior_hashes:
        digests = {
            filename: hashlib.sha256((asset_dir / filename).read_bytes()).hexdigest()
            for filename in MAP_FILES
            if (asset_dir / filename).is_file()
        }
        if downloaded or digests == prior_hashes:
            entry["source"] = f"Poly Haven ({name}, CC0)"
            entry["license"] = "CC0"
            entry["polyhaven_sha256"] = digests
    rough_path = asset_dir / "roughness.jpg"
    if rough_path.is_file():
        with Image.open(rough_path) as im:
            vals = np.asarray(im.convert("L"), dtype=np.float32)
        entry["roughness"] = round(float(vals.mean()) / 255.0, 3)
        entry["roughness_map"] = f"pbr/{name}/roughness.jpg"
    if (asset_dir / "normal_gl.jpg").is_file():
        entry["normal_map"] = f"pbr/{name}/normal_gl.jpg"
    metal_path = asset_dir / "metallic.jpg"
    if metal_path.is_file():
        with Image.open(metal_path) as im:
            vals = np.asarray(im.convert("L"), dtype=np.float32)
        metallic = float(vals.mean()) / 255.0
        if metallic > METALLIC_MIN_MEAN:
            entry["metallic"] = round(metallic, 3)
            entry["metallic_map"] = f"pbr/{name}/metallic.jpg"
    return entry


def import_from_mirror(
    name: str, meta: dict, src_root: Path, pbr_root: Path, *, previous: dict | None = None
) -> tuple[str, dict | None, str | None]:
    src_dir = src_root / name
    if not (src_dir / "diffuse.jpg").is_file():
        return name, None, f"missing {src_dir / 'diffuse.jpg'}"
    dst_dir = pbr_root / name
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in MAP_FILES:
        src_file = src_dir / fname
        if src_file.is_file():
            shutil.copy2(src_file, dst_dir / fname)
    entry = _entry_from_local_dir(name, meta, dst_dir, previous=previous)
    return name, entry, None if entry else "failed to index copied maps"


def download_asset(
    name: str, meta: dict, pbr_root: Path, force: bool = False, *, previous: dict | None = None
) -> tuple[str, dict | None, str | None]:
    out_dir = pbr_root / name
    if not force:
        existing = _entry_from_local_dir(name, meta, out_dir, previous=previous)
        if existing is not None:
            return name, existing, None
    # The maps go to a staging folder that takes the texture's name only when all of them are in
    # place: an interrupted run leaves no folder that a later run would take for a complete one.
    staging = pbr_root / f".{name}.partial"
    try:
        shutil.rmtree(staging, ignore_errors=True)
        files_data = fetch_json(API_FILES.format(name=name))
        diff_info = pick_1k_url(files_data, "Diffuse") or pick_1k_url(files_data, "col_1")
        if diff_info is None:
            return name, None, "no Diffuse 1k map"
        download_and_save_image(diff_info[0], staging / "diffuse.jpg", mode="RGB")

        rough_info = pick_1k_url(files_data, "Rough")
        if rough_info is not None:
            download_and_save_image(rough_info[0], staging / "roughness.jpg", mode="L")

        nor_info = pick_1k_url(files_data, "nor_gl")
        if nor_info is not None:
            download_and_save_image(nor_info[0], staging / "normal_gl.jpg", mode="RGB")

        metal_info = pick_1k_url(files_data, "Metal")
        if metal_info is not None:
            download_and_save_image(metal_info[0], staging / "metallic.jpg", mode="L")
        elif meta["category"] == "metal":
            arm_info = pick_1k_url(files_data, "arm")
            if arm_info is not None:
                raw = fetch_bytes(arm_info[0])
                with Image.open(io.BytesIO(raw)) as img:
                    img.load()
                    b_ch = img.convert("RGB").split()[2]
                    if max(b_ch.size) > 1024:
                        b_ch = b_ch.resize((1024, 1024), Image.LANCZOS)
                    m_mean = float(np.asarray(b_ch, dtype=np.float32).mean() / 255.0)
                    if m_mean > ARM_METALLIC_MIN_MEAN:
                        b_ch.save(
                            staging / "metallic.jpg", format="JPEG", quality=90, optimize=True
                        )

        shutil.rmtree(out_dir, ignore_errors=True)
        staging.rename(out_dir)
        entry = _entry_from_local_dir(name, meta, out_dir, downloaded=True)
        return name, entry, None if entry else "failed to index downloaded maps"
    except Exception as exc:
        shutil.rmtree(staging, ignore_errors=True)
        return name, None, str(exc)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workers", type=int, default=12, help="concurrent download workers")
    parser.add_argument(
        "--from-dir",
        type=Path,
        default=None,
        help="offline mirror folder containing <asset_name>/diffuse.jpg (+ roughness/normal_gl/metallic)",
    )
    parser.add_argument(
        "--refresh-lock",
        action="store_true",
        help="re-curate from Poly Haven API and rewrite rich_textures_lock.json",
    )
    parser.add_argument(
        "--force", action="store_true", help="re-download even if files already exist"
    )
    args = parser.parse_args()
    if args.from_dir is not None:
        if args.refresh_lock:
            parser.error("--from-dir cannot refresh the lock from the network")
        if not LOCK_PATH.is_file():
            parser.error("--from-dir requires the existing rich_textures_lock.json")

    scene = get_scene("workcell_sh")
    folder = scene.table_textures
    pbr_root = folder / "pbr"
    catalog_path = folder / "catalog.json"

    if args.refresh_lock or not LOCK_PATH.is_file():
        print("Fetching Poly Haven texture catalog to refresh lock file...")
        target_assets = curate_assets(fetch_json(API_ASSETS))
    else:
        target_assets = json.loads(LOCK_PATH.read_text(encoding="utf-8"))["assets"]

    raw = catalog_path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    catalog = json.loads(raw)
    materials = catalog["materials"]
    print(f"Preparing {len(target_assets)} 1K PBR assets into {pbr_root} ...")
    t0 = time.monotonic()
    succeeded: dict[str, dict] = {}
    failed: list[tuple[str, str]] = []

    if args.from_dir is not None:
        mirror_root = args.from_dir / "pbr" if (args.from_dir / "pbr").is_dir() else args.from_dir
        for name, meta in sorted(target_assets.items()):
            _, entry, err = import_from_mirror(
                name, meta, mirror_root, pbr_root, previous=materials.get(name)
            )
            if entry is not None:
                succeeded[name] = entry
            else:
                failed.append((name, err or "unknown"))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    download_asset, name, meta, pbr_root, args.force, previous=materials.get(name)
                )
                for name, meta in sorted(target_assets.items())
            ]
            for done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                name, entry, err = fut.result()
                if entry is not None:
                    succeeded[name] = entry
                else:
                    failed.append((name, err or "unknown"))
                if done % 50 == 0 or done == len(target_assets):
                    print(
                        f"  progress: {done}/{len(target_assets)} "
                        f"(ok={len(succeeded)}, err={len(failed)}, {time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )

    if args.refresh_lock:
        lock_payload = {
            "schema_version": 1,
            "license": "CC0-1.0",
            "source": "Poly Haven (https://polyhaven.com/textures)",
            "resolution": "1k",
            "assets": {
                name: {"roles": entry["roles"], "category": entry["category"]}
                for name, entry in sorted(succeeded.items())
            },
        }
        LOCK_PATH.write_text(
            json.dumps(lock_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Updated lock file: {LOCK_PATH} ({len(succeeded)} assets)")

    written: list[Path] = []
    for name, entry in sorted(succeeded.items()):
        materials[name] = entry
        for key in ("file", "roughness_map", "normal_map", "metallic_map"):
            if key in entry:
                written.append(folder / entry[key])

    catalog_path.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline=newline,
    )
    changed = refresh_hashes(folder, required=(catalog_path, *written))
    print(
        f"Imported {len(succeeded)} PBR assets into {pbr_root} in {time.monotonic() - t0:.1f}s "
        f"({len(changed)} manifest hashes updated, {len(failed)} failed)."
    )
    if failed:
        # The assets that did succeed are in the catalog; running again fetches only the rest.
        print(f"{len(failed)} assets failed:")
        for name, error in sorted(failed):
            print(f"  {name}: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
