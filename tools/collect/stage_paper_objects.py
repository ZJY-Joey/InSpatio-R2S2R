"""Build a new Isaac workcell from verified objects and the bundled PiPER station or a custom export."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from r2s2r.cli.assets import subset_defaults
from r2s2r.contracts.collect_assets import AssetManifestFile
from r2s2r.real2sim.assembly import collect_export
from r2s2r.real2sim.importers import object_asset, object_packages
from r2s2r.real2sim.importers.station_rig import sha256_file

MANIFEST = Path("assets/asset_manifest.json")


def _copy_station(source: Path, stage: Path) -> dict:
    """Copy only listed station inputs. Never overlay an existing product model."""
    manifest = AssetManifestFile.model_validate_json((source / MANIFEST).read_bytes())
    for entry in manifest.files:
        path = Path(entry.path)
        if not path.is_relative_to("assets") or ".." in path.parts or path == MANIFEST:
            raise ValueError(f"Invalid station path: {entry.path}")
        if path.is_relative_to(object_packages.PRODUCTS) or path.is_relative_to(
            "assets/textures/products"
        ):
            continue
        target = stage / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with (source / path).open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if sha256_file(target) != entry.sha256:
            raise ValueError(f"Station SHA-256 mismatch: {path}")
    data = manifest.model_dump(by_alias=True)
    data["objects"] = {}
    for section, key in (
        ("scenes", "workcell_sh"),
        ("robots", "piper_dual"),
        ("containers", "basket_shallow"),
    ):
        path = Path(data[section][key]["usd"])
        if not path.is_relative_to("assets") or ".." in path.parts or not (stage / path).is_file():
            raise ValueError(f"Missing station model: {key}")
    return data


def prepare(station: Path, root: Path, out: Path, subset: str, ids: list[str]) -> Path:
    """Stage a separate product selection without writing to either input tree."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new workcell directory: {out}")
    if any(out.resolve().is_relative_to(base.resolve()) for base in (root, station)):
        raise ValueError("Choose a workcell outside the station and download directories")
    if any((p / ".git").exists() for p in out.resolve().parents):
        raise ValueError("Choose a workcell outside Git checkouts")

    selection, _ = subset_defaults(subset, ids)
    digest, _ = object_packages.resolve_pins(None, root=root)
    object_packages.verify(root, selection, digest)
    available = {p.parent.name for p in (root / object_packages.PRODUCTS).glob("*/model.usdc")}
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= available:
        raise ValueError(f"Select unique object IDs from the verified {subset} subset")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "workcell"
        data = _copy_station(station, stage)
        table_z = data["scenes"]["workcell_sh"]["table_top_z_m"]
        for name in ids:
            folder = object_packages.PRODUCTS / name
            shutil.copytree(root / folder, stage / folder)
            model = folder / "model.usdc"
            record = object_asset.inspect_usd(str(stage / model), str(Path(temp) / name), name)
            physics = record["physics"]
            authored = physics["in_asset"]
            if not authored["rigid_body"] or not authored["colliders"]:
                raise ValueError(f"{name} needs an authored rigid body and colliders")
            pose = collect_export._default_resting_pose(record, np.eye(4), 0)
            pose[2, 3] += table_z
            _, entry = collect_export._object_manifest_entry(
                name, record, model.as_posix(), pose, np.eye(4), table_z
            )
            data["objects"][name] = dict(entry, physics=physics)
        data["provenance"]["paper_objects"] = {
            "catalog_sha256": digest,
            "subset": subset,
            "ids": ids,
        }
        collect_export._refresh_manifest_files(stage / "assets", data)
        stage.rename(out)
    return out / MANIFEST


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--station",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "stations/piper_dual",
        help="PiPER station export (default: bundled simulation workcell)",
    )
    parser.add_argument("--root", type=Path, help="Verified r2s2r assets fetch directory")
    parser.add_argument(
        "--subset",
        choices=["paper", "train", "ood", "all", "ids"],
        default="paper",
        help="download to verify (use ids and repeat the full ID list for an --ids download)",
    )
    parser.add_argument("--out", type=Path, required=True, help="New external workcell directory")
    parser.add_argument(
        "--ids", nargs="+", required=True, help="Public object IDs, e.g. obj_000002"
    )
    args = parser.parse_args()
    try:
        _, default = subset_defaults(args.subset, args.ids)
        manifest = prepare(args.station, args.root or default, args.out, args.subset, args.ids)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps({"manifest": str(manifest), "objects": args.ids}))


if __name__ == "__main__":
    main()
