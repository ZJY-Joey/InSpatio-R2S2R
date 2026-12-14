"""Assemble a simulation-only PiPER task using verified public objects and generated layouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import yaml
from build_workcell import HERE, build, copy_workcell

from r2s2r.cli.assets import subset_defaults
from r2s2r.real2sim.assembly.mujoco_catalog import convert_objects, new_asset_directory
from r2s2r.real2sim.importers import object_packages
from r2s2r.real2sim.importers.station_rig import sha256_file

ARCHIVE = "public_objects.zip"


def _add_product(directory: Path, record: dict, archive: ZipFile) -> dict:
    name = record["object_id"]
    package = directory / name / "product.zip"
    if (
        not package.resolve().is_relative_to(directory.resolve())
        or sha256_file(package) != record["package_sha256"]
    ):
        raise ValueError(f"Product archive changed: {name}")
    model = f"{name}/sim/model.xml"
    with ZipFile(package) as source:
        names = source.namelist()
        if model not in names or len(names) != len(set(names)):
            raise ValueError(f"Invalid archive for {name}")
        if (
            sum(member.file_size for member in source.infolist())
            > object_packages.MAX_PACKAGE_BYTES
        ):
            raise ValueError(f"Converted product exceeds the unpacked size limit: {name}")
        for path in names:
            member = PurePosixPath(path)
            if (
                member.as_posix() != path
                or ":" in path
                or ".." in member.parts
                or "\\" in path
                or not member.is_relative_to(PurePosixPath(name) / "sim")
                or source.getinfo(path).is_dir()
            ):
                raise ValueError(f"Unexpected product member: {path}")
            data = source.read(path)
            if path == model and hashlib.sha256(data).hexdigest() != record["xml_sha256"]:
                raise ValueError(f"Model changed: {name}")
            archive.writestr(ZipInfo(path), data, compress_type=ZIP_DEFLATED)
    return {
        "id": name,
        "name": name,
        "asset_type": "mjcf_archive",
        "mjcf_in_archive": model,
        "mass_kg": record["mass_kg"],
    }


def _layouts(records: list[dict], contract: dict) -> dict:
    """Place the basket at the workspace center, with one clear picking lane per arm."""
    roi = contract["task"]["workspace_roi"]
    xmin, xmax = roi["x_m"]
    ymin, ymax = roi["y_m"]
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    half = contract["assets"]["containers"][0]["outer_width_m"] / 2
    cases = []
    for item in records:
        name = item["object_id"]
        width, depth, _ = item["bounds"]["3"]["size_mm"]
        for side, low, high in (("left", xmin, cx - half), ("right", cx + half, xmax)):
            x = (low + high) / 2
            y = cy - (ymax - ymin) / 8
            if not (0 < width / 1000 < high - low and 0 < depth / 2000 < min(y - ymin, ymax - y)):
                raise ValueError(f"{name} does not fit the {side} starting lane")
            cases.append(
                {
                    "case_id": f"{name}-{side}",
                    "regime": f"public_{side}",
                    "seed": len(cases) + 1,
                    "product": name,
                    "side": side,
                    "item_xy_m": [x, y],
                    "item_yaw_deg": 0.0,
                }
            )
    return {"bin_xy_m": [cx, cy], "bin_yaw_deg": 90.0, "cases": cases}


def _save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _task(task: Path, objects: Path, ids: list[str]) -> dict:
    assets = task / "assets"
    manifest = json.loads((objects / "conversion.json").read_bytes())
    registered = {
        object_packages.resolve_pins(None, source=hub)[0] for hub in object_packages.MIRRORS
    }
    if manifest["catalog_sha256"] not in registered:
        raise ValueError("Unregistered source catalog. Rebuild the converted objects.")
    records = {r["object_id"]: r for r in manifest["objects"]}
    if len(records) != len(manifest["objects"]) or not set(ids) <= records.keys():
        raise ValueError("Select objects listed exactly once in conversion.json")
    selected = [records[key] for key in ids]
    with ZipFile(assets / ARCHIVE, "x") as archive:
        items = [_add_product(objects, row, archive) for row in selected]
    _save(assets / "items_catalog.json", {"archive": ARCHIVE, "items": items})
    contract = yaml.safe_load((HERE / "task_contract.yaml").read_text(encoding="utf-8"))
    contract["project"].update(
        name="piper_public_pickbin", description="Simulated public objects, one placement per arm."
    )
    contract["assets"].update(items={"public": ids}, source_archive=f"assets/{ARCHIVE}")
    contract["hardware"] = {
        "mode": "sim_only",
        "allow_agent_readonly_probe": False,
        "auto_execute_on_real_hardware": False,
        "require_check_only_before_execute": True,
    }
    layouts = _layouts(selected, contract)
    path = assets / "cases_public_dev.json"
    _save(path, layouts)
    ev = contract["evaluation"]
    groups = {}
    for case in layouts["cases"]:
        groups.setdefault(case["regime"], []).append(case["seed"])
    # Leave the original protected partition and acceptance thresholds alone.
    # No sealed layout or robot transport is supplied with this development task.
    ev.update(
        dev_regimes=groups,
        dev_case_manifest="assets/" + path.name,
        dev_case_sha256=sha256_file(path),
    )
    ev["stages"]["stage1"].update(description="Public simulation layouts", regimes=list(groups))
    (task / "task_contract.yaml").write_text(
        yaml.safe_dump(contract, sort_keys=False), encoding="utf-8"
    )
    for name in ("backend.py", "policies/qwen_pickbin.py"):
        (task / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(HERE / name, task / name)
    _save(
        task / "selection.json",
        {
            "catalog_sha256": manifest["catalog_sha256"],
            "objects": selected,
            "archive_sha256": sha256_file(assets / ARCHIVE),
            "workcell_sha256": sha256_file(assets / "workcell.xml"),
        },
    )
    return {
        "objects": ids,
        "dev_cases": len(layouts["cases"]),
        "first_seed": layouts["cases"][0]["seed"],
        "warnings": {r["object_id"]: r["warnings"] for r in selected if r.get("warnings")},
    }


def prepare(
    out: Path,
    ids: list[str],
    *,
    root: Path | None = None,
    subset: str | None = None,
    objects: Path | None = None,
    workcell: Path | None = None,
) -> dict:
    subset_defaults("ids", ids)
    if objects and (root or subset):
        raise ValueError("--objects cannot be combined with --root or --subset")
    selection, default = subset_defaults(subset or "ids", ids)
    download = (root or default).expanduser()
    inputs = [HERE, objects or download]
    if workcell:
        inputs.append(workcell)
    with new_asset_directory(out, *inputs) as task, TemporaryDirectory(dir=task.parent) as tmp:
        if objects is None:
            objects = Path(tmp) / "products"
            convert_objects(download, selection, objects, ids=ids)
        if workcell is None:
            workcell = Path(tmp) / "workcell"
            build(workcell)
        copy_workcell(workcell.expanduser(), task / "assets")
        result = _task(task, objects.expanduser(), ids)
    return {"task": str(out.expanduser().resolve()), **result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new task directory outside Git")
    parser.add_argument(
        "--ids",
        nargs="+",
        action="extend",
        required=True,
        metavar="ID",
        help="public object IDs in case order",
    )
    parser.add_argument("--root", type=Path, help="custom assets fetch directory")
    parser.add_argument(
        "--subset",
        choices=("paper", "train", "ood", "all"),
        help="originally downloaded named subset",
    )
    parser.add_argument("--objects", type=Path, help="reuse a local assets convert output")
    parser.add_argument("--workcell", type=Path, help="reuse a local build_workcell.py output")
    try:
        result = prepare(**vars(parser.parse_args()))
    except (ImportError, OSError, KeyError, RuntimeError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
