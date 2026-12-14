"""Build a reusable MuJoCo PiPER workcell from the public station in this checkout."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from mujoco_piper import build_robot
from mujoco_workcell import build_workcell

from r2s2r.contracts.collect_assets import AssetManifestFile
from r2s2r.real2sim.assembly.mujoco_catalog import new_asset_directory
from r2s2r.real2sim.importers.station_rig import sha256_file

HERE = Path(__file__).resolve().parent
STATION = HERE.parents[2] / "stations/piper_dual"
CALIBRATION = (
    "camera_calibration.json",
    "robot_constraints.json",
    "tool_frames.json",
    "actuator_response.json",
)


def _inputs() -> dict[str, str]:
    manifest = STATION / "assets/asset_manifest.json"
    for entry in AssetManifestFile.model_validate_json(manifest.read_bytes()).files:
        path = STATION / entry.path
        if not path.resolve().is_relative_to(STATION) or sha256_file(path) != entry.sha256:
            raise ValueError(f"Invalid station input: {entry.path}")
    return {
        "station": sha256_file(manifest),
        **{name: sha256_file(HERE / "assets" / name) for name in CALIBRATION},
        **{
            name: sha256_file(HERE / name)
            for name in ("mujoco_piper.py", "mujoco_workcell.py", "build_workcell.py")
        },
    }


def _files(assets: Path) -> dict[str, str]:
    files = {}
    for path in sorted(assets.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unexpected entry: {path}")
        if path.is_file():
            files[path.relative_to(assets).as_posix()] = sha256_file(path)
    return files


def _check_models(assets: Path) -> None:
    import mujoco

    for name in ("robot.xml", "workcell.xml"):
        model = mujoco.MjModel.from_xml_path(str(assets / name))
        if (model.nq, model.nu, model.ncam) != (16, 14, 3):
            raise ValueError(f"Unexpected PiPER joints, controls or cameras in {name}")
        for side in ("left", "right"):
            model.site(f"{side}_pinch")
            for finger in (1, 2):
                model.geom(f"{side}_gripper_link{finger}_collision_0")
    model.geom("table_collision")
    basket = mujoco.MjSpec.from_file(str(assets / "bin_shallow.xml"))
    basket.body("bin_shallow").add_freejoint()
    basket.compile()


def build(destination: Path) -> dict:
    with new_asset_directory(destination, STATION, HERE) as stage:
        inputs = _inputs()
        assets = stage / "assets"
        assets.mkdir()
        for name in CALIBRATION:
            shutil.copyfile(HERE / "assets" / name, assets / name)
        shutil.copytree(STATION / "assets/robots/piper_dual/licenses", assets / "licenses")
        build_robot(STATION, assets)
        build_workcell(STATION, assets)
        _check_models(assets)
        record = {"inputs": inputs, "files": _files(assets)}
        (stage / "workcell.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def copy_workcell(source: Path, assets: Path) -> None:
    """Use only a local build matching this station, calibration and builder."""
    record = json.loads((source / "workcell.json").read_bytes())
    if record["inputs"] != _inputs():
        raise ValueError("Workcell inputs changed. Rebuild in a new directory.")
    folder = source / "assets"
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected a workcell assets directory")
    if _files(folder) != record["files"]:
        raise ValueError("Workcell file set or SHA-256 changed")
    shutil.copytree(folder, assets)
    _check_models(assets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory outside Git")
    args = parser.parse_args()
    try:
        record = build(args.out.expanduser())
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {"workcell": str(args.out.expanduser().resolve()), "files": len(record["files"])}
        )
    )


if __name__ == "__main__":
    main()
