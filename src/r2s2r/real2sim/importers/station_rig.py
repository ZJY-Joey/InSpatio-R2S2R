"""Station geometry for world assembly, read from a station calibration.

The default source is the ``calibration.json`` that ``r2s2r piper solve`` writes
(``r2s2r.piper_station_calibration/v0``, rigid model). A rig file of an older layout is read only
to reproduce recordings made before that calibration existed. Both give the same structure:
where each arm's base and each camera are, in a world frame whose z axis points up out of the
table. Transforms are 4x4, metres; ``a_from_b`` maps coordinates in frame b to frame a; camera
frames are optical (x right, y down, z forward).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CALIBRATION_SPEC = "r2s2r.piper_station_calibration/v0"


@dataclass(frozen=True)
class Camera:
    kmat: np.ndarray
    size: tuple[int, int]  # width, height
    arm: str | None  # the arm that carries it; None for a camera fixed in the world
    link: str | None  # the link it is mounted on (arm cameras)
    pose: np.ndarray  # world_from_camera (fixed) or link_from_camera (on an arm)


@dataclass(frozen=True)
class Rig:
    bases: dict[str, np.ndarray]  # world_from_base per arm
    cameras: dict[str, Camera]  # one fixed camera, and one per arm under the arm's name
    source: dict

    @property
    def fixed_camera(self) -> str:
        return next(name for name, camera in self.cameras.items() if camera.arm is None)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path: str | Path, start: Path) -> str:
    """``path`` as seen from the folder ``start``: records keep paths relative to themselves."""
    return Path(os.path.relpath(Path(path).resolve(), Path(start).resolve())).as_posix()


def load_calibration(path: str | Path, urdfs: dict[str, Path] | None = None) -> Rig:
    """The rig of a ``calibration.json``. Refuses anything but the rigid default model, and a
    robot description other than the one the calibration was solved with (``urdfs``: the
    description each arm will be simulated from)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("spec") != CALIBRATION_SPEC:
        raise ValueError(f"{path}: expected spec {CALIBRATION_SPEC}, found {data.get('spec')!r}")
    for arm, record in data["arms"].items():
        if any(record.get("joint_offsets_rad", ())):
            raise ValueError(
                f"{path}: arm {arm} carries joint offsets. That file is the diagnostic model; "
                "worlds are assembled from the rigid calibration.json only"
            )
    solved_with = data.get("inputs", {}).get("urdf", {}).get("sha256")
    for arm, urdf in (urdfs or {}).items():
        if solved_with != sha256_file(urdf):
            raise ValueError(
                f"{urdf} (arm {arm}) is not the robot description this calibration was solved "
                f"with (sha256 {solved_with}); a calibration holds for that description only"
            )
    cameras = {}
    for name, record in data["cameras"].items():
        intrinsics = record["intrinsics"]
        if any(intrinsics.get("D", ())):
            raise ValueError(f"{path}: camera {name} has lens distortion, which is not modelled")
        key = next(k for k in record if k.startswith("T_") and k.endswith("_camera"))
        on_arm = record["parent"] != "world"
        cameras[name] = Camera(
            kmat=np.array(intrinsics["K"], float),
            size=(int(intrinsics["width"]), int(intrinsics["height"])),
            arm=name if on_arm else None,
            link=key[2:-7] if on_arm else None,
            pose=np.array(record[key]["matrix"], float),
        )
    bases = {
        arm: np.array(r["T_world_base"]["matrix"], float) for arm, r in sorted(data["arms"].items())
    }
    if sorted(c.arm for c in cameras.values() if c.arm) != sorted(bases) or (
        sum(c.arm is None for c in cameras.values()) != 1
    ):
        raise ValueError(f"{path}: expected one fixed camera and one camera on each arm")
    source = {"kind": "calibration", "spec": data["spec"], "sha256": sha256_file(path)}
    return Rig(bases, cameras, {**source, "urdf_sha256": solved_with})


def load_legacy_rig(path: str | Path, profile: str = "vga") -> Rig:
    """The rig of an older rig file: ``robot_bases.<arm>`` (world from base), ``cameras.top``
    with ``T_world_optical`` and ``cameras.<arm>_wrist`` with ``T_<link>_optical``, intrinsics
    under ``profiles.<profile>``. Not the default: for recordings that predate
    ``calibration.json``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    bases = {arm: np.array(pose, float) for arm, pose in sorted(data["robot_bases"].items())}

    def camera(record: dict, arm: str | None) -> Camera:
        shot = record["profiles"][profile]
        if any(shot.get("D", ())):
            raise ValueError(f"{path}: a camera has lens distortion, which is not modelled")
        wanted = "T_world_optical" if arm is None else None
        key = wanted or next(
            k for k in record if k.startswith("T_") and k.endswith("_optical") and "world" not in k
        )
        width, height = shot["resolution_wh"]
        return Camera(
            kmat=np.array(shot["K"], float),
            size=(int(width), int(height)),
            arm=arm,
            link=None if arm is None else key[2:-8],
            pose=np.array(record[key], float),
        )

    cameras = {"front": camera(data["cameras"]["top"], None)}
    for arm in bases:
        cameras[arm] = camera(data["cameras"][f"{arm}_wrist"], arm)
    return Rig(bases, cameras, {"kind": "legacy_rig", "sha256": sha256_file(path)})
