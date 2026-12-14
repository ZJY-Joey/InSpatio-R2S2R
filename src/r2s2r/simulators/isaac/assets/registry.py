"""Look up assets by name.

The only source of data is ``asset_manifest.json``. This module does not import the simulator,
so tests can use it directly.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

# Root of the asset data: it holds assets/asset_manifest.json and the files that manifest lists.
# R2S2R_ASSET_ROOT names it (tools/collect/isaac.sh sets it; tools/collect/fetch_assets.py
# downloads the data there). Without it, a user cache directory.
DEFAULT_ROOT = Path.home() / ".cache/r2s2r/collect2-assets"


def asset_root() -> Path:
    """The asset root, read from ``R2S2R_ASSET_ROOT`` on every call."""
    return Path(os.environ.get("R2S2R_ASSET_ROOT") or DEFAULT_ROOT).expanduser().resolve()


def manifest_path() -> Path:
    """``<asset_root()>/assets/asset_manifest.json``, read from the environment on every call."""
    return asset_root() / "assets/asset_manifest.json"


# Values computed once at import, kept for the asset tools in tools/collect/, which import them
# by name and run as one command. They do not follow later changes of R2S2R_ASSET_ROOT inside the
# process; library code calls asset_root() / manifest_path().
ROOT = asset_root()
MANIFEST_PATH = manifest_path()
ROBOT_PRIM = "Robot"  # Name of the robot root prim: the default prim of the robot file, and
# the child of the scene's default prim in a composed (scene + robot) file.


@dataclass(frozen=True)
class Mount:
    """A robot mounted in a scene: mount pose and composed file (scene folder mounts.json)."""

    scene: str
    robot: str
    usd: Path  # Composed file: the scene plus the mounted robot, made by the build_mount.py tool
    T_scene_robot: np.ndarray  # (4, 4): pose of the robot frame in the scene frame
    no_collision: tuple  # ((scene prim, robot prim), ...): overlapping pairs with collision off

    def to_scene(self, pose) -> np.ndarray:
        """4x4 pose in the robot frame -> scene frame. Bit-exact for an identity mount."""
        pose = np.asarray(pose, float)
        return pose if np.array_equal(self.T_scene_robot, np.eye(4)) else self.T_scene_robot @ pose

    def pose7_to_scene(self, pose7) -> tuple:
        """[x, y, z, qx, qy, qz, qw] in the robot frame -> scene frame (unchanged if identity)."""
        if np.array_equal(self.T_scene_robot, np.eye(4)):
            return tuple(float(value) for value in pose7)
        from scipy.spatial.transform import Rotation

        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = Rotation.from_quat(pose7[3:7]).as_matrix(), pose7[:3]
        pose = self.T_scene_robot @ pose
        return (*pose[:3, 3].tolist(), *Rotation.from_matrix(pose[:3, :3]).as_quat().tolist())

    def camera_in_scene(self, camera: dict) -> dict:
        """A calibration-file camera (extrinsics in the robot frame) -> scene frame."""
        if np.array_equal(self.T_scene_robot, np.eye(4)):
            return camera
        pose = self.T_scene_robot @ np.asarray(camera["T_world_optical"], float)
        return {
            **camera,
            "T_world_optical": pose.tolist(),
            "T_optical_world": np.linalg.inv(pose).tolist(),
        }


@dataclass(frozen=True)
class SceneAsset:
    name: str
    usd: Path  # The scene only, without the robot
    mounts: Path  # mounts.json: which robots are mounted in this scene, and where
    table_textures: Path  # Folder: table textures for appearance randomization + catalog.json
    table_top_z_m: float
    table_bounds_m: np.ndarray  # (2, 3): world min and max corners of the table collider
    left_wall_x_m: float  # World x of the left wall face toward the table; all stays right of it
    backdrop_y_m: float  # World y of the backdrop face toward the table; all stays in front

    def mount(self, robot: str = "piper_dual") -> Mount:
        table = json.loads(self.mounts.read_bytes())["robots"]
        if robot not in table:
            raise KeyError(
                f"mounts.json of scene '{self.name}' has no robot '{robot}'; "
                f"registered: {sorted(table)}"
            )
        entry = table[robot]
        return Mount(
            self.name,
            robot,
            self.mounts.parent / entry["usd"],
            np.asarray(entry["T_scene_robot"], float),
            tuple(tuple(pair) for pair in entry["no_collision"]),
        )


@dataclass(frozen=True)
class RobotAsset:
    name: str
    usd: Path
    kinematics: Path  # Folder: per-arm kinematic URDFs and robot.json (export_kinematics.py)
    calibration: Path  # Folder: JSON for cameras, tool frames, drive response, collision limits

    def description(self) -> dict:
        """robot.json: joint names, TCP definitions, per-arm root and base poses (robot frame)."""
        return json.loads((self.kinematics / "robot.json").read_bytes())

    def camera_rig(self) -> dict:
        """Camera calibration. Poses named *world* are in the robot frame; use Mount.camera_in_scene
        for the scene frame."""
        return json.loads((self.calibration / "camera_rig.json").read_bytes())


@dataclass(frozen=True)
class ObjectAsset:
    name: str
    usd: Path
    label_zh: str
    label_en: str
    mass_kg: float
    bounds_m: np.ndarray  # (2, 3): bounding box of the collider in the object frame
    hull_m: np.ndarray  # (N, 3): convex-hull vertices of the collider in the object frame
    default_pose: np.ndarray  # (4, 4): a world pose verified to rest stably on the table
    collision_matches_release: bool


@dataclass(frozen=True)
class ContainerAsset:
    name: str
    usd: Path
    default_pose: np.ndarray  # (4, 4)
    inner_half_extent_m: np.ndarray  # (2,): inner half widths along container x and y
    outer_half_extent_m: np.ndarray  # (2,): outer half widths of the visual model (layout gaps)
    wall_thickness_m: float  # Wall thickness for expert collision checks (inner half + it = wall)
    rim_height_m: float  # Rim height above the container origin
    floor_top_m: float  # Height of the floor top surface above the container origin
    mass_kg: float


@cache
def _load_manifest(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"asset manifest not found: {path}. Download the asset data with "
            "tools/collect/fetch_assets.py, or point R2S2R_ASSET_ROOT at the folder that "
            "holds assets/asset_manifest.json (tools/collect/isaac.sh sets it)."
        )
    return json.loads(path.read_bytes())


def manifest() -> dict:
    """The parsed manifest under the current ``R2S2R_ASSET_ROOT``, cached per path."""
    return _load_manifest(manifest_path())


def _entry(kind: str, name: str) -> dict:
    table = manifest()[kind]
    if name not in table:
        raise KeyError(f"no {kind[:-1]} '{name}' in the asset manifest; available: {sorted(table)}")
    return table[name]


def list_objects() -> list[str]:
    return sorted(manifest()["objects"])


def get_scene(name: str = "workcell_sh") -> SceneAsset:
    entry = _entry("scenes", name)
    root = asset_root()
    return SceneAsset(
        name,
        root / entry["usd"],
        root / entry["mounts"],
        root / entry["table_textures"],
        float(entry["table_top_z_m"]),
        np.asarray(entry["table_bounds_m"], float),
        float(entry["left_wall_x_m"]),
        float(entry["backdrop_y_m"]),
    )


def get_robot(name: str = "piper_dual") -> RobotAsset:
    entry = _entry("robots", name)
    root = asset_root()
    return RobotAsset(
        name, root / entry["usd"], root / entry["kinematics"], root / entry["calibration"]
    )


def get_object(name: str) -> ObjectAsset:
    entry = _entry("objects", name)
    root = asset_root()
    return ObjectAsset(
        name,
        root / entry["usd"],
        entry["label_zh"],
        entry["label_en"],
        float(entry["mass_kg"]),
        np.asarray(entry["bounds_m"], float),
        np.asarray(entry["hull_m"], float),
        np.asarray(entry["default_pose"], float),
        bool(entry["collision_matches_release"]),
    )


def get_container(name: str = "basket_shallow") -> ContainerAsset:
    entry = _entry("containers", name)
    root = asset_root()
    return ContainerAsset(
        name,
        root / entry["usd"],
        np.asarray(entry["default_pose"], float),
        np.asarray(entry["inner_half_extent_m"], float),
        np.asarray(entry["outer_half_extent_m"], float),
        float(entry["wall_thickness_m"]),
        float(entry["rim_height_m"]),
        float(entry["floor_top_m"]),
        float(entry["mass_kg"]),
    )
