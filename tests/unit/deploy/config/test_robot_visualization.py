from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shutil
import struct
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tests.unit.deploy._piper_urdf import write_test_urdf

import r2s2r.deploy.robots.models  # noqa: F401
from r2s2r.deploy.robots.models.utils import RobotVisConfig, UrdfScene
from r2s2r.deploy.robots.models.zoo import agilex_piper
from r2s2r.deploy.robots.models.zoo.agilex_piper import AgilexPiper
from r2s2r.deploy.robots.models.zoo.ur5e import UR5e
from r2s2r.deploy.robots.registry import ROBOT_REGISTRY
from r2s2r.deploy.ui.console import transform_worker

FLANGE_OFFSET_M = 0.0045  # gripper_base of the kinematic URDF beyond the visual URDF's
REFERENCE_URDFS = (AgilexPiper.URDF, AgilexPiper.VISUAL_URDF, UR5e.URDF)
SOURCES = ["synthetic", "installed"] if any(p.exists() for p in REFERENCE_URDFS) else ["synthetic"]


def test_registered_urdf_paths_match_the_reference_manifest():
    root = Path(__file__).resolve().parents[4]
    lock = root / "manifests/reference_assets.sha256"
    hashes = {
        name: digest for digest, name in (s.split("  ", 1) for s in lock.read_text().splitlines())
    }
    paths = {p.relative_to(root).as_posix() for p in REFERENCE_URDFS}
    assert paths == {name for name in hashes if name.endswith(".urdf")}
    if "installed" in SOURCES:
        for name in paths:
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == hashes[name]


@pytest.fixture(params=SOURCES)
def piper_models(request, tmp_path, monkeypatch):
    """Run on generated models everywhere and repeat on the originals when installed."""
    if request.param == "synthetic":
        monkeypatch.setattr(AgilexPiper, "URDF", write_test_urdf(tmp_path, visual=False))
        monkeypatch.setattr(AgilexPiper, "VISUAL_URDF", write_test_urdf(tmp_path, visual=True))


def test_scene_transforms_serialize_shared_urdf_updates(piper_models):
    scene = UrdfScene(ROBOT_REGISTRY.build("agilex_piper"))
    active = 0
    max_active = 0
    guard = threading.Lock()
    entered = threading.Event()

    def part_transforms(_part, _qpos_part: np.ndarray, _base: np.ndarray) -> dict:
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
            entered.set()
        time.sleep(0.05)
        with guard:
            active -= 1
        return {}

    scene._part_transforms = part_transforms  # type: ignore[method-assign]

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(scene.transforms, np.zeros(14, dtype=np.float32))
        assert entered.wait(timeout=1.0)
        second = executor.submit(scene.transforms, np.ones(14, dtype=np.float32))
        first.result()
        second.result()

    assert max_active == 1


# --- PiPER: one URDF for kinematics, another for the console's 3D view ---


def _joints(urdf: Path) -> dict[str, ET.Element]:
    return {joint.get("name"): joint for joint in ET.parse(urdf).getroot().iter("joint")}


def _actuated(urdf: Path) -> list[str]:
    """Names of the joints an array configuration drives, in URDF order."""
    return [name for name, joint in _joints(urdf).items() if joint.get("type") != "fixed"]


def _scene_of(urdf: Path) -> UrdfScene:
    """The PiPER console scene with both arms drawn from `urdf`."""
    robot = ROBOT_REGISTRY.build("agilex_piper")
    parts = tuple(dataclasses.replace(part, urdf_path=urdf) for part in robot.vis_config.parts)
    return UrdfScene(SimpleNamespace(name=robot.name, vis_config=RobotVisConfig(parts=parts)))


def _copy_visual_urdf(folder: Path) -> Path:
    """The visual URDF in a `piper_description/urdf/` of its own, with no meshes beside it."""
    target = folder / "piper_description" / "urdf" / AgilexPiper.VISUAL_URDF.name
    target.parent.mkdir(parents=True)
    shutil.copyfile(AgilexPiper.VISUAL_URDF, target)
    return target


def _decode_transform_blob(blob: bytes) -> tuple[int, list[str], np.ndarray]:
    assert blob[:8] == b"INSPXFM1"
    n_frames, n_geoms, header_length = struct.unpack("<III", blob[8:20])
    keys = json.loads(blob[20 : 20 + header_length].decode("utf-8"))
    floats = np.frombuffer(blob[20 + header_length :], dtype="<f4")
    assert len(keys) == n_geoms
    assert floats.size == n_frames * n_geoms * 16
    return n_frames, keys, floats


def test_piper_draws_the_visual_urdf_and_solves_with_the_kinematic_one(monkeypatch, piper_models):
    robot = ROBOT_REGISTRY.build("agilex_piper")

    assert AgilexPiper.URDF.name == "piper_description.urdf"
    assert AgilexPiper.VISUAL_URDF.name == "piper_visual.urdf"
    assert AgilexPiper.URDF.is_file()
    assert AgilexPiper.VISUAL_URDF.is_file()
    assert [part.urdf_path for part in robot.vis_config.parts] == [AgilexPiper.VISUAL_URDF] * 2

    calls = []

    def fake_pyroki_arms(urdf, arms, **kwargs):
        calls.append((urdf, arms, kwargs))
        return "solver"

    monkeypatch.setattr(agilex_piper, "_PYROKI_IMPORT_ERROR", None)
    monkeypatch.setattr(agilex_piper, "pyroki_arms", fake_pyroki_arms)

    assert robot.build_kinematics(initial_qpos_groups=[[0.0] * 7] * 2) == "solver"
    assert calls == [
        (
            AgilexPiper.URDF,
            [{"joints": AgilexPiper.ARM_JOINTS, "eef_link": "gripper_base"}] * 2,
            {"initial_qpos_groups": [[0.0] * 7] * 2},
        )
    ]


def test_piper_kinematic_urdf_holds_kinematics_only(piper_models):
    root = ET.parse(AgilexPiper.URDF).getroot()
    joints = _joints(AgilexPiper.URDF)

    for tag in ("visual", "collision", "inertial", "mesh"):
        assert root.find(f".//{tag}") is None, tag
    assert [joints[name].get("type") for name in AgilexPiper.ARM_JOINTS] == ["revolute"] * 6
    assert _actuated(AgilexPiper.URDF)[:6] == list(AgilexPiper.ARM_JOINTS)
    links = {link.get("name") for link in root.iter("link")}
    assert {"link6", "flange_link", "gripper_base", "camera_link"} <= links
    # gripper_base hangs from link6 through flange_link, 4.5 mm along the tool axis.
    assert joints["flange_joint"].find("parent").get("link") == "link6"
    assert joints["gripper_base_joint"].find("parent").get("link") == "flange_link"
    assert joints["gripper_base_joint"].find("child").get("link") == "gripper_base"
    offsets = [
        [float(value) for value in joints[name].find("origin").get("xyz").split()]
        for name in ("flange_joint", "gripper_base_joint")
    ]
    np.testing.assert_allclose(np.sum(offsets, axis=0), [0.0, 0.0, FLANGE_OFFSET_M], atol=1e-7)


def test_piper_gripper_segments_drive_the_joints_of_the_visual_urdf(piper_models):
    joints = _joints(AgilexPiper.VISUAL_URDF)
    actuated = _actuated(AgilexPiper.VISUAL_URDF)
    part = ROBOT_REGISTRY.build("agilex_piper").vis_config.parts[0]
    (gripper,) = [seg for seg in AgilexPiper.GRIPPER_SEGMENTS if "gripper" in seg]
    arm = [0.1, 0.2, -0.3, 0.4, 0.5, -0.6]

    assert actuated == [*AgilexPiper.ARM_JOINTS, "joint7", "joint8"]
    closed = part.qpos_to_cfg(np.array([*arm, gripper["range"][0]]))
    opened = part.qpos_to_cfg(np.array([*arm, gripper["range"][1]]))

    # One value per actuated joint; the arm passes through; the fingers span their limits.
    assert closed.shape == opened.shape == (len(actuated),)
    np.testing.assert_allclose(opened[:6], arm)
    np.testing.assert_allclose(closed[6:], [0.0, 0.0])
    finger_limits = [
        float(joints["joint7"].find("limit").get("upper")),
        float(joints["joint8"].find("limit").get("lower")),
    ]
    np.testing.assert_allclose(opened[6:], finger_limits)
    assert finger_limits == [0.035, -0.035]


def test_piper_visual_urdf_is_the_kinematic_arm_with_a_shorter_flange(piper_models):
    import yourdfpy

    kinematic = yourdfpy.URDF.load(str(AgilexPiper.URDF), load_meshes=False)
    visual = yourdfpy.URDF.load(str(AgilexPiper.VISUAL_URDF), load_meshes=False)

    for values in ([0.0] * 6, [0.3, 1.2, -1.0, 0.4, 0.5, -0.7], [-1.1, 2.0, -2.2, -1.0, -0.9, 1.5]):
        configuration = dict(zip(AgilexPiper.ARM_JOINTS, values, strict=True))
        kinematic.update_cfg(configuration)
        visual.update_cfg(configuration)
        # The same arm up to link6, within the rounding of the two files (0.1 mm).
        np.testing.assert_allclose(
            kinematic.get_transform("link6", "base_link"),
            visual.get_transform("link6", "base_link"),
            atol=1e-4,
        )
        # The kinematic gripper_base lies 4.5 mm further along the tool axis.
        shown = visual.get_transform("gripper_base", "base_link")
        solved = kinematic.get_transform("gripper_base", "base_link")
        offset = shown[:3, :3].T @ (solved[:3, 3] - shown[:3, 3])
        np.testing.assert_allclose(offset, [0.0, 0.0, FLANGE_OFFSET_M], atol=1e-4)
        np.testing.assert_allclose(solved[:3, :3], shown[:3, :3], atol=1e-4)


@pytest.mark.parametrize("description", ["visual_urdf_without_meshes", "kinematic_urdf"])
def test_scene_without_geometry_is_empty_not_broken(tmp_path, description, piper_models):
    """Meshes are not in git, and a kinematic URDF names none: the 3D view has nothing to draw."""
    if description == "visual_urdf_without_meshes":
        urdf = _copy_visual_urdf(tmp_path / "empty")
        assert not (urdf.parent.parent / "meshes").exists()
    else:
        urdf = AgilexPiper.URDF

    scene = _scene_of(urdf)

    assert scene.arm_names == ["left_arm", "right_arm"]
    assert scene.static_meshes() == []
    empty = {"left_arm": {}, "right_arm": {}}
    assert scene.transforms(np.linspace(-0.2, 0.2, 14)) == empty
    assert scene.transforms(None) == empty
    assert scene.mesh_bytes("agilex_piper/link1.STL") is None
    n_frames, keys, floats = _decode_transform_blob(scene.all_transforms_blob(np.zeros((3, 14))))
    assert (n_frames, keys, floats.size) == (3, [], 0)


def test_scene_draws_the_meshes_placed_next_to_the_visual_urdf(tmp_path, piper_models):
    """`piper_description/meshes/` is where the station setup puts the STL files."""
    import trimesh

    urdf = _copy_visual_urdf(tmp_path / "with-meshes")
    named = re.findall(r"package://piper_description/meshes/(\w+\.STL)", urdf.read_text())
    names = sorted(set(named))
    assert len(names) == 10
    meshes = urdf.parent.parent / "meshes"
    meshes.mkdir()
    for name in names:
        trimesh.creation.box(extents=(0.02, 0.02, 0.02)).export(meshes / name)

    scene = _scene_of(urdf)

    drawn = scene.static_meshes()
    assert sorted(mesh["name"] for mesh in drawn) == names
    transforms = scene.transforms(np.zeros(14))
    assert {arm: sorted(geoms) for arm, geoms in transforms.items()} == {
        "left_arm": names,
        "right_arm": names,
    }
    assert scene.mesh_bytes(drawn[0]["file"])[:8] == b"INSPMSH1"


def test_console_transform_worker_handles_the_piper_scene(monkeypatch, piper_models):
    """Each model gets an independent worker scene, even when the robot type is the same."""
    monkeypatch.setattr(transform_worker, "_SCENES", {})
    blob = transform_worker.build_transform_blob(
        "agilex_piper", 0.1, 0.0, np.zeros((2, 14), dtype=np.float32)
    )

    n_frames, keys, _ = _decode_transform_blob(blob)

    assert n_frames == 2
    assert all(key.split("/", 1)[0] in {"left_arm", "right_arm"} for key in keys)
