"""The arms of a calibration as a collection checkout's robot files: layout, kinematics, frame."""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from r2s2r.contracts.collect_assets import RobotKinematicsFile
from r2s2r.real2sim.assembly import collect_robot as cr
from r2s2r.real2sim.importers.robot_description import Description
from r2s2r.real2sim.importers.station_rig import CALIBRATION_SPEC

pytestmark = pytest.mark.fast

FIXTURE = Path(__file__).resolve().parents[3] / "fixtures" / "piper_like_d435.urdf"
VENDOR_GRIPPER = """  <joint name="gripper_base_joint" type="fixed">
    <parent link="link6"/><child link="gripper_base"/><origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>"""
FINGERS = """  <link name="gripper_link1"/>
  <link name="gripper_link2"/>
  <joint name="gripper_joint1" type="prismatic">
    <parent link="gripper_base"/><child link="gripper_link1"/>
    <origin xyz="0 0 0.138" rpy="1.5707963 0 0"/><axis xyz="0 0 1"/>
    <limit lower="0" upper="0.05" effort="10" velocity="1"/>
  </joint>
  <joint name="gripper_joint2" type="prismatic">
    <parent link="gripper_base"/><child link="gripper_link2"/>
    <origin xyz="0 0 0.138" rpy="1.5707963 0 -3.1415926"/><axis xyz="0 0 -1"/>
    <limit lower="-0.05" upper="0" effort="10" velocity="1"/>
  </joint>"""
FLANGE = """  <link name="flange_link"/>
  <joint name="flange_joint" type="fixed">
    <parent link="link6"/><child link="flange_link"/><origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>
  <joint name="gripper_base_joint" type="fixed">
    <parent link="flange_link"/><child link="gripper_base"/><origin xyz="0 0 0.0045" rpy="0 0 0"/>
  </joint>"""
# The checkout's arm, as its kinematics files list it: the links, then the joints in order.
LINKS = (
    "base_link",
    *(f"link{i}" for i in range(1, 7)),
    "flange_link",
    "gripper_base",
    "camera_stand_link",
    "camera_link",
    "gripper_link1",
    "gripper_link2",
)
JOINTS = (
    *((f"joint{i}", "revolute", LINKS[i - 1], LINKS[i]) for i in range(1, 7)),
    ("flange_joint", "fixed", "link6", "flange_link"),
    ("gripper_base_joint", "fixed", "flange_link", "gripper_base"),
    ("camera_stand_joint", "fixed", "gripper_base", "camera_stand_link"),
    ("camera_link_joint", "fixed", "camera_stand_link", "camera_link"),
    ("gripper_joint1", "prismatic", "gripper_base", "gripper_link1"),
    ("gripper_joint2", "prismatic", "gripper_base", "gripper_link2"),
)
TABLE_TOP_Z = -0.00015
BOARD_THICKNESS = 0.002


def rz(deg: float, xyz=(0.0, 0.0, 0.0)) -> np.ndarray:
    a = math.radians(deg)
    out = np.eye(4)
    out[:3, :3] = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    out[:3, 3] = xyz
    return out


def rx(deg: float) -> np.ndarray:
    a = math.radians(deg)
    out = np.eye(4)
    out[:3, :3] = [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    return out


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def description(tmp_path: Path, flange: bool = True) -> Path:
    text = FIXTURE.read_text()
    assert VENDOR_GRIPPER in text
    replacement = (FLANGE if flange else VENDOR_GRIPPER) + "\n" + FINGERS
    path = tmp_path / ("station.urdf" if flange else "vendor.urdf")
    path.write_text(text.replace(VENDOR_GRIPPER, replacement))
    return path


def intrinsics() -> dict:
    return {
        "width": 640,
        "height": 480,
        "K": [[600.0, 0.0, 320.0], [0.0, 601.0, 241.0], [0.0, 0.0, 1.0]],
        "D": [0.0] * 5,
        "source": "device factory calibration",
    }


BASES = {
    "left": rz(91.0, (-0.30, 0.0, 0.007)) @ rx(0.5),
    "right": rz(92.5, (0.302, 0.01, 0.002)),
}
FRONT = rz(0.0, (0.0, 0.30, 0.72)) @ rx(180.0)  # looking down at the table
HAND_EYE = rz(90.0, (-0.073, 0.004, 0.043)) @ rx(-110.0)


def calibration(tmp_path: Path, urdf: Path, offsets=None) -> Path:
    def rec(t):
        return {"matrix": np.asarray(t).tolist()}

    data = {
        "spec": CALIBRATION_SPEC,
        "created_utc": "2026-12-05T10:00:00+00:00",
        "arms": {
            arm: {"T_world_base": rec(BASES[arm]), "joint_offsets_rad": offsets or [0.0] * 6}
            for arm in ("left", "right")
        },
        "cameras": {
            "front": {"intrinsics": intrinsics(), "parent": "world", "T_world_camera": rec(FRONT)},
            **{
                arm: {
                    "intrinsics": intrinsics(),
                    "parent": f"{arm} arm link6",
                    "T_link6_camera": rec(HAND_EYE),
                }
                for arm in ("left", "right")
            },
        },
        "boards": {
            "A": {
                "type": "charuco",
                "squares_x": 7,
                "squares_y": 5,
                "square_length_m": 0.036,
                "thickness_m": BOARD_THICKNESS,
                "T_world_board": rec(np.diag([1.0, -1.0, -1.0, 1.0])),
            }
        },
        "inputs": {"urdf": {"sha256": sha(urdf)}},
        "metrics": {
            "reprojection_rms_px": {
                "front": {"fit": 0.3, "holdout": 0.31},
                "left": {"fit": 5.0, "holdout": 6.0},
                "right": {"fit": 4.0, "holdout": 4.5},
            }
        },
    }
    path = tmp_path / "solved" / "calibration.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data))
    return path


CHECKOUT_RIGHT_BASE = rz(95.0, (0.322, -0.497, -0.004))


def kinematics_file(name: str) -> str:
    """A checkout's kinematics URDF: only its names, types and order matter to the export."""
    lines = [f'<robot name="{name}">', *(f'  <link name="{link}" />' for link in LINKS)]
    for joint, kind, parent, child in JOINTS:
        lines += [
            f'  <joint name="{joint}" type="{kind}">',
            f'    <parent link="{parent}" />',
            f'    <child link="{child}" />',
            '    <origin xyz="0 0 0.1" rpy="0 0 0" />',
            "  </joint>",
        ]
    return "\n".join([*lines, "</robot>"])


def checkout(tmp_path: Path, jaw_in_link6=0.1425) -> Path:
    root = tmp_path / "collect"
    robot = root / "assets" / "robots" / "piper_dual"
    eye = np.eye(4).tolist()

    def camera(prim: str, **extra) -> dict:
        profile = {"D": [0] * 5, "source": "device-reported", "focal_length_mm": 18.0}
        return {
            "serial": "000",
            "T_world_optical": eye,
            "T_optical_world": eye,
            "profiles": {
                "hd": {
                    **profile,
                    "prim_path": f"/World/{prim}/Camera",
                    "resolution_wh": [1920, 1080],
                    "K": [[1360, 0, 960], [0, 1360, 540], [0, 0, 1]],
                },
                "vga": {
                    **profile,
                    "prim_path": f"/World/{prim}/Camera_640x480",
                    "resolution_wh": [640, 480],
                    "K": [[604, 0, 316], [0, 604, 254], [0, 0, 1]],
                },
            },
            **extra,
            "extrinsic_status": "OLD",
            "calibration_20261118_rigid": {"status": "old", "result": "old.json"},
        }

    rig = {
        "default_profile": "hd",
        "cameras": {
            "top": camera(
                "top_Mount/OpticalFrame",
                T_rightbase_optical=eye,
                T_leftbase_optical=eye,
                T_board_optical=eye,
                calibration={"date": "2026-11-18"},
            ),
            "right_wrist": camera(
                "RightRobot/camera_link/SensorRig/OpticalFrame",
                T_link6_optical=eye,
                translation_prior="R5 prior",
            ),
            "left_wrist": camera(
                "LeftRobot/camera_link/SensorRig/OpticalFrame", T_link6_optical=eye
            ),
        },
        "conventions": "column vectors",
        "robot_bases": {"right": eye, "left": eye},
        "T_model_board": eye,
        "T_board_model": eye,
        "selected_for_current_workspace": True,
        "status": "OLD",
        "source": "old",
        "translation_priors_independently_measured": False,
        "joint_bias_applied": False,
        "calibration_limits": {"world_anchor": "old"},
    }
    tools = {
        "schema_version": 2,
        "Flange": {
            "parent": "link6",
            "translation_m": [0, 0, 0],
            "translation_in_link6_m": [0, 0, 0],
        },
        "JawTipMidpoint": {
            "parent": "gripper_base",
            "translation_m": [0, 0, 0.138],
            "translation_in_link6_m": [0, 0, jaw_in_link6],
        },
    }
    robot_json = {
        "arm_joints": [f"joint{i}" for i in range(1, 7)],
        "gripper_joints": ["gripper_joint1", "gripper_joint2"],
        "gripper_max_opening_m": 0.1,
        "tcp": {
            "name": "JawTipMidpoint",
            "link": "gripper_base",
            "offset_m": [0, 0, 0.138],
            "axes": "z approach",
        },
        "arms": {
            "left": {"urdf": "left.urdf", "prim": "LeftRobot", "base_pose": eye},
            "right": {
                "urdf": "right.urdf",
                "prim": "RightRobot",
                "base_pose": CHECKOUT_RIGHT_BASE.tolist(),
            },
        },
    }
    rel = "assets/robots/piper_dual"
    manifest = {
        "schema": "inspatio.assets/v2",
        "robots": {
            "piper_dual": {
                "usd": f"{rel}/robot.usdc",
                "kinematics": f"{rel}/kinematics",
                "calibration": f"{rel}/calibration",
            }
        },
        "scenes": {"workcell_sh": {"table_top_z_m": TABLE_TOP_Z}},
        "files": [
            {"path": f"{rel}/calibration/camera_rig.json", "sha256": "0" * 64},
            {"path": f"{rel}/robot.usdc", "sha256": "1" * 64},
        ],
    }
    (robot / "kinematics").mkdir(parents=True)
    (robot / "calibration").mkdir()
    (robot / "kinematics" / "robot.json").write_text(json.dumps(robot_json, indent=1) + "\n")
    for side in ("left", "right"):
        (robot / "kinematics" / f"{side}.urdf").write_text(kinematics_file(f"piper_{side}"))
    for name, data in (("camera_rig.json", rig), ("tool_frames.json", tools)):
        text = json.dumps(data, indent=2) + "\n"
        (robot / "calibration" / name).write_bytes(text.replace("\n", "\r\n").encode())
    (root / "assets" / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return root


@pytest.fixture
def exported(tmp_path):
    urdf = description(tmp_path)
    cal = calibration(tmp_path, urdf)
    root = checkout(tmp_path)
    out = tmp_path / "out"
    report = cr.export_robot(cal, urdf, root, out)
    return urdf, root, out / "assets" / "robots" / "piper_dual", report


def test_mixed_axis_half_turn_preserves_relative_signs():
    # R is exactly symmetric at 180 degrees. Antisymmetric differences cannot select the signs.
    axis = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    rotation = 2.0 * np.outer(axis, axis) - np.eye(3)
    x, y, z, w = cr._quat_xyzw(rotation)
    assert abs(w) < 1e-14
    assert abs(np.dot(axis, [x, y, z])) == pytest.approx(1.0)


def test_camera_roles_use_links_from_both_exported_arms(tmp_path):
    urdf = description(tmp_path)
    root = checkout(tmp_path)
    robot = root / "assets/robots/piper_dual"
    left_file = robot / "kinematics/left.urdf"
    left = ET.parse(left_file)
    for node in list(left.getroot()):
        if node.get("name") in {"camera_link", "camera_link_joint"}:
            left.getroot().remove(node)
    left.write(left_file)
    rig_file = robot / "calibration/camera_rig.json"
    rig = json.loads(rig_file.read_bytes())
    right = rig["cameras"]["right_wrist"]
    right["T_camera_link_optical"] = right.pop("T_link6_optical")
    rig_file.write_text(json.dumps(rig))
    report = cr.export_robot(calibration(tmp_path, urdf), urdf, root, tmp_path / "out")
    assert report["cameras"]["right"] == "right_wrist"


def test_the_urdfs_have_the_checkouts_names_and_the_descriptions_kinematics(exported):
    urdf, _, robot, report = exported
    given = Description(urdf)
    rng = np.random.default_rng(0)
    for side in ("left", "right"):
        path = robot / "kinematics" / f"{side}.urdf"
        assert path.read_bytes().startswith(b"<?xml version='1.0' encoding='utf-8'?>")
        written = Description(path)
        assert written.path.name == f"{side}.urdf"
        assert list(written.links) == list(LINKS)
        assert [(j.name, j.kind, j.parent, j.child) for j in written.joints.values()] == list(
            JOINTS
        )
        values = {f"joint{i}": rng.uniform(-1.5, 1.5, 20) for i in range(1, 7)}
        values["gripper_joint1"] = rng.uniform(0, 0.05, 20)
        values["gripper_joint2"] = -values["gripper_joint1"]
        base = np.linalg.inv(given.pose("base_link", values, 20))
        for link in LINKS:
            expected = base @ given.pose(link, values, 20)
            assert np.allclose(written.pose(link, values, 20), expected, atol=1e-9), link
    assert report["cameras"] == {"front": "top", "right": "right_wrist", "left": "left_wrist"}


def test_robot_json_follows_the_contract_and_the_checkouts_lists(exported):
    _, _, robot, _ = exported
    data = json.loads((robot / "kinematics" / "robot.json").read_text())
    RobotKinematicsFile.model_validate(data)
    assert data["tcp"]["link"] == "gripper_base" and data["gripper_max_opening_m"] == 0.1
    for side, prim in (("left", "LeftRobot"), ("right", "RightRobot")):
        arm = data["arms"][side]
        base = np.array(arm["base_pose"])
        assert arm["prim"] == prim and arm["urdf"] == f"{side}.urdf"
        assert np.allclose(arm["root_pose"][:3], base[:3, 3])
        x, y, z, w = arm["root_pose"][3:]
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        assert np.allclose(rot, base[:3, :3], atol=1e-12)
        rest = {k: np.array(v) for k, v in arm["usd_link_poses_in_base"].items()}
        assert list(rest) == list(LINKS)
        flange = np.linalg.inv(rest["link6"]) @ rest["gripper_base"]
        assert np.allclose(flange[:3, 3], [0, 0, 0.0045])
        assert list(arm["joint_limits"]) == [*data["arm_joints"], *data["gripper_joints"]]


def test_the_robot_frame_is_the_checkouts_right_base_and_table_top(exported):
    _, _, robot, report = exported
    data = json.loads((robot / "kinematics" / "robot.json").read_text())
    right = np.array(data["arms"]["right"]["base_pose"])
    left = np.array(data["arms"]["left"]["base_pose"])
    assert np.allclose(right[:2, 3], CHECKOUT_RIGHT_BASE[:2, 3], atol=1e-12)
    assert math.degrees(math.atan2(right[1, 0], right[0, 0])) == pytest.approx(95.0)
    assert right[2, 3] == pytest.approx(BASES["right"][2, 3] + TABLE_TOP_Z + BOARD_THICKNESS)
    relative = np.linalg.inv(left) @ right
    assert np.allclose(relative, np.linalg.inv(BASES["left"]) @ BASES["right"], atol=1e-12)
    rig = json.loads((robot / "calibration" / "camera_rig.json").read_bytes())
    assert np.array(rig["T_model_board"])[2, 3] == pytest.approx(TABLE_TOP_Z + BOARD_THICKNESS)
    assert report["anchor"]["yaw_deg"] == pytest.approx(95.0 - 92.5)


def test_camera_rig_keeps_the_checkouts_schema_with_consistent_poses(exported):
    urdf, root, robot, _ = exported
    raw = (robot / "calibration" / "camera_rig.json").read_bytes()
    assert b"\r\n" in raw  # the checkout's line endings
    rig = json.loads(raw)
    template_path = root / "assets/robots/piper_dual/calibration/camera_rig.json"
    template = json.loads(template_path.read_bytes())
    assert list(rig["cameras"]) == list(template["cameras"])
    assert set(template) <= set(rig)
    bases = {k: np.array(v) for k, v in rig["robot_bases"].items()}
    link6 = cr.ArmDescription(
        urdf, cr.Layout.load(root / "assets/robots/piper_dual/kinematics/left.urdf")
    ).rest["link6"]
    for name, camera in rig["cameras"].items():
        pose = np.array(camera["T_world_optical"])
        assert np.allclose(pose @ np.array(camera["T_optical_world"]), np.eye(4), atol=1e-12)
        assert camera["profiles"]["vga"]["K"] == intrinsics()["K"]
        assert camera["profiles"]["hd"] == template["cameras"][name]["profiles"]["hd"]
        assert "calibration_20261118_rigid" not in camera
        assert "calibration_20261205_rigid" in camera
        if name == "top":
            for side in ("left", "right"):
                expected = np.linalg.inv(bases[side]) @ pose
                assert np.allclose(np.array(camera[f"T_{side}base_optical"]), expected)
        else:
            side = name.split("_")[0]
            hand = np.array(camera["T_link6_optical"])
            assert np.allclose(hand, HAND_EYE)
            assert np.allclose(pose, bases[side] @ link6 @ hand)
    assert rig["cameras"]["right_wrist"]["translation_prior"].startswith("none")
    assert rig["selected_for_current_workspace"] is False and rig["joint_bias_applied"] is False


def test_tool_frames_and_manifest(exported):
    _, root, robot, report = exported
    template = root / "assets/robots/piper_dual/calibration/tool_frames.json"
    assert (robot / "calibration" / "tool_frames.json").read_bytes() == template.read_bytes()
    manifest = json.loads((robot.parents[2] / "assets" / "asset_manifest.json").read_text())
    entries = {e["path"]: e["sha256"] for e in manifest["files"]}
    rig_rel = "assets/robots/piper_dual/calibration/camera_rig.json"
    assert entries[rig_rel] == sha(robot / "calibration" / "camera_rig.json")
    assert entries["assets/robots/piper_dual/robot.usdc"] == "1" * 64
    assert rig_rel in report["manifest_entries_updated"]


def test_a_tool_frame_the_description_disagrees_with_is_refused(tmp_path):
    urdf = description(tmp_path)
    cal = calibration(tmp_path, urdf)
    root = checkout(tmp_path, jaw_in_link6=0.138)
    with pytest.raises(ValueError, match="JawTipMidpoint"):
        cr.export_robot(cal, urdf, root, tmp_path / "out")


def test_refusals(tmp_path):
    urdf = description(tmp_path)
    root = checkout(tmp_path)
    offsets = calibration(tmp_path, urdf, [0.0, 0.01, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="joint offsets"):
        cr.export_robot(offsets, urdf, root, tmp_path / "a")
    vendor = description(tmp_path, flange=False)
    with pytest.raises(ValueError, match="not the robot description"):
        cr.export_robot(calibration(tmp_path, urdf), vendor, root, tmp_path / "b")
    with pytest.raises(ValueError, match="flange_link"):
        cr.export_robot(calibration(tmp_path, vendor), vendor, root, tmp_path / "c")
    busy = tmp_path / "d"
    busy.mkdir()
    (busy / "x").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        cr.export_robot(calibration(tmp_path, urdf), urdf, root, busy)
