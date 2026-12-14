"""Export, from the joint frames of the robot USD, a kinematic URDF per arm and its pose in the
robot frame.

Experts must not import the simulator, so the kinematics are static files in the assets:
    assets/robots/piper_dual/kinematics/{left,right}.urdf   kinematics only (links, joints, limits)
    assets/robots/piper_dual/kinematics/robot.json           root poses, base poses, TCP, home joints
Poses are in the robot frame (the root of robot.usdc); once mounted in a scene they are multiplied by
the mounting pose (Mount in r2s2r.simulators.isaac.assets.registry).
FK matches the USD by construction: every joint origin comes from the USD joint's localPos/localRot.
Rerun after changing the robot USD: tools/collect/isaac.sh tools/collect/export_kinematics.py
"""

import json
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from r2s2r.simulators.isaac.assets.registry import ROBOT_PRIM, get_robot

ROOTS = {"left": f"/{ROBOT_PRIM}/LeftRobot", "right": f"/{ROBOT_PRIM}/RightRobot"}
CHAIN = [f"joint{i}" for i in range(1, 7)] + [
    "flange_joint",
    "gripper_base_joint",
    "camera_stand_joint",
    "camera_link_joint",
    "gripper_joint1",
    "gripper_joint2",
]
LINKS = [
    "base_link",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "flange_link",
    "gripper_base",
    "camera_stand_link",
    "camera_link",
    "gripper_link1",
    "gripper_link2",
]


def joint_frame(joint, index):
    frame = np.eye(4)
    position = getattr(joint, f"GetLocalPos{index}Attr")().Get()
    rotation = getattr(joint, f"GetLocalRot{index}Attr")().Get()
    if position is not None:
        frame[:3, 3] = position
    if rotation is not None:
        frame[:3, :3] = Rotation.from_quat(
            [*rotation.GetImaginary(), rotation.GetReal()]
        ).as_matrix()
    return frame


def world(stage, path):
    return np.array(
        UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
    ).T


def pose7(matrix):
    return [
        *matrix[:3, 3].tolist(),
        *Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
    ]  # xyz + quaternion XYZW


def export_arm(stage, side, folder):
    root = ROOTS[side]
    robot = ET.Element("robot", name=f"piper_{side}")
    for link in LINKS:
        ET.SubElement(robot, "link", name=link)
    limits, _initial = {}, {}
    for name in CHAIN:
        prim = stage.GetPrimAtPath(f"{root}/joints/{name}")
        joint = UsdPhysics.Joint(prim)
        frame0, frame1 = joint_frame(joint, 0), joint_frame(joint, 1)
        origin = frame0 @ np.linalg.inv(frame1)
        parent = str(joint.GetBody0Rel().GetTargets()[0]).rsplit("/", 1)[-1]
        child = str(joint.GetBody1Rel().GetTargets()[0]).rsplit("/", 1)[-1]
        kind = (
            "fixed"
            if "Fixed" in prim.GetTypeName()
            else "revolute"
            if "Revolute" in prim.GetTypeName()
            else "prismatic"
        )
        element = ET.SubElement(robot, "joint", name=name, type=kind)
        ET.SubElement(element, "parent", link=parent)
        ET.SubElement(element, "child", link=child)
        ET.SubElement(
            element,
            "origin",
            xyz=" ".join(repr(float(v)) for v in origin[:3, 3]),
            rpy=" ".join(
                repr(float(v)) for v in Rotation.from_matrix(origin[:3, :3]).as_euler("xyz")
            ),
        )
        if kind == "fixed":
            continue
        axis = frame1[:3, :3] @ np.eye(3)["XYZ".index(prim.GetAttribute("physics:axis").Get())]
        axis[np.abs(axis) < 1e-7] = 0.0
        ET.SubElement(element, "axis", xyz=" ".join(repr(float(v)) for v in axis))
        scale = np.pi / 180 if kind == "revolute" else 1.0  # USD revolute limits are in degrees
        lower = float(prim.GetAttribute("physics:lowerLimit").Get() * scale)
        upper = float(prim.GetAttribute("physics:upperLimit").Get() * scale)
        ET.SubElement(
            element, "limit", lower=repr(lower), upper=repr(upper), effort="100", velocity="5"
        )
        limits[name] = [lower, upper]
    ET.indent(robot)
    path = folder / f"{side}.urdf"
    ET.ElementTree(robot).write(path, encoding="utf-8", xml_declaration=True)
    base = world(stage, f"{root}/base_link")
    link_poses = {
        link: (np.linalg.inv(base) @ world(stage, f"{root}/{link}")).tolist() for link in LINKS
    }
    return {
        "urdf": path.name,
        "prim": root.replace(f"/{ROBOT_PRIM}/", ""),
        "root_pose": pose7(world(stage, f"{root}/world")),
        "base_pose": base.tolist(),
        "joint_limits": limits,
        "usd_link_poses_in_base": link_poses,
    }


def main():
    robot = get_robot("piper_dual")
    stage = Usd.Stage.Open(str(robot.usd))
    folder = robot.kinematics
    folder.mkdir(exist_ok=True)
    tool_frames = json.loads((robot.calibration / "tool_frames.json").read_text())
    payload = {
        "arm_joints": CHAIN[:6],
        "gripper_joints": CHAIN[-2:],
        "gripper_max_opening_m": 0.1,
        "tcp": {
            "name": "JawTipMidpoint",
            "link": "gripper_base",
            "offset_m": [0.0, 0.0, 0.138],
            "axes": "z 为接近方向\uff0cy 为夹爪闭合方向",
        },
        "arms": {side: export_arm(stage, side, folder) for side in ROOTS},
    }
    (folder / "robot.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(
        "KINEMATICS_EXPORTED",
        json.dumps({side: arm["root_pose"] for side, arm in payload["arms"].items()}),
    )
    print("TOOL_FRAMES", json.dumps(tool_frames)[:600])


if __name__ == "__main__":
    main()
