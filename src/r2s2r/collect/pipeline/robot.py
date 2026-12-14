"""Build RobotInfo from the kinematics files in the assets. No simulator; offline expert tests use it
too."""

import numpy as np

from r2s2r.collect.experts.context import ARMS, ArmInfo, RobotInfo
from r2s2r.collect.experts.planning.gripper import GripperGeometry
from r2s2r.simulators.isaac.assets.registry import get_robot, get_scene


def load_robot_info(robot: str = "piper_dual", scene: str = "workcell_sh") -> RobotInfo:
    """The robot as experts see it when `robot` is mounted in `scene`: base poses are in the scene frame."""
    asset, mount = get_robot(robot), get_scene(scene).mount(robot)
    folder, data = asset.kinematics, asset.description()
    arms = {}
    for side in ARMS:
        arm = data["arms"][side]
        arms[side] = ArmInfo(
            side=side,
            urdf=folder / arm["urdf"],
            base_pose=mount.to_scene(arm["base_pose"]),
            joint_limits=np.asarray(
                [arm["joint_limits"][name] for name in data["arm_joints"]], float
            ),
            tcp_link=data["tcp"]["link"],
            tcp_offset=np.asarray(data["tcp"]["offset_m"], float),
        )
    names = tuple(f"{side}_{name}" for side in ARMS for name in (*data["arm_joints"], "gripper"))
    opening = float(data["gripper_max_opening_m"])
    home = np.zeros(14)
    home[[6, 13]] = opening
    collision = folder / "gripper_collision.json"
    gripper = GripperGeometry.load(collision) if collision.exists() else None
    return RobotInfo(
        arms=arms,
        action_names=names,
        gripper_max_opening_m=opening,
        home_qpos=home,
        gripper=gripper,
    )
