"""Complete dual-arm Piper robot: two arms (each with a gripper and a wrist camera) plus the head
camera and its mast, all in robot.usdc.

This is the robot's own definition and stays the same across scenes and tasks:
- names of joints, grippers, and fingers;
- the camera table: which cameras exist, whether each is a head or wrist camera, and which prims
  move together under extrinsic perturbation;
- entities placed in the simulation scene: the two arms, finger force sensors, and cameras;
- default ranges for camera and imaging randomization, CameraRandomizationCfg.
Actions, observations, state readout, and the two randomization events are implemented in mdp/ in
this directory. Which scene the robot is mounted in, and where, is not defined here; see
assets/mounting.py.

The two arms are not spawned separately: the combined file already places the whole robot in the
scene, and here its prims are declared as articulations (spawn=None). Drive stiffness, damping, and
force limits keep the USD values; gripper_joint2 has no drive and follows gripper_joint1 via mimic.
"""

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass

from r2s2r.simulators.isaac.assets.mounting import WORKCELL_PRIM
from r2s2r.simulators.isaac.assets.registry import ROBOT_PRIM, get_robot
from r2s2r.simulators.isaac.common.randomization_cfg import DomainRandomizationCfg

NAME = "piper_dual"
ROBOT = get_robot(NAME)
INFO = ROBOT.description()  # kinematics/robot.json
ROBOT_ROOT = f"{WORKCELL_PRIM}/{ROBOT_PRIM}"  # per-env robot root; prim paths below are relative

ARMS = ("left", "right")
ARM_ENTITIES = ("left_arm", "right_arm")  # scene entity names; order = 14-D order
ARM_JOINTS = tuple(INFO["arm_joints"])  # joint1..joint6
GRIPPER_JOINTS = tuple(INFO["gripper_joints"])  # gripper_joint1 (driven), gripper_joint2 (mimic)
GRIPPER_MAX_OPENING_M = float(INFO["gripper_max_opening_m"])
FINGER_BODIES = ("gripper_link1", "gripper_link2")

# Camera table: one entry per camera; names must match `cameras` in calibration/camera_rig.json.
#   role : head (fixed on the mast, sees the whole table) or wrist (at the arm's end, moves with
#          the arm). The extrinsic perturbation range is chosen by role.
#   frame: the 640x480 VGA capture camera prim; its intrinsics are aligned with the real camera.
#   move : prims moved together as one rigid body under extrinsic perturbation, i.e. the camera
#          mount and its housing model. All prims in one entry must share the same parent.
# The lens sits inside the housing model and only sees out because the near clip plane cuts the
# housing away. If the camera moves without its housing, the housing's front glass can cross the
# near clip plane and block the view. So a new camera must register its housing in `move`; a missing
# entry raises an error in the occlusion check at the first reset.
# The head mount (top_Mount) and housing (GlobalD435) are sibling prims in the upstream model,
# hence two items here.
CAMERA_RIGS = {
    "top": {
        "role": "head",
        "frame": "top_Mount/OpticalFrame/Camera_640x480",
        "move": ("top_Mount", "GlobalD435"),
    },
    "left_wrist": {
        "role": "wrist",
        "frame": "LeftRobot/camera_link/SensorRig/OpticalFrame/Camera_640x480",
        "move": ("LeftRobot/camera_link/SensorRig", "LeftRobot/camera_link/Housing"),
    },
    "right_wrist": {
        "role": "wrist",
        "frame": "RightRobot/camera_link/SensorRig/OpticalFrame/Camera_640x480",
        "move": ("RightRobot/camera_link/SensorRig", "RightRobot/camera_link/Housing"),
    },
}
CAMERAS = tuple(CAMERA_RIGS)  # the three image streams in the dataset use this same order
HEAD_CAMERA = next(name for name, rig in CAMERA_RIGS.items() if rig["role"] == "head")
CAMERA_PRIMS = {name: rig["frame"] for name, rig in CAMERA_RIGS.items()}
CAMERA_NEAR_CLIP_M = 0.02  # near-clip floor for all 3 cameras; head was 0.01 in the model
CAMERA_RESOLUTION = (640, 480)
# Per-finger joint velocity limit (asset default 3 m/s). 0.17 m/s is calibrated against the real
# Piper gripper closing curve: for a single 100 mm -> 0 command at effort 500 / speed 10%, the sim
# closes to within 1 mm in 0.32 s vs. 0.35 s on the real robot. Value carried over from the
# RP planning + InSpatio scene version.
GRIPPER_FINGER_MAX_VELOCITY_M_S = 0.17


def arm_cfg(side: str, mount) -> ArticulationCfg:
    """One arm. mount is the assets.registry mount record: init_state must be the base pose in the
    scene, otherwise reset moves the base away."""
    arm = INFO["arms"][side]
    pose = mount.pose7_to_scene(arm["root_pose"])  # quaternion XYZW
    half = GRIPPER_MAX_OPENING_M / 2
    return ArticulationCfg(
        prim_path=f"{ROBOT_ROOT}/{arm['prim']}",
        spawn=None,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=pose[:3],
            rot=pose[3:],
            joint_pos={
                "joint[1-6]": 0.0,
                "gripper_joint1": half,
                "gripper_joint2": -half,
            },  # gripper starts fully open, 100 mm
        ),
        actuators={
            "usd_drives": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-6]"], stiffness=None, damping=None
            ),
            # fingers only add a velocity limit; stiffness, damping, force limits keep USD values
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=["gripper_joint[12]"],
                stiffness=None,
                damping=None,
                joint_velocity_limit=GRIPPER_FINGER_MAX_VELOCITY_M_S,
            ),
        },
    )


def finger_contact_cfg(side: str) -> ContactSensorCfg:
    """Net contact force on each of the arm's two fingers."""
    return ContactSensorCfg(
        prim_path=f"{ROBOT_ROOT}/{INFO['arms'][side]['prim']}/gripper_link.*", update_period=0.0
    )


def camera_cfg(name: str) -> CameraCfg:
    width, height = CAMERA_RESOLUTION
    return CameraCfg(
        prim_path=f"{ROBOT_ROOT}/{CAMERA_PRIMS[name]}",
        spawn=None,
        width=width,
        height=height,
        data_types=["rgb"],
        update_period=0.0,
    )


def scene_entities(mount) -> dict:
    """Entity name -> config: the two arms and their finger force sensors. assets.mounting adds them
    to the scene config."""
    entities = {f"{side}_arm": arm_cfg(side, mount) for side in ARMS}
    entities.update({f"{side}_fingers": finger_contact_cfg(side) for side in ARMS})
    return entities


def camera_entities() -> dict:
    """Entity name -> config: the three VGA cameras. Added to the scene only in the render phase, so
    the physics phase does not render."""
    return {f"camera_{name}": camera_cfg(name) for name in CAMERAS}


@configclass
class CameraRandomizationCfg(DomainRandomizationCfg):
    """Ranges for the camera intrinsics/extrinsics and imaging events (mdp/camera.py,
    mdp/sensor.py). A task's dr inherits this; override in the task to change it.

    Ranges were visually reviewed on 2026-11-30.
    """

    # -- camera intrinsics/extrinsics --
    # Keep cameras at their calibrated poses by default. Set ("extrinsics",) to perturb poses.
    # Intrinsic perturbation has no effect in the current Isaac version (see mdp/camera.py).
    camera_components: tuple = ()
    head_translation_m: float = 0.005  # head camera
    wrist_translation_m: float = 0.003  # wrist camera
    rotation_deg: float = 1.0
    focal_scale: tuple = (0.98, 1.02)
    principal_point_px: float = 2.0

    # -- imaging --
    sensor_ev: float = 0.30
    sensor_gain: float = 0.035
    sensor_noise_dn: float = 1.25
    sensor_additional: bool = False  # additionally apply blur and JPEG compression
    blur_sigma_px: tuple = (0.2, 0.7)
    jpeg_quality: tuple = (85, 98)
