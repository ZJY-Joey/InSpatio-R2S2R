# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Agilex Piper dual-arm robot package.

Two identical 6-DoF Piper arms, each with a single-scalar gripper. Both arms share one
kinematic URDF (the shared PyRoki backend solves the same chain for each) and one visual URDF
(the console's 3D view); see README.md for which file does what.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from r2s2r.deploy.robots.models.base import (
    ActuatorGroup,
    CameraSpec,
    ObservationSchema,
    Robot,
    RobotVisConfig,
    VisPart,
)
from r2s2r.deploy.robots.registry import ROBOT_REGISTRY

try:
    from r2s2r.deploy.robots.models.kinematics.pyroki import pyroki_arms
except ImportError as exc:
    _PYROKI_IMPORT_ERROR: ImportError | None = exc
    pyroki_arms = None
else:
    _PYROKI_IMPORT_ERROR = None


@ROBOT_REGISTRY.register("agilex_piper")
class AgilexPiper(Robot):
    """Agilex Piper: dual 6-DoF arm + gripper, 14-D action."""

    # Kinematics (FK and IK): InSpatio's kinematic URDF of the reference station's arm. Links,
    # joints and limits only; gripper_base sits 4.5 mm beyond link6, through flange_link.
    URDF = (
        Path(__file__).resolve().parent
        / "assets"
        / "piper_description"
        / "urdf"
        / "piper_description.urdf"
    )
    # The console's 3D view only: AgileX's piper_ros URDF, which names the visual meshes (they
    # are not in git). Its gripper_base is 4.5 mm closer to link6; never solve kinematics with it.
    VISUAL_URDF = URDF.with_name("piper_visual.urdf")
    ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
    JOINT_NAMES = ("joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
    # One arm's qpos -> the actuated joints of VISUAL_URDF: joint1..joint6, then its two finger
    # joints (joint7 in 0..0.035 m, joint8 in -0.035..0 m).
    GRIPPER_SEGMENTS = [
        {"copy": [0, 6]},
        {"gripper": 6, "range": [0.0, 0.035], "stroke": 0.035, "fingers": [1, -1]},
    ]

    def __init__(self) -> None:
        super().__init__(
            name="agilex_piper",
            actuator_groups=(
                ActuatorGroup("left_arm", 7, self.JOINT_NAMES, gripper_index=6),
                ActuatorGroup("right_arm", 7, self.JOINT_NAMES, gripper_index=6),
            ),
            initial_qpos=np.zeros(14, dtype=np.float32),
            observation_schema=ObservationSchema(
                cameras=(
                    CameraSpec("front", "cam_high"),
                    CameraSpec("left_wrist", "cam_left_wrist"),
                    CameraSpec("right_wrist", "cam_right_wrist"),
                ),
                state_composition=("left_arm", "right_arm"),
            ),
            vis_config=RobotVisConfig(
                parts=(
                    VisPart.from_segments(
                        "left_arm",
                        self.VISUAL_URDF,
                        (-0.25, 0.0, 0.0),
                        (0.7071068, 0.0, 0.0, 0.7071068),
                        0,
                        7,
                        self.GRIPPER_SEGMENTS,
                    ),
                    VisPart.from_segments(
                        "right_arm",
                        self.VISUAL_URDF,
                        (0.25, 0.0, 0.0),
                        (0.7071068, 0.0, 0.0, 0.7071068),
                        7,
                        7,
                        self.GRIPPER_SEGMENTS,
                    ),
                )
            ),
        )

    def build_kinematics(self, **kwargs: Any) -> Any:
        if _PYROKI_IMPORT_ERROR is not None:
            raise ImportError(
                "Agilex Piper kinematics requires the PyRoki/JAX dependencies"
            ) from _PYROKI_IMPORT_ERROR
        return pyroki_arms(
            self.URDF, [{"joints": self.ARM_JOINTS, "eef_link": "gripper_base"}] * 2, **kwargs
        )
