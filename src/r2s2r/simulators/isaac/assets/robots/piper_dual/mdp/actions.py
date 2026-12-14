"""14-D dual-arm joint action: [left arm 6 joints, left gripper opening, right arm 6 joints,
right gripper opening]. The dual-arm Piper action.

Joint targets are absolute angles (rad); the gripper is the total two-finger opening (m, 0 to 0.1).
Within one row, the target sent to the drives moves linearly from the previous row's target to this
row's target in steps at interp_hz, matching the real controller's streaming commands.
"""

from __future__ import annotations

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from r2s2r.simulators.isaac.assets.robots.piper_dual.robot_cfg import (
    ARM_ENTITIES,
    ARM_JOINTS,
    GRIPPER_JOINTS,
    GRIPPER_MAX_OPENING_M,
)

from .state import qpos14

ACTION_NAMES = tuple(
    f"{side}_{name}" for side in ("left", "right") for name in (*ARM_JOINTS, "gripper")
)


class DualArmJointAction(ActionTerm):
    cfg: DualArmJointActionCfg

    def __init__(self, cfg: DualArmJointActionCfg, env):
        super().__init__(cfg, env)
        self._timing = env.cfg.timing()
        self._arms = [env.scene[name] for name in ARM_ENTITIES]
        self._joint_ids = []
        for arm in self._arms:
            ids, _ = arm.find_joints([*ARM_JOINTS, *GRIPPER_JOINTS], preserve_order=True)
            self._joint_ids.append(ids)
        self._raw = torch.zeros(self.num_envs, 14, device=self.device)
        self._goal = torch.zeros_like(self._raw)  # target at the end of this row
        self._start = torch.zeros_like(self._raw)  # target at the end of the previous row
        self._command = torch.zeros_like(self._raw)  # target most recently sent to the drives
        self._physics_step = 0
        self._has_goal = False

    @property
    def action_dim(self) -> int:
        return 14

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._goal

    @property
    def command(self) -> torch.Tensor:
        """14-D target sent at the latest physics step, read by recording and tests."""
        return self._command

    def process_actions(self, actions: torch.Tensor):
        if not torch.isfinite(actions).all():
            raise ValueError("action contains NaN or inf")
        self._raw[:] = actions
        # The first row has no "previous target"; start from the measured state.
        self._start[:] = self._goal if self._has_goal else qpos14(self._env)
        self._goal[:] = actions
        self._goal[:, [6, 13]] = self._goal[:, [6, 13]].clamp(0.0, GRIPPER_MAX_OPENING_M)
        self._physics_step = 0
        self._has_goal = True

    def apply_actions(self):
        fraction = self._timing.fraction(self._physics_step)
        self._command[:] = self._start + (self._goal - self._start) * fraction
        for index, (arm, joint_ids) in enumerate(zip(self._arms, self._joint_ids, strict=False)):
            chunk = self._command[:, index * 7 : index * 7 + 7]
            half = chunk[:, 6:7] / 2
            arm.set_joint_position_target_index(
                target=torch.cat([chunk[:, :6], half, -half], dim=1), joint_ids=joint_ids
            )
        self._physics_step += 1

    def reset(self, env_ids=None) -> None:
        self._has_goal = False
        self._physics_step = 0


@configclass
class DualArmJointActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = DualArmJointAction
    asset_name: str = "left_arm"  # ActionTerm base requires one asset; this term drives both arms


@configclass
class ActionsCfg:
    joints = DualArmJointActionCfg()
