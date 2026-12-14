"""Read dual-arm Piper state from the simulation: 14-D proprioception, all joint positions, TCP
pose, finger forces.

The 14-D layout matches the action: [left arm 6 joints, left gripper opening, right arm 6 joints,
right gripper opening]. Observation terms, success checks, expert context, recording, and replay
all read from here. Object and container state lives in tasks/common/mdp/state.py.
"""

import numpy as np
import torch

from r2s2r.simulators.isaac.assets.robots.piper_dual.robot_cfg import (
    ARM_ENTITIES,
    ARM_JOINTS,
    GRIPPER_JOINTS,
    INFO,
)
from r2s2r.simulators.isaac.common.mdp.state import pose_matrix


def qpos14(env) -> torch.Tensor:
    """Per arm: 6 joint angles (rad) + total gripper opening (m). Shape (num_envs, 14)."""
    return _state14(env, "joint_pos")


def qvel14(env) -> torch.Tensor:
    """Per arm: 6 joint velocities (rad/s) + gripper opening rate (m/s)."""
    return _state14(env, "joint_vel")


def _state14(env, field: str) -> torch.Tensor:
    parts = []
    for entity in ARM_ENTITIES:
        arm = env.scene[entity]
        values = getattr(arm.data, field).torch
        arm_ids, _ = arm.find_joints(list(ARM_JOINTS), preserve_order=True)
        grip_ids, _ = arm.find_joints(list(GRIPPER_JOINTS), preserve_order=True)
        parts += [values[:, arm_ids], values[:, grip_ids[0:1]] - values[:, grip_ids[1:2]]]
    return torch.cat(parts, dim=1)


def full_joint_pos(env, env_index: int = 0) -> np.ndarray:
    """All 16 joint positions of both arms (per arm: 6 joints + 2 finger joints), for exact replay
    in the render phase."""
    parts = []
    for entity in ARM_ENTITIES:
        arm = env.scene[entity]
        ids, _ = arm.find_joints([*ARM_JOINTS, *GRIPPER_JOINTS], preserve_order=True)
        parts.append(arm.data.joint_pos.torch[env_index, ids].cpu().numpy().astype(float))
    return np.concatenate(parts)


def tcp_pose(env, side: str, env_index: int = 0) -> np.ndarray:
    """Measured TCP (JawTipMidpoint) pose."""
    arm = env.scene[f"{side}_arm"]
    body = arm.body_names.index(INFO["tcp"]["link"])
    pose = arm.data.body_link_pose_w.torch[env_index, body].cpu().numpy().astype(float)
    pose[:3] -= env.scene.env_origins[env_index].cpu().numpy()
    matrix = pose_matrix(pose)
    matrix[:3, 3] += matrix[:3, :3] @ np.asarray(INFO["tcp"]["offset_m"])
    return matrix


def finger_contact_n(env, side: str, env_index: int = 0) -> np.ndarray:
    """Net contact force magnitude (N) on each of the arm's two fingers."""
    forces = env.scene[f"{side}_fingers"].data.net_forces_w.torch[env_index]
    return forces.norm(dim=-1).cpu().numpy().astype(float)
