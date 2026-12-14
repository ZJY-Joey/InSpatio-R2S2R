"""ExpertContext in simulation: turns the expert's step calls into environment steps and records every
row."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from r2s2r.collect.experts.context import (
    ARMS,
    CamerasUnavailable,
    ContainerState,
    EpisodeSpec,
    EpisodeTimeout,
    ObjectState,
    Obs,
    SuccessReport,
    WorldState,
)
from r2s2r.simulators.isaac.assets.registry import get_container, get_object, get_scene
from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp import state as robot_state
from r2s2r.simulators.isaac.common.mdp import state

from .robot import load_robot_info


class SimContext:
    def __init__(self, env, spec: EpisodeSpec, cameras=None):
        cfg = env.cfg
        self.env = env
        self.spec = spec
        self.instructions = cfg.instruction(spec.variant)
        self.instruction = self.instructions["en"]
        self.control_dt = cfg.timing().control_dt
        self.robot = load_robot_info()
        self.max_steps = round(cfg.max_episode_s * cfg.control_hz)
        self._cameras = (
            cameras  # optional: renders and returns {camera: CameraImage}; None without cameras
        )
        self.image_steps: list[
            int
        ] = []  # rows before which the expert read images; saved for debugging
        self._table_top_z = get_scene().table_top_z_m
        self._step = 0
        self._rows = defaultdict(list)
        self._obs = self._read_obs()

    # —— ExpertContext ——

    def obs(self) -> Obs:
        return self._obs

    def state(self) -> WorldState:
        env, cfg = self.env, self.env.cfg
        objects = {}
        for entity, name in cfg.objects.items():
            asset = get_object(name)
            objects[entity] = ObjectState(
                asset=name,
                label_zh=asset.label_zh,
                label_en=asset.label_en,
                pose=state.object_pose(env, entity),
                bounds_m=asset.bounds_m,
                hull_m=asset.hull_m,
                mass_kg=asset.mass_kg,
            )
        containers = {}
        for entity, name in cfg.containers.items():
            asset = get_container(name)
            containers[entity] = ContainerState(
                asset=name,
                pose=state.object_pose(env, entity),
                inner_half_extent_m=asset.inner_half_extent_m,
                rim_height_m=asset.rim_height_m,
                floor_top_m=asset.floor_top_m,
            )
        return WorldState(
            objects=objects,
            containers=containers,
            table_top_z_m=self._table_top_z,
            tcp_pose={side: robot_state.tcp_pose(env, side) for side in ARMS},
            finger_contact_n={side: robot_state.finger_contact_n(env, side) for side in ARMS},
        )

    def step(self, action14, phase: str = "") -> Obs:
        action = np.asarray(action14, dtype=np.float32)
        if action.shape != (14,):
            raise ValueError(
                f"an action must be 14-dimensional ({self.robot.action_names}), got shape {action.shape}"
            )
        if not np.isfinite(action).all():
            raise ValueError("the action contains NaN or inf")
        if self._step >= self.max_steps:
            raise EpisodeTimeout(
                f"executed {self._step} rows, reaching the limit ({self.env.cfg.max_episode_s} s)"
            )
        self._record(action, phase)
        self.env.step(torch.as_tensor(action, device=self.env.device).unsqueeze(0))
        self._step += 1
        self._obs = self._read_obs()
        return self._obs

    def images(self) -> dict:
        if self._cameras is None:
            raise CamerasUnavailable(
                "the expert called ctx.images(), but this run has no cameras. Declare "
                "run.needs_cameras = True on the expert function (the collector then turns cameras on), or pass --cameras to physics"
            )
        self.image_steps.append(self._step)
        return self._cameras()

    def success(self) -> SuccessReport:
        success = self.env.cfg.success
        checks = dict(success.func(self.env, **success.params))
        return SuccessReport(success=bool(checks.pop("success")), checks=checks)

    # -- recording --

    @property
    def steps(self) -> int:
        return self._step

    def _read_obs(self) -> Obs:
        qpos = robot_state.qpos14(self.env)[0].cpu().numpy().astype(np.float32)
        qvel = robot_state.qvel14(self.env)[0].cpu().numpy().astype(np.float32)
        return Obs(step=self._step, time_s=self._step * self.control_dt, qpos=qpos, qvel=qvel)

    def _snapshot(self):
        """The state the render stage replays: all joint positions and the root pose of every object
        and container."""
        env = self.env
        self._rows["replay_joint_pos"].append(robot_state.full_joint_pos(env))
        poses = [
            env.scene[entity].data.root_link_pose_w.torch[0].cpu().numpy().astype(float)
            for entity in env.cfg.rigid_entities()
        ]
        self._rows["replay_object_pose"].append(np.stack(poses) if poses else np.zeros((0, 7)))

    def _record(self, action, phase):
        rows, obs = self._rows, self._obs
        rows["time_s"].append(obs.time_s)
        rows["qpos"].append(obs.qpos)
        rows["qvel"].append(obs.qvel)
        rows["action"].append(action)
        rows["phase"].append(phase)
        rows["finger_contact_n"].append(
            np.concatenate([robot_state.finger_contact_n(self.env, side) for side in ARMS])
        )
        self._snapshot()

    def trajectory(self) -> dict:
        """Everything recorded so far. The two replay arrays have one entry more than rows: the last is
        the final state."""
        rows = self._rows
        self._snapshot()
        data = {
            key: np.asarray(rows[key])
            for key in ("time_s", "qpos", "qvel", "action", "finger_contact_n")
        }
        data["phase"] = np.asarray(rows["phase"], dtype=str)
        data["replay_joint_pos"] = np.asarray(rows["replay_joint_pos"])
        data["replay_object_pose"] = np.asarray(rows["replay_object_pose"])
        rows["replay_joint_pos"].pop()
        rows["replay_object_pose"].pop()
        data["terminal_qpos"] = self._obs.qpos
        return data
