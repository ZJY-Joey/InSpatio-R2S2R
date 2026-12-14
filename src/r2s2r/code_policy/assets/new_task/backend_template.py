"""Starter MuJoCo TaskBackend template for new user tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from r2s2r.policies.code_policy.interfaces import (
    Action,
    EpisodeResult,
    Observation,
    TaskBackend,
)


class CustomTaskBackend(TaskBackend):
    """Implement your MuJoCo simulation scene, sensor noise, and hidden post-settle judge here.

    TIP: Always wrap camera rendering in `LazyCameraMap({"front": self._render_front, ...})`
    so trajectory stepping performs ZERO renders unless the policy explicitly requests a frame!
    """

    def __init__(self, task_dir: Path, contract: dict[str, Any]):
        self.task_dir = task_dir
        self.contract = contract
        self._sides = list(contract["robot"]["sides"])
        self._dof = int(contract["robot"]["dof_per_arm"])
        self._step = 0
        self._regime = "nominal"
        self._seed = 0

    def task_info(self) -> dict[str, Any]:
        return {
            "project_name": self.contract["project"]["name"],
            "robot": self.contract["robot"],
            "sensors": self.contract["sensors"],
            "policy_io": self.contract["policy_io"],
            "task": self.contract["task"],
            "assets": self.contract["assets"],
        }

    def list_regimes(self, split: str) -> dict[str, list[int]]:
        key = "dev_regimes" if split == "dev" else "sealed_regimes"
        return {k: [int(s) for s in v] for k, v in self.contract["evaluation"][key].items()}

    def reset(self, regime: str, seed: int) -> Observation:
        self._regime = regime
        self._seed = seed
        self._step = 0
        q_park = np.radians(self.contract["robot"]["park_rest_q_deg"])
        return Observation(
            step=0,
            sim_time_s=0.0,
            q_pos={s: q_park.copy() for s in self._sides},
            q_vel={s: np.zeros(self._dof) for s in self._sides},
            gripper_pos=dict.fromkeys(self._sides, 0.0),
            cameras={},
        )

    def step(self, action: Action) -> tuple[Observation, bool]:
        self._step += 1
        dt = 1.0 / float(self.contract["policy_io"]["control_hz"])
        q_park = np.radians(self.contract["robot"]["park_rest_q_deg"])
        obs = Observation(
            step=self._step,
            sim_time_s=self._step * dt,
            q_pos={
                s: np.asarray(action.joint_targets.get(s, q_park), dtype=np.float64)
                for s in self._sides
            },
            q_vel={s: np.zeros(self._dof) for s in self._sides},
            gripper_pos={s: float(action.gripper_targets.get(s, 0.0)) for s in self._sides},
            cameras={},
        )
        return obs, bool(action.done)

    def grade(self) -> EpisodeResult:
        raise NotImplementedError(
            "Implement your hidden physical post-settle grading predicate in CustomTaskBackend.grade()."
        )
