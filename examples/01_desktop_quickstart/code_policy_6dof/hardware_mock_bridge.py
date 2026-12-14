"""Mock 100 Hz chunk-capable HardwareTransport for testing `--check-only`, `--home`, and `--execute` offline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from r2s2r.policies.code_policy.interfaces import Action, HardwareTransport, Observation


class Mock6DOFHardwareTransport(HardwareTransport):
    supports_trajectory_chunks: bool = True

    def __init__(self, contract: dict[str, Any], bundle_dir: Path):
        self.contract = contract
        self.bundle_dir = bundle_dir
        self._park_q = np.radians(
            np.asarray(contract["robot"]["park_rest_q_deg"], dtype=np.float64)
        )
        self._grip_max = float(contract["robot"]["gripper"]["max_opening_m"])
        self._q = self._park_q.copy()
        self._g = self._grip_max
        self._step = 0
        self.chunks_received = 0
        self.homed_called = False

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def stop_motion(self) -> None:
        pass

    def get_observation(self) -> Observation:
        self._step += 1
        return Observation(
            step=self._step,
            sim_time_s=self._step * 0.02,
            q_pos={"right": self._q.copy()},
            q_vel={"right": np.zeros(6, dtype=np.float64)},
            gripper_pos={"right": self._g},
            cameras={},
        )

    def send_action(self, action: Action) -> None:
        if "right" in action.joint_targets:
            q_arr = np.asarray(action.joint_targets["right"], dtype=np.float64)
            if q_arr.ndim == 2:
                self.chunks_received += 1
                self._q = q_arr[-1].copy()
            else:
                self._q = q_arr.copy()
        if "right" in action.gripper_targets:
            g_val = action.gripper_targets["right"]
            self._g = float(g_val[-1] if isinstance(g_val, list) else g_val)

    def park(self) -> None:
        self._q = self._park_q.copy()

    def home_smooth(
        self, *, max_vel_rad_s: float | None = None, open_gripper_first: bool = True
    ) -> None:
        _ = max_vel_rad_s
        self.homed_called = True
        if open_gripper_first:
            self._g = self._grip_max
        self.park()
