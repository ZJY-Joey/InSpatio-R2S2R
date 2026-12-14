"""Starter HardwareTransport template connecting a frozen policy bundle to ROS 2 / HTTP 100 Hz / vendor SDK."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from r2s2r.policies.code_policy.interfaces import Action, HardwareTransport, Observation


class TemplateHardwareTransport(HardwareTransport):
    """Replace the stubbed I/O calls with your robot's ROS 2 topics, 100 Hz HTTP streamer, or vendor SDK."""

    def __init__(self, contract: dict[str, Any], bundle_dir: Path):
        self.contract = contract
        self.bundle_dir = bundle_dir
        self._sides = list(contract["robot"]["sides"])
        self._dof = int(contract["robot"]["dof_per_arm"])
        self._q_park = np.radians(contract["robot"]["park_rest_q_deg"])
        # Accept BOTH power-on `startup_q_deg` (e.g. all-zero mechanical fold) and post-cycle `park_rest_q_deg`
        # during real-hardware startup checks so a 3-deg limit-padded park never blocks cold power-on!
        self._q_startup = np.radians(
            contract["robot"].get("startup_q_deg", contract["robot"]["park_rest_q_deg"])
        )
        g_cfg = contract["robot"].get("gripper", {})
        # IMPORTANT: Separate command clamping (`max_opening_m`) from encoder feedback validation
        # (`encoder_max_opening_m`, e.g. 0.105 m for a 100 mm jaw that reports 99.6–99.7 mm fully open!).
        self._cmd_max_open_m = float(g_cfg.get("max_opening_m", 0.089))
        self._enc_max_open_m = float(
            g_cfg.get("encoder_max_opening_m", max(self._cmd_max_open_m + 0.015, 0.105))
        )
        self._step = 0

    def connect(self) -> None:
        print("[TemplateHardwareTransport] Connect to your physical robot bridge here.")

    def disconnect(self) -> None:
        print("[TemplateHardwareTransport] Disconnected cleanly.")

    def stop_motion(self) -> None:
        print("[TemplateHardwareTransport] E-STOP / stop_motion invoked!")

    def get_observation(self) -> Observation:
        self._step += 1
        return Observation(
            step=self._step,
            sim_time_s=self._step / float(self.contract["policy_io"]["control_hz"]),
            q_pos={s: self._q_park.copy() for s in self._sides},
            q_vel={s: np.zeros(self._dof) for s in self._sides},
            gripper_pos=dict.fromkeys(self._sides, 0.0),
            cameras={},
        )

    def send_action(self, action: Action) -> None:
        # Stream action.joint_targets & action.gripper_targets to your physical controller
        _ = action

    def park(self) -> None:
        print("[TemplateHardwareTransport] Returning smoothly to park_rest_q_deg.")
