"""Mock HardwareTransport demonstrating `--check-only` commissioning for the frozen deliverable bundle."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from r2s2r.policies.code_policy.interfaces import (
    Action,
    CameraFrame,
    HardwareTransport,
    Observation,
)


class MockDualArmTransport(HardwareTransport):
    """Read-only demonstration transport (replace with your ROS 2 / 100 Hz HTTP bridge for physical hardware)."""

    def __init__(self, contract: dict[str, Any], bundle_dir: Path):
        self.contract = contract
        self.bundle_dir = bundle_dir
        self._sides = list(contract["robot"]["sides"])
        self._park = {
            s: np.asarray(contract["robot"]["park_poses"][s], dtype=np.float64) for s in self._sides
        }
        self._step = 0

    def connect(self) -> None:
        print("[MockDualArmTransport] Connected (demo transport — no physical robot attached).")

    def disconnect(self) -> None:
        print("[MockDualArmTransport] Disconnected cleanly.")

    def stop_motion(self) -> None:
        print("[MockDualArmTransport] stop_motion() triggered.")

    def get_observation(self) -> Observation:
        self._step += 1
        # Synthetic empty tabletop RGB-D frame for offline --check-only smoke test
        h, w = 240, 320
        rgb = np.full((h, w, 3), 185, dtype=np.uint8)
        depth = np.full((h, w), 0.90, dtype=np.float32)
        kmat = np.array(
            [[220.0, 0.0, 160.0], [0.0, 220.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        world_from_cam = np.eye(4, dtype=np.float64)
        world_from_cam[1, 1] = -1.0
        world_from_cam[2, 2] = -1.0
        world_from_cam[:3, 3] = [0.0, 0.0, 0.90]
        return Observation(
            step=self._step,
            sim_time_s=self._step / float(self.contract["policy_io"]["control_hz"]),
            q_pos={s: self._park[s].copy() for s in self._sides},
            q_vel={s: np.zeros(6, dtype=np.float64) for s in self._sides},
            gripper_pos=dict.fromkeys(self._sides, 0.09),
            cameras={
                "front": CameraFrame(
                    name="front", rgb=rgb, depth_m=depth, K=kmat, T_world_optical=world_from_cam
                )
            },
        )

    def send_action(self, action: Action) -> None:
        _ = action

    def park(self) -> None:
        print("[MockDualArmTransport] Parked at park_poses.")
