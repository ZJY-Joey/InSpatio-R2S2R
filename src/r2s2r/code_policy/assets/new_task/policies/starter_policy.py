"""Minimal zero-privilege PolicyBase starter template (for ANY single/dual-arm 5/6/7-DOF robot).

TIP — Don't reinvent fragile state-machine glue from scratch! Reuse the battle-tested primitives in
`r2s2r.policies.code_policy.classical`:
  - `MuJoCoArmKinematics`   : FK, DLS Jacobian IK, 180-deg wrist branch, radial-tilt wrist-limit fallback, collision sweep
  - `JointArrivalMonitor`   : 3-tier deadlock-proof arrival tolerant to real PD gravity droop + via-point blending
  - `PhysicalGripperGate`   : closed-loop encoder close-stall, release command-snap + slow unwind wait, open-jaw park check
  - `sample_diverse_bin_slots` & `verify_release_clears_container` : oblique-bleed-resistant 2D slots + 3D wall clearance
  - `BinWaitTracker` & `EmptyTableGuard` : deadlock-proof moving-bin tracker & retiring-arm occlusion guard

See `examples/01_desktop_quickstart/code_policy_6dof/policies/articulated_classical.py` for a full working 6-DOF reference!
"""

from __future__ import annotations

from typing import Any

from r2s2r.policies.code_policy.classical import (
    EmptyTableGuard,
    GripperGateConfig,
    JointArrivalMonitor,
    PhysicalGripperGate,
)
from r2s2r.policies.code_policy.interfaces import Action, Observation, PolicyBase


class StarterPolicy(PolicyBase):
    def __init__(self, task_info: dict[str, Any]):
        self.task_info = task_info
        self.arrival = JointArrivalMonitor()
        self.gripper_gate = PhysicalGripperGate(
            GripperGateConfig.from_contract(task_info.get("robot", {}))
        )
        self.empty_guard = EmptyTableGuard(confirm_frames=2)

    def reset(self, task_info: dict[str, Any]) -> None:
        self.task_info = task_info
        self.arrival.reset()
        self.empty_guard.reset()

    def act(self, obs: Observation) -> Action:
        # Always populate `metadata={"phase": ..., "arm": ..., "status": ...}` so `r2s2r code-policy diagnose`
        # and `RealRobotWorker` can print clean live phase timelines!
        return Action(
            joint_targets={s: q.copy() for s, q in obs.q_pos.items()},
            gripper_targets=dict(obs.gripper_pos),
            hold=True,
            done=True,
            metadata={
                "phase": "idle",
                "status": "Replace StarterPolicy.act() with your zero-privilege controller.",
            },
        )


def build_policy(task_info: dict[str, Any]) -> PolicyBase:
    return StarterPolicy(task_info)
