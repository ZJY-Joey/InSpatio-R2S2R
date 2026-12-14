# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Training references for a healthy, authorized follower while its leader is idle."""

from .position import Pose, wire_to_qpos

# Dataset QC in wire units. A wider measured opening is expected during a grasp.
# A paused follower settles up to 0.6 degrees from where it stopped (wrist joints,
# 154 pauses measured on 2026-11-25), so drift means more than that.
IDLE_JOINT_DRIFT_MDEG = 1000
IDLE_GRIP_DRIFT_UM = 1000


class TeachingHolds:
    def __init__(self) -> None:
        # Hardware staging writes joints only. It cannot establish a grip command.
        self.commanded: set[str] = set()
        self.anchors: dict[str, tuple[str, tuple[int, ...]]] = {}
        self.samples: dict[str, dict] = {}

    def idle(
        self,
        side: str,
        measured: Pose,
        now_ns: int,
        *,
        paused_at: tuple[int, ...] | None = None,
        max_age_ns: int,
    ) -> None:
        if paused_at is not None and side in self.commanded:
            self.anchors[side] = ("paused_hold", paused_at)
        if now_ns - min(measured.stamps) > max_age_ns:
            return
        origin, reference = self.anchors.setdefault(side, ("initial_hold", measured.values))
        joints_drifted = any(
            abs(a - b) > IDLE_JOINT_DRIFT_MDEG
            for a, b in zip(reference[:6], measured.values[:6], strict=True)
        )
        grip_drifted = (
            origin == "initial_hold" and abs(reference[6] - measured.values[6]) > IDLE_GRIP_DRIFT_UM
        )
        if joints_drifted or grip_drifted:
            origin = "unverified_drift"  # Keep evidence for review, keeping the original anchor.
        self.put(side, origin, reference, now_ns)

    def put(self, side: str, origin: str, values: tuple[int, ...], now_ns: int) -> None:
        self.samples[side] = dict(qpos=wire_to_qpos(values), source_ns=now_ns, origin=origin)
