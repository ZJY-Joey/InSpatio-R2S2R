# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Assemble leader input and build bounded position batches without device I/O."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from .config import Settings
from .protocol import GRIP_TARGET, JOINT_TARGETS, MODE, Event, reference_decode

PAIR_SKEW_NS = 10_000_000
STEP_NS = 20_000_000
MAX_STEP_NS = 40_000_000
TRACKING_LIMIT_MDEG = 10_000
GRIP_SPEED_UM_S = 20_000
# The four-arm home: six zero angles; grippers open to Settings.command_open_max_um.
HOME_JOINTS = (0, 0, 0, 0, 0, 0)
FOLLOWER_HOME_TOLERANCE_MDEG = 100
# A leader this far past a joint limit still counts as resting on it. Further out the
# follower waits at the limit and the action label is marked "saturated_limit".
LIMIT_TOLERANCE_MDEG = 500


class PositionBatchExpired(RuntimeError):
    """The deadline elapsed before the backend attempted this frame."""


@dataclass(frozen=True)
class Pose:
    # Six millidegree values followed by one opening in micrometres.
    values: tuple[int, ...]
    stamps: tuple[int, ...]

    def recent(self, now_ns: int, age_ns: float) -> bool:
        return 0 <= now_ns - max(self.stamps[:3]) <= now_ns - min(self.stamps[:3]) <= age_ns

    def qpos(self) -> list[float]:
        return wire_to_qpos(self.values)


def wire_to_qpos(values: tuple[int, ...]) -> list[float]:
    return [*(math.radians(v / 1000) for v in values[:6]), values[6] / 1e6]


def check_position(values: tuple[int, ...], settings: Settings) -> None:
    for i, (value, (lo, hi)) in enumerate(
        zip(values[:6], settings.joint_limits_mdeg, strict=True), 1
    ):
        if not lo <= value <= hi:
            raise ValueError(
                f"joint {i} outside configured limits: {value} not in [{lo}, {hi}] mdeg; no clamping"
            )
    if not 0 <= values[6] <= settings.gripper_max_m * 1e6:
        raise ValueError("follower opening outside configured limits")


def follower_command_joints(
    joints: tuple[int, ...],
    settings: Settings,
) -> tuple[int, ...]:
    """Joints as a command: a value past a joint limit becomes the limit.

    Used for leader readings and for measured follower feedback. A leader can be
    pushed past the follower's limits (they are the firmware's, see config.py), and
    a follower commanded onto a limit measures up to 0.7 degrees past it. Neither
    is a fault: the follower is commanded to the limit and continues from there.
    """
    return tuple(
        min(hi, max(lo, value))
        for value, (lo, hi) in zip(joints, settings.joint_limits_mdeg, strict=True)
    )


class LeaderInput:
    """A completed joint cycle and the last observed legal handle position."""

    def __init__(self, endpoints_um: tuple[int, int], max_open_um: int) -> None:
        self.closed_um, self.open_um = endpoints_um
        self.max_open_um = max_open_um
        self.pending: list[Event] = []
        self.joints: tuple[Event, ...] = ()
        self.grip: tuple[int, int] | None = None
        self.last_ns = -1

    def observe(self, event: Event) -> None:
        if event.received_ns < self.last_ns:
            return
        self.last_ns = event.received_ns
        if event.can_id == GRIP_TARGET:
            raw, status, zero = event.values
            if status != 1 or zero or not self.closed_um - 10_000 <= raw <= self.open_um + 10_000:
                raise ValueError("invalid leader handle range, status or zeroing request")
            fraction = (raw - self.closed_um) / (self.open_um - self.closed_um)
            self.grip = (round(self.max_open_um * min(1.0, max(0.0, fraction))), event.received_ns)
        elif event.can_id == JOINT_TARGETS[0]:
            self.pending = [event]
        elif event.can_id in JOINT_TARGETS:
            if (
                not self.pending
                or event.can_id != JOINT_TARGETS[len(self.pending)]
                or event.received_ns - self.pending[0].received_ns > PAIR_SKEW_NS
            ):
                self.pending.clear()
                return
            self.pending.append(event)
            if len(self.pending) == len(JOINT_TARGETS):
                self.joints = tuple(self.pending)
                self.pending.clear()

    def pose(self, now_ns: int) -> Pose | None:
        if not self.joints or self.grip is None or self.grip[1] > now_ns:
            return None
        opening, time_ns = self.grip
        return Pose(
            (*(v for frame in self.joints for v in frame.values), opening),
            (*(frame.received_ns for frame in self.joints), time_ns),
        )


class CommandInput:
    """Joint targets from an external policy, used in place of a leader arm.

    Commands arrive at the policy's control rate (about 30 Hz) while the follow
    loop asks for a target at 100 Hz or more. Returning the newest command each
    time makes the arm sprint to it and wait. ``pose`` instead moves linearly
    from the previous command to the newest over one command interval, which
    costs one interval of delay. Goals beyond the configured travel are
    projected onto it and counted in ``clipped``.

    Joint goals stop ``LIMIT_MARGIN_MDEG`` short of each limit, because an arm
    driven exactly onto a limit measures a fraction of a degree past it. A limit
    of zero keeps no margin, because zero is the home pose.
    """

    MAX_INTERVAL_NS = 100_000_000
    LIMIT_MARGIN_MDEG = 1000
    joints: tuple[Event, ...] = ()  # No teaching cycle; read by the home check.

    def __init__(self, settings: Settings) -> None:
        margin = self.LIMIT_MARGIN_MDEG
        self.limits = (
            *(
                (lo + margin * (lo != 0), hi - margin * (hi != 0))
                for lo, hi in settings.joint_limits_mdeg
            ),
            (0, settings.command_open_max_um),
        )
        self.previous: tuple[tuple[int, ...], int] | None = None
        self.latest: tuple[tuple[int, ...], int] | None = None
        self.clipped = 0

    def observe(self, event: Event) -> None:
        """Leader frames do not steer a policy session."""

    def command(self, qpos, received_ns: int) -> None:
        """``qpos`` is six joint angles in radians and the opening in metres."""
        values = [float(v) for v in qpos]
        if len(values) != 7 or not all(math.isfinite(v) for v in values):
            raise ValueError("policy command must be seven finite values")
        if self.latest is not None and received_ns <= self.latest[1]:
            return
        wire = (*(round(math.degrees(v) * 1000) for v in values[:6]), round(values[6] * 1e6))
        bounded = tuple(min(hi, max(lo, v)) for v, (lo, hi) in zip(wire, self.limits, strict=True))
        self.clipped += bounded != wire
        self.previous, self.latest = self.latest, (bounded, received_ns)

    def pose(self, now_ns: int) -> Pose | None:
        if self.latest is None or self.latest[1] > now_ns:
            return None
        values, at = self.latest
        if self.previous is not None and 0 < at - self.previous[1] <= self.MAX_INTERVAL_NS:
            start, before = self.previous
            fraction = min(1.0, (now_ns - at) / (at - before))
            values = tuple(
                round(a + (b - a) * fraction) for a, b in zip(start, values, strict=True)
            )
        return Pose(values, (at, at, at, at))


def step_towards(
    previous: tuple[int, ...],
    target: tuple[int, ...],
    elapsed_ns: int,
    *,
    joint_speed_rad_s: float,
    direct_gripper: bool = False,
) -> tuple[int, ...]:
    dt_s = min(max(elapsed_ns, 0), MAX_STEP_NS) / 1e9
    # Floor in wire units so quantization itself cannot exceed a speed bound.
    joint_step = math.floor(math.degrees(joint_speed_rad_s) * 1000 * dt_s)
    grip_step = (
        abs(target[6] - previous[6]) if direct_gripper else math.floor(GRIP_SPEED_UM_S * dt_s)
    )
    budgets = (joint_step,) * 6 + (grip_step,)
    return tuple(
        a + max(-d, min(d, b - a)) for a, b, d in zip(previous, target, budgets, strict=True)
    )


def position_frames(pose: Pose, *, joints_only: bool = False) -> tuple[Event, ...]:
    events = tuple(
        reference_decode(cid, struct.pack(">ii", *pose.values[i * 2 : i * 2 + 2]), pose.stamps[i])
        for i, cid in enumerate(JOINT_TARGETS)
    )
    if joints_only:
        return events
    grip = reference_decode(
        GRIP_TARGET, struct.pack(">iHBB", pose.values[6], 500, 1, 0), pose.stamps[3]
    )
    return (*events, grip)


def position_mode(received_ns: int, speed_pct: int = 10, *, high_follow: bool = False) -> Event:
    """CAN control, MOVE_J. ``high_follow`` selects the firmware's MIT mode (0xAD).

    Ordinary position-speed mode plans a new trajectory for every target, which
    makes a follower stutter under a 100 Hz target stream. High-follow tracks
    each target directly; it is what the leader itself broadcasts.
    """
    mit = 0xAD if high_follow else 0
    return reference_decode(MODE, bytes([1, 1, speed_pct, mit, 0, 0, 0, 0]), received_ns)
