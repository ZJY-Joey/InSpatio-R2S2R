# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Bounded follower takeover. No leader, gripper, enable or reset commands."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from .config import SIDES, Settings
from .position import (
    STEP_NS,
    Pose,
    check_position,
    follower_command_joints,
    position_frames,
    position_mode,
)
from .protocol import Event, status_detail

BASELINE_NS = 250_000_000
VERIFY_NS = 500_000_000
VERIFY_TIMEOUT_NS = 2_000_000_000


@dataclass(frozen=True)
class TakeoverSample:
    pose: Pose
    status: Event
    oldest_ns: int


def _within(actual: Pose, target: Pose, joint_mdeg: int, grip_um: int) -> bool:
    return (
        all(abs(a - b) <= joint_mdeg for a, b in zip(actual.values[:6], target.values[:6]))
        and abs(actual.values[6] - target.values[6]) <= grip_um
    )


class Takeover:
    """HOME ALL: switch both followers to CAN/MOVE_J at their measured pose, then verify."""

    def __init__(
        self,
        settings: Settings,
        start_ns: int,
        send: Callable[[str, Event], int],
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.settings, self.send, self.clock_ns = settings, send, clock_ns
        self.start_ns = start_ns
        self.targets: dict[str, Pose] = {}
        self.write_attempted = False
        self.switching: tuple[str, ...] = ()
        self.first_hold_ns = self.last_hold_ns = 0
        self.baseline: dict[str, TakeoverSample] = {}
        self.baseline_ns = self.sent_ns = self.stable_ns = 0
        self.report = dict(state="checking", accepted=[])

    def fail(self, reason: str) -> None:
        self.report.update(state="failed", reason=reason)

    def step(self, samples: dict[str, TakeoverSample], now_ns: int) -> None:
        if self.report["state"] not in ("checking", "verifying"):
            return
        if set(samples) != set(SIDES):
            raise ValueError("takeover requires feedback from both followers")
        targets = {}
        for side, sample in samples.items():
            # A homing request may start a fraction of a degree beyond a one-sided
            # zero limit. Stage zero for that axis only.
            joints = follower_command_joints(sample.pose.values[:6], self.settings)
            pose = replace(sample.pose, values=(*joints, sample.pose.values[6]))
            check_position(pose.values, self.settings)
            targets[side] = pose
            ctrl, arm, move, teach, error = sample.status.values
            ended_teaching = ctrl == 2 and teach == 2
            if (
                ctrl not in (0, 1, 2)
                or arm
                or teach not in (0, 2)
                or error
                or (move != 1 and not (ended_teaching and move == 0))
                or (ctrl == 2 and not ended_teaching)
            ):
                raise ValueError(
                    f"{side}: unsupported takeover state: {status_detail(sample.status)}"
                )

        if self.sent_ns:
            self._verify(samples, now_ns)
            return

        if not self.baseline or any(
            s.status.values != self.baseline[side].status.values
            or not _within(s.pose, self.baseline[side].pose, 100, 1000)
            for side, s in samples.items()
        ):
            self.baseline, self.baseline_ns = samples, now_ns
            return
        if now_ns - self.baseline_ns < BASELINE_NS:
            return
        if not all(
            all(0 <= now_ns - ts < self.settings.source_max_age_s * 1e9 for ts in s.pose.stamps)
            for s in samples.values()
        ):
            return
        switching = tuple(side for side in SIDES if samples[side].status.values[0] != 1)
        if not switching:
            self.report.update(state="already_ready", feedback_ns=now_ns)
            return
        self.baseline = samples
        self.switching = switching
        self.targets = {
            side: targets[side] if side in switching else samples[side].pose for side in SIDES
        }
        # Stage the measured joints before selecting CAN on either follower.
        frames = [
            (side, frame)
            for side in switching
            for frame in position_frames(targets[side], joints_only=True)
        ]
        frames.extend((side, position_mode(min(targets[side].stamps[:3]))) for side in switching)
        for side, frame in frames:
            self.sent_ns = self._write(side, frame)
            self.report["accepted"].append(
                dict(side=side, can_id=hex(frame.can_id), accepted_ns=self.sent_ns)
            )
        self.report["state"] = "verifying"

    def _write(self, side: str, frame: Event) -> int:
        before_ns = self.clock_ns()
        if not 0 <= before_ns - frame.received_ns < self.settings.source_max_age_s * 1e9:
            raise TimeoutError(f"{side}: takeover pose expired before send")
        self.write_attempted = True
        accepted_ns = self.send(f"{side}_follower", frame)
        if type(accepted_ns) is not int or accepted_ns < before_ns:
            raise RuntimeError("takeover writer did not confirm frame acceptance")
        return accepted_ns

    def _verify(self, samples: dict[str, TakeoverSample], now_ns: int) -> None:
        followers = {}
        moved = []
        mode_confirmed = True
        for side, sample in samples.items():
            initial = self.baseline[side].pose.values
            goal = self.targets[side].values
            actual = sample.pose.values
            errors = [a - b for a, b in zip(actual, goal, strict=True)]
            waiting_for = []
            if sample.oldest_ns <= self.sent_ns:
                waiting_for.append("post_switch_feedback")
            if sample.status.values[:3] != (1, 0, 1):
                waiting_for.append("CAN/MOVE_J")
            mode_confirmed &= not waiting_for
            if side in self.switching and (
                not self.first_hold_ns or min(sample.pose.stamps[:3]) <= self.first_hold_ns
            ):
                waiting_for.append("post_hold_feedback")
            if max(abs(err) for err in errors[:6]) > 200:
                waiting_for.append("joint_target")
            if abs(errors[6]) > 1000:
                waiting_for.append("gripper_position")
            if abs(actual[6] - initial[6]) > 1000 or any(
                not min(start, target) - 200 <= value <= max(start, target) + 200
                for value, start, target in zip(actual[:6], initial[:6], goal[:6], strict=True)
            ):
                moved.append(side)
            followers[side] = dict(
                status=status_detail(sample.status),
                oldest_feedback_ns=sample.oldest_ns,
                joint_error_mdeg=errors[:6],
                gripper_error_um=errors[6],
                waiting_for=waiting_for,
            )
        self.report["followers"] = followers
        if moved:
            raise ValueError(f"{', '.join(moved)}: pose changed during takeover")
        if any(details["waiting_for"] for details in followers.values()):
            self.stable_ns = 0
        elif not self.stable_ns:
            self.stable_ns = now_ns
        stable_for_ns = now_ns - self.stable_ns if self.stable_ns else 0
        self.report["stable_for_ms"] = stable_for_ns // 1_000_000
        if now_ns - self.sent_ns > VERIFY_TIMEOUT_NS:
            detail = (
                "; ".join(
                    f"{side}: {', '.join(values['waiting_for'])}"
                    for side, values in followers.items()
                    if values["waiting_for"]
                )
                or f"stable for {self.report['stable_for_ms']} ms"
            )
            raise TimeoutError(
                f"new CAN/MOVE_J feedback did not stabilize after takeover ({detail})"
            )
        if stable_for_ns >= VERIFY_NS:
            self.report.update(
                state="confirmed",
                feedback_ns=now_ns,
                post_status={side: list(s.status.values) for side, s in samples.items()},
                final_pose_mdeg_um={side: list(s.pose.values) for side, s in samples.items()},
            )
            return
        if mode_confirmed:
            self._refresh_hold(samples, now_ns)

    def _refresh_hold(self, samples: dict[str, TakeoverSample], now_ns: int) -> None:
        # Some controllers consume joint targets only once CAN/MOVE_J is active.
        # Keep the original targets, using live feedback only to authorize each batch.
        if self.last_hold_ns and now_ns - self.last_hold_ns < STEP_NS:
            return
        if not all(
            s.pose.recent(now_ns, self.settings.source_max_age_s * 1e9) for s in samples.values()
        ):
            return
        for side in self.switching:
            pose = replace(self.targets[side], stamps=samples[side].pose.stamps)
            for frame in position_frames(pose, joints_only=True):
                self.last_hold_ns = self._write(side, frame)
        if not self.first_hold_ns:
            self.first_hold_ns = self.last_hold_ns
        self.report["hold_batches"] = self.report.get("hold_batches", 0) + 1
