# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Freeze measured follower targets without changing joint enable or control mode.

Feedback confirmation is evidence of enabled, stable encoder positions. It is
not a measurement of holding force or an independent emergency-stop function.
The owner must revoke follow authorization before calling request().
"""

from __future__ import annotations

import copy
import struct
import time
from collections.abc import Callable, Collection

from .config import SIDES, Settings
from .position import PAIR_SKEW_NS, follower_command_joints
from .protocol import (
    GRIP_STATE,
    GRIP_TARGET,
    JOINT_STATES,
    JOINT_TARGETS,
    MOTORS,
    STATUS,
    Event,
    status_detail,
)

FOLLOWERS = tuple(f"{side}_follower" for side in SIDES)


class HoldError(RuntimeError):
    pass


class JointHold:
    def __init__(
        self,
        settings: Settings,
        send: Callable[[str, Event], int],
        *,
        hardware: bool = False,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.settings, self.send = settings, send
        self.hardware, self.clock_ns = hardware, clock_ns
        self.clear()

    def clear(self) -> None:
        self.report: dict = dict(state="inactive", followers={}, started_ns=0)

    def validate_pose(
        self, events: dict[int, Event], now_ns: int, *, measured: bool = False
    ) -> list[int]:
        for cid in (STATUS, *MOTORS, *JOINT_STATES):
            event = events.get(cid)
            budget = (
                self.settings.source_max_age_s
                if cid in JOINT_STATES
                else self.settings.hold_feedback_max_age_s
            )
            if event is None or not 0 <= now_ns - event.received_ns <= budget * 1e9:
                raise HoldError(f"missing/stale feedback 0x{cid:03x}")
        status = events[STATUS]
        if status.values not in ((1, 0, 1, 0, 0), (1, 0, 1, 2, 0)):
            raise HoldError(f"follower is not healthy CAN/MOVE_J: {status_detail(status)}")
        if any(events[cid].values != (0x40,) for cid in MOTORS):
            raise HoldError("a joint is disabled or reports a driver fault")
        if (
            max(events[i].received_ns for i in JOINT_STATES)
            - min(events[i].received_ns for i in JOINT_STATES)
            > PAIR_SKEW_NS
        ):
            raise HoldError(f"joint-pair feedback skew exceeds {PAIR_SKEW_NS // 1_000_000} ms")
        values = []
        for cid in JOINT_STATES:
            event = events[cid]
            if len(event.data) != 8 or struct.unpack(">ii", event.data) != event.values:
                raise HoldError("malformed or inconsistent joint feedback")
            values.extend(event.values)
        # A follower resting past a limit is held at the limit.
        return values if measured else list(follower_command_joints(tuple(values), self.settings))

    def _gripper_feedback(self, events: dict[int, Event], now_ns: int) -> Event:
        event = events.get(GRIP_STATE)
        if (
            event is None
            or not 0 <= now_ns - event.received_ns <= self.settings.source_max_age_s * 1e9
        ):
            raise HoldError("missing/stale gripper feedback")
        width, status, mode = event.values
        if status != 0x40 or mode != 0 or not 0 <= width <= self.settings.gripper_max_m * 1e6:
            raise HoldError("gripper not healthy or width outside configured limits")
        return event

    def request(
        self,
        feedback: dict[str, dict[int, Event]],
        now_ns: int,
        *,
        best_effort: bool = False,
        follower: str | None = None,
        send_gripper: Callable[[str, Event], int] | None = None,
        gripper_roles: Collection[str] = FOLLOWERS,
    ) -> None:
        if follower is not None and follower not in FOLLOWERS:
            raise HoldError("hold scope must be a follower")
        roles = FOLLOWERS if follower is None else (follower,)
        # Repeated stop cannot recapture a moving arm, resend or chase feedback.
        if self.report["state"] in ("requested", "feedback_stable"):
            if tuple(self.report["followers"]) != roles:
                raise HoldError("cannot change an active hold scope")
            return
        self.report = dict(state="requested", followers={}, started_ns=now_ns)
        if self.hardware and not self.settings.hardware_hold_enabled:
            self.report.update(state="failed", reason="hardware hold TX disabled")
            raise HoldError(self.report["reason"])
        plans = {}
        for role in roles:
            entry: dict = dict(
                state="not_sent",
                accepted_count=0,
                accepted_ns=0,
                stable_since_ns=None,
            )
            self.report["followers"][role] = entry
            try:
                events = feedback[role]
                target = self.validate_pose(events, max(now_ns, self.clock_ns()))
                entry.update(
                    target_millidegrees=target,
                    source_component_ns=[events[c].received_ns for c in JOINT_STATES],
                )
                joint_plan = []
                for idx, (cid, src) in enumerate(zip(JOINT_TARGETS, JOINT_STATES, strict=True)):
                    pair = tuple(target[idx * 2 : idx * 2 + 2])
                    joint_plan.append(
                        Event(cid, struct.pack(">ii", *pair), pair, events[src].received_ns)
                    )
                # A missing gripper sample must never suppress the six-joint hold.
                plans[role] = joint_plan
                if send_gripper is not None and role in gripper_roles:
                    gripper = self._gripper_feedback(events, max(now_ns, self.clock_ns()))
                    width = gripper.values[0]
                    entry["target_gripper_um"] = width
                    joint_plan.append(
                        Event(
                            GRIP_TARGET,
                            struct.pack(">iHBB", width, 500, 1, 0),
                            (width, 1, 0),
                            gripper.received_ns,
                        )
                    )
            except Exception as exc:
                entry.update(state="failed", reason=str(exc))
        if not best_effort and len(plans) != len(roles):
            self.report.update(
                state="failed",
                reason=(
                    "preflight rejected; neither arm was sent a hold target"
                    if follower is None
                    else f"preflight rejected; {follower} was not sent a hold target"
                ),
            )
            raise HoldError(self.report["reason"])
        # Writes across CAN buses are sequential. A failure on one must not skip
        # the other healthy follower; partial batches are explicitly reported.
        for role, plan in plans.items():
            entry = self.report["followers"][role]
            try:
                incomplete = entry["state"] == "failed"
                for event in plan:
                    sent_at = max(now_ns, self.clock_ns())
                    self.validate_pose(feedback[role], sent_at)
                    if event.can_id == GRIP_TARGET:
                        assert send_gripper is not None
                        self._gripper_feedback(feedback[role], sent_at)
                        accepted = send_gripper(role, event)
                    else:
                        accepted = self.send(role, event)
                    if type(accepted) is not int or accepted < sent_at:
                        raise HoldError("backend did not confirm a write acceptance time")
                    entry["accepted_count"] += 1
                    entry["accepted_ns"] = accepted
                if not incomplete:
                    entry["state"] = "awaiting_feedback"
            except Exception as exc:
                entry.update(state="failed", reason=str(exc))
        if any(v["state"] == "failed" for v in self.report["followers"].values()):
            self.report.update(
                state="failed", reason="hold incomplete; no automatic reset/disable/retry"
            )
            raise HoldError(self.report["reason"])

    def tick(self, feedback: dict[str, dict[int, Event]], now_ns: int) -> None:
        # Also monitor the successfully written side after a partial failure.
        for role, entry in self.report["followers"].items():
            if entry["state"] not in ("awaiting_feedback", "feedback_stable"):
                continue
            try:
                events = feedback[role]
                current = self.validate_pose(events, now_ns, measured=True)
                ids = (STATUS, *MOTORS, *JOINT_STATES)
                grip_error = None
                if "target_gripper_um" in entry:
                    grip = self._gripper_feedback(events, now_ns)
                    grip_error = abs(grip.values[0] - entry["target_gripper_um"])
                    entry["gripper_deviation_mm"] = grip_error / 1000
                    ids += (GRIP_STATE,)
                post_write = all(events[c].received_ns > entry["accepted_ns"] for c in ids)
                deviation = max(
                    abs(a - b) for a, b in zip(current, entry["target_millidegrees"], strict=True)
                )
                entry["max_deviation_deg"] = deviation / 1000
                within = deviation <= self.settings.hold_tolerance_deg * 1000 and (
                    grip_error is None or grip_error < 1000
                )
                if entry["state"] == "feedback_stable" and not within:
                    raise HoldError("position left the frozen-target tolerance")
                if post_write and within:
                    if entry["stable_since_ns"] is None:
                        entry["stable_since_ns"] = now_ns
                    if now_ns - entry["stable_since_ns"] >= self.settings.hold_stable_s * 1e9:
                        entry["state"] = "feedback_stable"
                else:
                    entry["stable_since_ns"] = None
                if (
                    entry["state"] != "feedback_stable"
                    and now_ns - self.report["started_ns"]
                    > self.settings.hold_verify_timeout_s * 1e9
                ):
                    raise HoldError("post-write stable feedback not confirmed before timeout")
            except Exception as exc:
                entry.update(state="failed", reason=str(exc))
        states = [v["state"] for v in self.report["followers"].values()]
        if "failed" in states:
            self.report["state"] = "failed"
        elif states and all(v == "feedback_stable" for v in states):
            self.report["state"] = "feedback_stable"

    def snapshot(self) -> dict:
        return copy.deepcopy(self.report)
