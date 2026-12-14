# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Single-owner follow state machine, independent of ROS, sockets, and image processing.

send(role, event) MUST return an integer acceptance timestamp after the write, or raise. There
are no send retries or application command queues. A failure latches both arms.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace

from .config import SIDES, Settings
from .errors import STATE_IDS, FollowError, FollowersNotReady
from .following import FollowingMixin
from .hold import HoldError, JointHold
from .homing import HOME_TIMEOUT_NS, HomingMixin
from .position import (
    HOME_JOINTS,
    PAIR_SKEW_NS,
    CommandInput,
    LeaderInput,
    Pose,
    PositionBatchExpired,
    check_position,
    follower_command_joints,
)
from .protocol import (
    CONTROL,
    CONTROL_MODE_NAMES,
    GRIP_STATE,
    JOINT_STATES,
    JOINT_TARGETS,
    MODE,
    MOTORS,
    STATUS,
    TEACH_STATUS_NAMES,
    Event,
    qpos,
    status_detail,
    valid_mode,
)
from .takeover import Takeover
from .teaching import TeachingHolds

LOG = logging.getLogger(__name__)


class FollowController(HomingMixin, FollowingMixin):
    """Phases, health gate, CAN writes, stop/hold/fault and the status snapshot.

    Homing lives in homing.py and the per-tick follow step in following.py; both
    are mixins that read and write this object's state.
    """

    def __init__(
        self,
        settings: Settings,
        send: Callable[[str, Event], int] | None,
        *,
        hardware: bool = False,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        send_hold: Callable[[str, Event], int] | None = None,
        send_leader_home: Callable[..., int] | None = None,
    ) -> None:
        self.settings = settings
        self.send = send
        self.hardware = hardware
        self.send_leader_home = send_leader_home
        self.home_goal = (*HOME_JOINTS, settings.command_open_max_um)
        self.leaders_in_home: set[str] = set()
        self.leaders_unrestored: set[str] = set()  # restore write failed; retried by stop()
        self.leader_restore_error = ""
        self.clock_ns = clock_ns
        hold_sender = send_hold or send
        if hold_sender is None:
            raise ValueError("a hold callback is required")
        self.hold_wired = send_hold is not None
        self.joint_hold = JointHold(settings, hold_sender, hardware=hardware, clock_ns=clock_ns)
        self.phase = "disconnected"
        self.reason = ""
        self.session = ""
        self.feedback: dict[str, dict[int, Event]] = {role: {} for role in settings.roles}
        self.last_rx_ns: dict[str, int] = {}
        self.accepted_sequence = dict.fromkeys(SIDES, 0)
        self.prepare_ns = 0
        self.home: dict | None = None
        self.last_follow_fault: dict | None = None
        self.motion_stopped = False
        self._invalidate()

    def connected(self) -> None:
        if self.phase != "disconnected":
            raise FollowError("already connected")
        self.phase = "connected"
        self.reason = ""

    def _invalidate(self) -> None:
        self.session = ""
        self.source_kind = "leader"  # or "command" while a policy steers the followers
        self.sources = {
            side: LeaderInput(endpoints, self.settings.command_open_max_um)
            for side, endpoints in zip(SIDES, self.settings.handle_endpoints_um, strict=True)
        }
        self.accepted = {side: {} for side in SIDES}
        self.teaching_holds = TeachingHolds()
        self.joined: set[str] = set()
        self.active: set[str] = set()
        self.last_pose: dict[str, tuple[int, ...]] = {}
        self.last_step_ns = 0
        self.home_targets: dict[str, tuple[int, ...]] = {}
        self.home_sent_ns: dict[str, int] = {}
        self.home_stable_since: int | None = None
        self.leader_restored_ns: dict[str, int] = {}
        self.leader_home_feedback: dict[str, str] = {}
        self.home_takeover: Takeover | None = None

    def stop(self) -> None:
        was_moving = self.phase == "following" or self._home_writes_attempted()
        if was_moving or self.leaders_in_home:
            self.hold(self.clock_ns(), best_effort=True)
            return
        if self.leaders_unrestored:
            # One attempt per operator stop. A fault never retries, so a dead bus is not flooded.
            self.leaders_in_home, self.leaders_unrestored = self.leaders_unrestored, set()
            self.leader_restore_error = ""
            self._restore_leaders()
        self._invalidate()
        if self.phase != "disconnected":
            self.phase = "fault" if self.leader_restore_error else "connected"
        self.reason = self.leader_restore_error
        self._finish_home("stopped", "homing stopped by operator")

    def stop_motion(self) -> None:
        if self.phase == "disconnected":
            raise FollowError("CAN owner is disconnected; stop not confirmed")
        self.motion_stopped = True
        self.stop()

    def hold(self, now_ns: int, *, best_effort: bool = False) -> None:
        # Revoke before validation or CAN writes, including a rejected hold.
        gripper_roles = self._grippers_to_hold()
        self._invalidate()
        if self.phase == "disconnected":
            raise FollowError("cannot hold while disconnected")
        self.phase = "connected"
        if self.hardware and not self.hold_wired:
            raise FollowError("hardware hold backend is not wired")
        reason = self._hold_after_revoke(
            now_ns, best_effort=best_effort, gripper_roles=gripper_roles
        )
        if reason:
            self.phase, self.reason = "fault", reason
            self._finish_home("failed", reason)
            raise FollowError(reason)
        self._finish_home("stopped", "homing stopped; hold requested")

    def _grippers_to_hold(self) -> tuple[str, ...]:
        if self.hardware and self.phase == "homing" and self.home_targets:
            return tuple(f"{side}_follower" for side in SIDES)
        if self.phase == "following" and self.settings.follow_gripper_direct:
            return tuple(f"{side}_follower" for side in SIDES if side in self.joined)
        return ()

    def _hold_after_revoke(
        self, now_ns: int, *, best_effort: bool, gripper_roles: tuple[str, ...]
    ) -> str:
        errors = []
        try:
            self.joint_hold.request(
                self.feedback,
                now_ns,
                best_effort=best_effort,
                send_gripper=self.send,
                gripper_roles=gripper_roles,
            )
        except HoldError as exc:
            errors.append(str(exc))
        self._restore_leaders()
        if self.leader_restore_error:
            errors.append(self.leader_restore_error)
        return "; ".join(errors)

    def disconnect(self) -> None:
        try:
            self.stop()
        except FollowError as exc:
            self.reason = str(exc)
        self.feedback = {role: {} for role in self.settings.roles}
        self.last_rx_ns.clear()
        self.phase = "disconnected"

    def fault(self, reason: str) -> None:
        takeover = self.home_takeover
        if takeover and takeover.report["state"] in ("checking", "verifying"):
            takeover.fail(reason)
        was_following = self.phase == "following"
        session = self.session
        was_moving = was_following or self._home_writes_attempted()
        was_homing = self.phase == "homing"
        gripper_roles = self._grippers_to_hold()
        self._invalidate()
        self.phase = "fault"
        error = ""
        if (was_moving or self.leaders_in_home) and (not self.hardware or self.hold_wired):
            error = self._hold_after_revoke(
                self.clock_ns(),
                best_effort=True,
                gripper_roles=gripper_roles,
            )
            if error and was_homing:
                reason = f"{reason}; {error}"
        self.reason = reason
        if was_following:
            wall_ns = time.time_ns()
            self.last_follow_fault = dict(
                wall_ns=wall_ns,
                session=session,
                reason=reason,
                hold_error=error or None,
            )
            LOG.warning(
                "Piper follow fault wall_ns=%d session=%s: %s%s",
                wall_ns,
                session,
                reason,
                f"; hold error: {error}" if error else "",
            )
        self._finish_home("failed", reason)

    def prepare(self, now_ns: int) -> None:
        if self.leader_restore_error:
            raise FollowError(self.leader_restore_error)
        if self.joint_hold.report["state"] == "requested":
            raise FollowError("wait for stable hold feedback before preparing")
        if self.phase not in ("connected", "not_ready", "fault", "ready"):
            raise FollowError(f"cannot prepare while {self.phase}; stop first")
        self._invalidate()
        self.joint_hold.clear()
        # All prerequisites, including follower status, must arrive after this boundary.
        self.feedback = {role: {} for role in self.settings.roles}
        self.prepare_ns = now_ns
        self.phase = "preparing"
        self.motion_stopped = False
        self.reason = "waiting for fresh follower readiness"

    def _fresh(self, event: Event | None, now_ns: int, *, for_control: bool = False) -> bool:
        budget = self.settings.feedback_timeout_s
        if for_control:
            budget = min(budget, 0.15)
        return event is not None and 0 <= now_ns - event.received_ns <= budget * 1e9

    def _follower_pose(self, side: str, now_ns: int) -> Pose:
        events = self.feedback[f"{side}_follower"]
        status = events.get(STATUS)
        if not self._fresh(status, now_ns, for_control=True):
            raise FollowError(f"{side}: follower status missing/stale")
        assert status is not None
        _, arm, _, _, error = status.values
        if arm != 0 or error != 0:
            raise FollowError(f"{side}: follower reports arm_status={arm}, error=0x{error:04x}")
        for can_id in MOTORS:
            event = events.get(can_id)
            if not self._fresh(event, now_ns, for_control=True):
                raise FollowError(f"{side}: motor {can_id - 0x260} status missing/stale")
            assert event is not None
            if event.values[0] != 0x40:
                raise FollowError(f"{side}: motor {can_id - 0x260} disabled/faulted")
        for can_id in STATE_IDS:
            if not self._fresh(events.get(can_id), now_ns, for_control=True):
                raise FollowError(f"{side}: follower joint/gripper feedback missing/stale")
        gripper = events[GRIP_STATE]
        if gripper.values[2] != 0:
            raise FollowError(f"{side}: unsupported gripper feedback mode; width units unverified")
        if gripper.values[1] != 0x40:
            raise FollowError(f"{side}: gripper disabled/faulted")
        stamps = tuple(events[cid].received_ns for cid in STATE_IDS)
        if max(stamps[:3]) - min(stamps[:3]) > PAIR_SKEW_NS:
            raise FollowError(
                f"{side}: follower joint feedback skew exceeds {PAIR_SKEW_NS // 1_000_000} ms"
            )
        return Pose(
            (*(v for cid in JOINT_STATES for v in events[cid].values), gripper.values[0]), stamps
        )

    def _follower_poses(self, now_ns: int) -> dict[str, Pose]:
        # Validate both sets of feedback before reporting unmet follow prerequisites.
        poses = {side: self._follower_pose(side, now_ns) for side in SIDES}
        mismatches = []
        for side, pose in poses.items():
            status = self.feedback[f"{side}_follower"][STATUS]
            ctrl, _, move, teach, _ = status.values
            if ctrl != 1 or move != 1 or teach not in (0, 2):
                mismatches.append(
                    f"{side}: {status_detail(status)}; require CAN/MOVE_J with teaching inactive"
                )
            if ctrl == 1 and move == 1 and teach in (0, 2):
                # Feedback past a limit is used at the limit; it is not a fault.
                joints = follower_command_joints(pose.values[:6], self.settings)
                pose = replace(pose, values=(*joints, pose.values[-1]))
                poses[side] = pose
            try:
                check_position(pose.values, self.settings)
            except ValueError as exc:
                mismatches.append(f"{side}: {exc}")
        if mismatches:
            raise FollowersNotReady("followers not ready; " + "; ".join(mismatches))
        return poses

    def start(self, now_ns: int, *, source: str = "leader") -> None:
        """Authorize following. ``source`` is "leader" or "command" (an external policy)."""
        if source not in ("leader", "command"):
            raise FollowError(f"unknown follow source: {source}")
        if source == "leader" and self.settings.followers_only:
            raise FollowError(
                "followers-only station: no leader arms to follow; use policy control"
            )
        if self.motion_stopped:
            raise FollowError("global stop is latched; prepare explicitly before starting")
        if self.phase != "ready":
            detail = f": {self.reason}" if self.reason else ""
            raise FollowError(f"cannot start while {self.phase}{detail}")
        if self.hardware and not self.settings.hardware_follow_enabled:
            raise FollowError("hardware TX disabled in settings; telemetry is read-only")
        if self.hardware and not (self.settings.hardware_hold_enabled and self.hold_wired):
            raise FollowError("hardware follow requires the follower stop-and-hold backend")
        if self.send is None:
            raise FollowError("position writer is unavailable")
        self._follower_poses(now_ns)
        self.session = uuid.uuid4().hex
        self.phase = "following"
        self.source_kind = source
        if source == "command":
            self.sources = {side: CommandInput(self.settings) for side in SIDES}
        label = "leader input" if source == "leader" else "policy command"
        self.reason = f"armed; waiting for aligned {label}"
        self.last_step_ns = now_ns

    def command(self, side: str, qpos, received_ns: int, now_ns: int) -> None:
        """One policy target for one follower. Ignored outside a command session."""
        if self.phase != "following" or self.source_kind != "command" or side not in SIDES:
            return
        if not 0 <= now_ns - received_ns <= self.settings.source_max_age_s * 1e9:
            return  # A queued command cannot authorize motion.
        try:
            self.sources[side].command(qpos, received_ns)
        except (TypeError, ValueError) as exc:
            self.fault(f"{side}: {exc}")

    def _write(
        self,
        side: str,
        events: tuple[Event, ...],
        check_ns: int,
        now_ns: int,
        *,
        skip_expired: bool = False,
        target_deadline_ns: int | None = None,
    ) -> list[int]:
        if self.send is None:
            raise FollowError("position writer is unavailable")
        deadline_ns = check_ns + round(self.settings.source_max_age_s * 1e9)
        if target_deadline_ns is not None:
            deadline_ns = min(deadline_ns, target_deadline_ns)
        stamps = []
        for event in events:
            now_ns = max(now_ns, self.clock_ns())
            self._follower_poses(now_ns)
            now_ns = max(now_ns, self.clock_ns())
            if skip_expired and not stamps and check_ns <= now_ns:
                # Leave at least one CAN write timeout for the whole batch to start.
                if deadline_ns - now_ns <= round(self.settings.send_timeout_s * 1e9):
                    return []
            try:
                if not check_ns <= now_ns < deadline_ns:
                    raise PositionBatchExpired("write authorization expired before CAN send")
                at = self.send(
                    f"{side}_follower",
                    replace(event, received_ns=check_ns, tx_deadline_ns=target_deadline_ns),
                )
            except PositionBatchExpired as exc:
                if skip_expired and not stamps and check_ns <= now_ns:
                    return []  # No frame was attempted, so a fresh batch may be built next tick.
                raise FollowError(
                    f"{side}: position batch expired after {len(stamps)}/{len(events)} frames; no retry"
                ) from exc
            if type(at) is not int or at < now_ns or (stamps and at < stamps[-1]):
                raise FollowError("backend did not provide a valid write timestamp")
            stamps.append(at)
        return stamps

    def observe(self, role: str, event: Event, now_ns: int) -> None:
        if role not in self.settings.roles or self.phase == "disconnected":
            return
        if event.received_ns < 0 or event.received_ns > now_ns:
            self.fault(f"{role}: invalid receive time")
            return
        self.last_rx_ns[role] = max(event.received_ns, self.last_rx_ns.get(role, 0))
        if (
            self.phase in ("preparing", "ready", "homing", "following")
            and event.received_ns < self.prepare_ns
        ):
            return  # Kernel-queued packets from before PREPARE cannot authorize a new session.
        can_id = event.can_id
        if can_id in (STATUS, *MOTORS, *STATE_IDS):
            previous = self.feedback[role].get(can_id)
            if previous is None or previous.received_ns <= event.received_ns:
                self.feedback[role][can_id] = event
        if role.endswith("_leader") and can_id in CONTROL:
            side = role.split("_")[0]
            if self.source_kind == "command":
                pass  # A policy session never reads the leaders.
            elif self.phase in ("preparing", "ready", "following"):
                if now_ns - event.received_ns > self.settings.source_max_age_s * 1e9:
                    return  # Queued input cannot authorize a new position batch.
                try:
                    if can_id == MODE and not valid_mode(event):
                        raise ValueError("invalid leader mode")
                    self.sources[side].observe(event)
                except ValueError as exc:
                    self.fault(f"{side}: {exc}")
            elif self.hardware and can_id in JOINT_TARGETS:
                # Reuse the ordered six-joint cycle reader without authorizing motion.
                self.sources[side].observe(event)

    def tick(self, now_ns: int) -> None:
        self.joint_hold.tick(self.feedback, now_ns)
        if self.joint_hold.report["state"] == "failed" and self.phase not in (
            "fault",
            "disconnected",
        ):
            self.phase = "fault"
            self.reason = "joint hold not confirmed; inspect hold result"
        if self.phase == "homing":
            try:
                if now_ns - self.prepare_ns > HOME_TIMEOUT_NS:
                    raise FollowError(
                        f"home timed out; {self._home_pending(now_ns) or self.reason}"
                    )
                try:
                    if (
                        self.hardware
                        and not self.home_targets
                        and not self._prepare_home_followers(now_ns)
                    ):
                        return
                    poses = self._follower_poses(now_ns)
                except FollowersNotReady:
                    raise
                except FollowError as exc:
                    if (
                        not self._home_writes_attempted()
                        and now_ns - self.prepare_ns <= self.settings.prepare_timeout_s * 1e9
                    ):
                        self.reason = str(exc)
                        return  # Fresh feedback can arrive over multiple polls.
                    raise
                self._home_step(poses, now_ns)
            except Exception as exc:
                self.fault(f"homing stopped: {exc}")
            return
        if self.phase not in ("preparing", "ready", "following"):
            return
        timed_out = now_ns - self.prepare_ns > self.settings.prepare_timeout_s * 1e9
        try:
            poses = self._follower_poses(now_ns)
        except FollowersNotReady as exc:
            if self.phase == "following":
                self.fault(f"position follow stopped: {exc}")
            elif self.phase == "ready" or timed_out:
                self._invalidate()
                self.phase, self.reason = "not_ready", str(exc)
            else:
                self.reason = str(exc)
        except FollowError as exc:
            self.reason = str(exc)
            if self.phase == "following" or timed_out:
                self.fault(str(exc))
            elif self.phase == "ready":
                self.phase = "preparing"
        else:
            if self.phase == "following":
                try:
                    self._follow_step(poses, now_ns)
                except Exception as exc:
                    self.fault(f"position follow stopped: {exc}")
            else:
                self.phase = "ready"
                self.reason = ""

    def _sample(self, events: dict[int, Event], ids: tuple[int, ...], now_ns: int) -> dict | None:
        if GRIP_STATE in ids and (GRIP_STATE not in events or events[GRIP_STATE].values[2] != 0):
            return None  # V3 angle/unknown gripper modes cannot be published as meters.
        value = qpos(events, ids)
        if value is None:
            return None
        if any(not self._fresh(events.get(i), now_ns) for i in ids):
            return None
        return dict(
            qpos=value,
            source_ns=max(events[i].received_ns for i in ids),
            component_ns=[events[i].received_ns for i in ids],
        )

    def snapshot(self, now_ns: int) -> dict:
        states = {
            role: self._sample(events, STATE_IDS, now_ns) for role, events in self.feedback.items()
        }
        targets: dict[str, dict | None] = dict.fromkeys(SIDES)
        if self.phase == "following":
            for side in SIDES:
                sample = self.accepted[side]
                if (
                    sample
                    and 0 <= now_ns - min(sample["source_component_ns"][:3]) < self._target_age_ns()
                ):
                    targets[side] = sample
        return dict(
            phase=self.phase,
            reason=self.reason,
            last_follow_fault=self.last_follow_fault,
            motion_stopped=self.motion_stopped,
            source=self.source_kind,
            command_clipped={
                side: source.clipped
                for side, source in self.sources.items()
                if isinstance(source, CommandInput)
            },
            session=self.session,
            states=states,
            targets=targets,
            teaching_holds=dict(self.teaching_holds.samples),
            monotonic_ns=now_ns,
            accepted_sequence=dict(self.accepted_sequence),
            active_sides=sorted(self.active),
            feedback_status={
                role: dict(
                    status=list(events[STATUS].values) if STATUS in events else None,
                    status_received_ns=events[STATUS].received_ns if STATUS in events else None,
                    motor_codes={
                        str(i - 0x260): events[i].values[0] if i in events else None for i in MOTORS
                    },
                )
                for role, events in self.feedback.items()
            },
            devices={role: self._device_feedback(role, now_ns) for role in self.settings.roles},
            hold=self.joint_hold.snapshot(),
            home=deepcopy(self.home),
        )

    def _device_feedback(self, role: str, now_ns: int) -> dict:
        events = self.feedback.get(role, {})
        received = self.last_rx_ns.get(role)
        age = (now_ns - received) / 1e9 if received is not None else None
        status = events.get(STATUS)
        values = status.values if status is not None and self._fresh(status, now_ns) else None
        codes = [events.get(cid) for cid in MOTORS]
        enabled = [
            bool(event.values[0] & 0x40)
            if event is not None and self._fresh(event, now_ns)
            else None
            for event in codes
        ]
        return dict(
            feedback=(
                "waiting"
                if age is None
                else "fresh"
                if age <= self.settings.feedback_timeout_s
                else "stale"
            ),
            feedback_age_s=age,
            mode=CONTROL_MODE_NAMES.get(values[0], str(values[0])) if values else None,
            teach_status=TEACH_STATUS_NAMES.get(values[3], str(values[3])) if values else None,
            status_code=values[1] if values else None,
            fault_code=values[4] if values else None,
            motors_enabled=enabled,
        )
