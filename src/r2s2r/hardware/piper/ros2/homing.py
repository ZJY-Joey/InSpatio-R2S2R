# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""HOME ALL: take both followers to CAN/MOVE_J, ramp all four arms home, verify.

Mixed into FollowController; every method reads and writes the controller's
state (feedback, home_targets, leaders_in_home, ...). The controller's tick()
calls _prepare_home_followers and _home_step while the phase is "homing".
"""

from __future__ import annotations

from .config import ROLES, SIDES
from .errors import STATE_IDS, FollowError, FollowersNotReady
from .position import (
    FOLLOWER_HOME_TOLERANCE_MDEG,
    PAIR_SKEW_NS,
    STEP_NS,
    TRACKING_LIMIT_MDEG,
    Pose,
    check_position,
    position_frames,
    position_mode,
    step_towards,
)
from .protocol import GRIP_STATE, JOINT_STATES, MOTORS, STATUS, Event
from .takeover import Takeover, TakeoverSample

LEADER_ROLES = tuple(f"{side}_leader" for side in SIDES)
HOME_TIMEOUT_NS = 40_000_000_000
HOME_STABLE_NS = 500_000_000
LEADER_HOME_DWELL_NS = 8_000_000_000


class HomingMixin:
    def _home_writes_attempted(self) -> bool:
        return bool(
            self.home_targets or (self.home_takeover and self.home_takeover.write_attempted)
        )

    def _takeover_samples(self, job: Takeover, now_ns: int) -> dict[str, TakeoverSample]:
        samples = {}
        for side in SIDES:
            pose = self._follower_pose(side, now_ns)
            events = self.feedback[f"{side}_follower"]
            oldest = min(events[i].received_ns for i in (STATUS, *MOTORS, *STATE_IDS))
            if oldest < job.start_ns:
                raise FollowError(f"{side}: waiting for feedback from this takeover check")
            samples[side] = TakeoverSample(pose, events[STATUS], oldest)
        return samples

    def _prepare_home_followers(self, now_ns: int) -> bool:
        job = self.home_takeover
        if job is None:
            try:
                self._follower_poses(now_ns)
            except FollowersNotReady:
                job = self.home_takeover = Takeover(
                    self.settings, self.prepare_ns, self.send, self.clock_ns
                )
                assert self.home is not None
                self.home["takeover"] = job.report
            else:
                return True
        if job.report["state"] in ("confirmed", "already_ready"):
            return True
        timed_out = now_ns - self.prepare_ns > self.settings.prepare_timeout_s * 1e9
        try:
            samples = self._takeover_samples(job, now_ns)
        except FollowError:
            if not job.write_attempted and not timed_out:
                job.baseline.clear()
                return False
            raise
        job.step(samples, now_ns)
        if job.report["state"] in ("confirmed", "already_ready"):
            return True
        if not job.write_attempted and timed_out:
            raise FollowError("followers did not settle before switching to CAN/MOVE_J")
        self.reason = (
            "waiting for both followers to confirm CAN/MOVE_J"
            if job.write_attempted
            else "checking both followers before switching to CAN/MOVE_J"
        )
        return False

    def home_all(self, now_ns: int) -> None:
        if self.settings.followers_only:
            raise FollowError("followers-only station: HOME ALL needs the leader arms")
        if self.motion_stopped:
            raise FollowError("global stop is latched; prepare explicitly before homing")
        if self.send is None or (
            self.hardware
            and not (
                self.settings.hardware_home_enabled and self.hold_wired and self.send_leader_home
            )
        ):
            raise FollowError("hardware four-arm homing is not enabled for this station")
        if self.joint_hold.report["state"] in ("requested", "failed"):
            raise FollowError("joint hold is not confirmed; prepare before retrying after a fault")
        check_position(self.home_goal, self.settings)
        self.prepare(now_ns)
        self.phase = "homing"
        self.home = dict(id=now_ns, state="homing")
        self.reason = "waiting for fresh follower feedback before moving to home"
        self.last_step_ns = now_ns

    def _finish_home(self, state: str, reason: str, **details) -> None:
        if self.home is not None and self.home["state"] == "homing":
            takeover = self.home.get("takeover")
            if state == "stopped" and takeover and takeover["state"] in ("checking", "verifying"):
                takeover.update(state="stopped", reason=reason)
            self.home = dict(self.home, state=state, reason=reason, **details)

    def _restore_leaders(self) -> dict[str, int]:
        if not self.leaders_in_home:
            return {}
        assert self.send_leader_home is not None
        restored_ns = {}
        errors = []
        for role in sorted(self.leaders_in_home):
            try:
                issued_ns = self.clock_ns()
                accepted_ns = self.send_leader_home(role, restore=True)
                if type(accepted_ns) is not int or accepted_ns < issued_ns:
                    raise FollowError("backend did not acknowledge the restore write")
                restored_ns[role] = accepted_ns
            except Exception as exc:
                errors.append(f"{role}: teaching mode restore not confirmed: {exc}")
                self.leaders_unrestored.add(role)
        self.leaders_in_home.clear()
        if errors:
            self.leader_restore_error = "; ".join(errors) + "; press STOP to retry"
        return restored_ns

    def _advance_leader_home(self, now_ns: int) -> bool:
        if self.leaders_in_home:
            last_request_ns = max(self.home_sent_ns[role] for role in self.leaders_in_home)
            if now_ns - last_request_ns < LEADER_HOME_DWELL_NS:
                return False
            self.leader_restored_ns = self._restore_leaders()
            if self.leader_restore_error:
                raise FollowError(self.leader_restore_error)
        for role, restored_ns in self.leader_restored_ns.items():
            reading = self._home_feedback(role, now_ns, after_ns=restored_ns)
            if reading != "no_fresh_position_feedback":
                self.leader_home_feedback[role] = reading
        return True

    def _home_step(self, poses: dict[str, Pose], now_ns: int) -> None:
        elapsed = now_ns - self.last_step_ns
        if elapsed < STEP_NS:
            return
        self.last_step_ns = now_ns
        if not self.home_targets:
            for side, pose in poses.items():
                self.home_targets[side] = pose.values
                # The arm retains its mode speed across controller restarts.
                frames = (*position_frames(pose), position_mode(now_ns))
                self.home_sent_ns[f"{side}_follower"] = self._write(
                    side, frames, min(pose.stamps), now_ns
                )[-1]
            if self.hardware:
                assert self.send_leader_home is not None
                for side in SIDES:
                    role = f"{side}_leader"
                    # Cleanup must include a write whose delivery is uncertain.
                    self.leaders_in_home.add(role)
                    issued_ns = self.clock_ns()
                    accepted_ns = self.send_leader_home(role, restore=False)
                    if type(accepted_ns) is not int or accepted_ns < issued_ns:
                        raise FollowError(f"{role}: backend did not acknowledge the home write")
                    self.home_sent_ns[role] = accepted_ns
        else:
            for side, pose in poses.items():
                previous = self.home_targets[side]
                if (
                    max(abs(a - b) for a, b in zip(previous[:6], pose.values[:6], strict=True))
                    > TRACKING_LIMIT_MDEG
                ):
                    raise FollowError(f"{side}: homing tracking error exceeds 10 degrees")
                target = step_towards(previous, self.home_goal, elapsed, joint_speed_rad_s=0.15)
                if target != previous:
                    self.home_sent_ns[f"{side}_follower"] = self._write(
                        side, position_frames(Pose(target, pose.stamps)), min(pose.stamps), now_ns
                    )[-1]
                    self.home_targets[side] = target
        leader_home_finished = not self.hardware or self._advance_leader_home(
            max(now_ns, self.clock_ns())
        )
        if any(values != self.home_goal for values in self.home_targets.values()):
            self.reason = "sending home targets"
            return
        pending = self._home_pending(now_ns)
        if pending or not leader_home_finished:
            self.home_stable_since = None
            self.reason = (
                f"waiting for home feedback: {pending}"
                if pending
                else "waiting for the leader firmware homing interval"
            )
            return
        if self.home_stable_since is None:
            self.home_stable_since = now_ns
        if now_ns - self.home_stable_since < HOME_STABLE_NS:
            self.reason = "verifying stable home feedback"
            return
        if self.hardware:
            leaders = {
                role: self.leader_home_feedback.get(role, "no_fresh_position_feedback")
                for role in LEADER_ROLES
            }
            if off_home := [
                role
                for role, reading in leaders.items()
                if reading == "joint_outside_home_tolerance"
            ]:
                raise FollowError(f"leader joints outside home tolerance: {', '.join(off_home)}")
            unmeasured = [role for role, reading in leaders.items() if reading != "at_home"]
            if unmeasured:
                self.reason = (
                    "home cycle completed; both followers verified at home; "
                    f"no leader position reading: {', '.join(unmeasured)}; following is off"
                )
                self._finish_home("completed", self.reason, leader_feedback=leaders)
            else:
                self.reason = "home confirmed for all four arms; following is off"
                self._finish_home("confirmed", self.reason, leader_feedback=leaders)
        else:
            self.reason = "home confirmed for all four simulated arms; following is off"
            self._finish_home("confirmed", self.reason)
        self._invalidate()
        self.phase = "connected"

    def _home_pending(self, now_ns: int) -> str:
        pending = []
        for role in ROLES:
            if role.endswith("_leader") and self.hardware:
                continue
            after_ns = self.home_sent_ns.get(role, self.prepare_ns)
            status = self._home_feedback(role, now_ns, after_ns=after_ns)
            if status != "at_home":
                pending.append(f"{role}: {status}")
        return "; ".join(pending)

    def _home_feedback(self, role: str, now_ns: int, *, after_ns: int = -1) -> str:
        events = self.feedback[role]
        leader = role.endswith("_leader")
        # A real leader can report its joints in the teaching stream. The handle
        # is human-operated and has no firmware home target.
        real_leader = leader and self.hardware
        joints = tuple(events.get(cid) for cid in JOINT_STATES)
        if not self._home_joints_fresh(joints, now_ns, after_ns):
            if not real_leader:
                return "no_fresh_position_feedback"
            teaching_cycle = self.sources[role.split("_")[0]].joints
            if not self._home_joints_fresh(teaching_cycle, now_ns, after_ns):
                return "no_fresh_position_feedback"
            joints = teaching_cycle
        joint_tol = 1_000 if leader else FOLLOWER_HOME_TOLERANCE_MDEG
        if any(abs(v) >= joint_tol for event in joints if event is not None for v in event.values):
            return "joint_outside_home_tolerance"
        if not real_leader:
            grip = events.get(GRIP_STATE)
            if (
                grip is None
                or not self._fresh(grip, now_ns, for_control=True)
                or grip.received_ns <= after_ns
                or grip.values[2] != 0
            ):
                return "no_fresh_position_feedback"
            grip_tol = 2_000 if leader else 1_000
            if abs(grip.values[0] - self.home_goal[-1]) >= grip_tol:
                return "gripper_outside_home_tolerance"
        return "at_home"

    def _home_joints_fresh(
        self, joints: tuple[Event | None, ...], now_ns: int, after_ns: int
    ) -> bool:
        stamps = [
            event.received_ns
            for event in joints
            if event is not None and self._fresh(event, now_ns, for_control=True)
        ]
        return (
            len(stamps) == len(JOINT_STATES)
            and min(stamps) > after_ns
            and max(stamps) - min(stamps) <= PAIR_SKEW_NS
        )

    def check_home(self, now_ns: int) -> dict[str, str]:
        if self.phase == "disconnected":
            raise FollowError("cannot check home while disconnected")
        return {role: self._home_feedback(role, now_ns) for role in self.settings.roles}
