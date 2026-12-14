# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""The follow step: turn the newest leader or policy target into a bounded CAN batch.

Mixed into FollowController; tick() calls _follow_step every control period
while the phase is "following". Both sources (LeaderInput, CommandInput) go
through the same limit, speed and tracking checks.
"""

from __future__ import annotations

from dataclasses import replace

from .config import SIDES
from .errors import FollowError
from .position import (
    LIMIT_TOLERANCE_MDEG,
    TRACKING_LIMIT_MDEG,
    Pose,
    check_position,
    follower_command_joints,
    position_frames,
    position_mode,
    step_towards,
)


class FollowingMixin:
    def _target_age_ns(self) -> int:
        """How long an active side keeps moving toward its last complete target.

        A leader target is a sample of a moving hand and expires quickly. A policy
        target is a setpoint: InSpatio's sync strategy sends it once and waits for the
        arm to arrive, so it stays valid until the pause threshold.
        """
        if self.source_kind == "command":
            return round(self.settings.leader_pause_s * 1e9)
        return self.settings.follow_target_age_ns

    def _within_limits(self, pose: Pose | None) -> tuple[Pose | None, list[int]]:
        """A source reading at the joint limits, and the joints it was well past."""
        if pose is None:
            return None, []
        joints = follower_command_joints(pose.values[:6], self.settings)
        past = [
            i
            for i, (raw, used) in enumerate(zip(pose.values[:6], joints, strict=True), 1)
            if abs(raw - used) > LIMIT_TOLERANCE_MDEG
        ]
        return replace(pose, values=(*joints, pose.values[6])), past

    def _follow_step(self, poses: dict[str, Pose], now_ns: int) -> None:
        elapsed = now_ns - self.last_step_ns
        if elapsed < self.settings.follow_command_period_ns:
            return
        self.last_step_ns = now_ns
        self.teaching_holds.samples.clear()
        teaching = self.source_kind == "leader"
        notes = []
        # Why a side's accepted target is not what the operator asked for (label origin).
        saturated: dict[str, str] = {}
        sources = {}
        for side in SIDES:
            sources[side], past = self._within_limits(self.sources[side].pose(now_ns))
            if past:
                saturated[side] = "saturated_limit"
                joints = ", ".join(map(str, past))
                notes.append(f"{side}: leader joint {joints} past the limit; follower waits there")
        fresh_ns = round(self.settings.source_max_age_s * 1e9)
        target_age_ns = self._target_age_ns()
        for side in SIDES:
            if (
                side in self.active
                and max(
                    abs(a - b)
                    for a, b in zip(self.last_pose[side][:6], poses[side].values[:6], strict=True)
                )
                > TRACKING_LIMIT_MDEG
            ):
                if not teaching:  # A policy pushing against something must stop.
                    raise FollowError(f"{side}: follower tracking error exceeds 10 degrees")
                # Teaching: the operator sees the arm and brings the leader back.
                saturated[side] = "saturated_tracking"
                notes.append(f"{side}: follower is more than 10 degrees from its target")
        for side, measured in poses.items():
            source = sources[side]
            if source is None or not source.recent(now_ns, self.settings.leader_pause_s * 1e9):
                paused_at = None
                if side in self.active:
                    self.accepted[side] = {}
                    if not self._write(
                        side,
                        position_frames(measured, joints_only=True),
                        min(measured.stamps[:3]),
                        now_ns,
                        skip_expired=True,
                    ):
                        notes.append(f"{side}: waiting for fresh follower pose to hold")
                        continue
                    self.active.remove(side)
                    paused_at = (*measured.values[:6], self.last_pose[side][-1])
                if teaching:
                    self.teaching_holds.idle(
                        side, measured, now_ns, paused_at=paused_at, max_age_ns=fresh_ns
                    )
                notes.append(
                    f"{side}: waiting for fresh "
                    f"{'leader' if self.source_kind == 'leader' else 'policy command'}"
                )
                continue
            age_ns = target_age_ns if side in self.active else fresh_ns
            if not source.recent(now_ns, age_ns):
                self.accepted[side] = {}
                if teaching and side in self.active and side in self.teaching_holds.commanded:
                    self.teaching_holds.put(side, "retained_goal", self.last_pose[side], now_ns)
                elif teaching:
                    self.teaching_holds.idle(side, measured, now_ns, max_age_ns=fresh_ns)
                notes.append(f"{side}: no fresh joint cycle")
                continue
            distance = max(
                abs(a - b) for a, b in zip(measured.values[:6], source.values[:6], strict=True)
            )
            if (
                side not in self.joined
                and distance > self.settings.initial_pose_threshold_deg * 1000
            ):
                notes.append(f"{side}: initial joint mismatch exceeds pose gate")
                continue
            if side not in self.active:
                rejoining = side in self.joined
                feedback_stamps = measured.stamps[:3] if rejoining else measured.stamps
                if now_ns - min(feedback_stamps) > self.settings.source_max_age_s * 1e9:
                    notes.append(f"{side}: awaiting fresh follower pose")
                    continue
                check_ns = min(*feedback_stamps, *source.stamps[:3])
                frames = position_frames(measured, joints_only=rejoining or self.hardware)
                if not rejoining:
                    frames += (
                        position_mode(
                            check_ns,
                            self.settings.follow_motor_speed_pct,
                            high_follow=self.settings.follow_high_follow,
                        ),
                    )
                if not self._write(side, frames, check_ns, now_ns, skip_expired=True):
                    notes.append(f"{side}: staging expired before send; waiting for fresh input")
                    continue
                self.active.add(side)
                self.joined.add(side)
                # Resume at measured joints and keep the already accepted grip goal.
                grip = self.last_pose[side][-1] if rejoining else measured.values[-1]
                self.last_pose[side] = (*measured.values[:6], grip)
                if teaching:
                    self.teaching_holds.idle(side, measured, now_ns, max_age_ns=fresh_ns)
                continue  # Staging is not a new leader action.
            previous = self.last_pose[side]
            values = step_towards(
                previous,
                source.values,
                elapsed,
                joint_speed_rad_s=(
                    self.settings.follow_joint_speed_rad_s
                    if self.source_kind == "leader"
                    else self.settings.command_joint_speed_rad_s
                ),
                direct_gripper=self.settings.follow_gripper_direct,
            )
            target = Pose(values, source.stamps)
            check_position(target.values, self.settings)
            # Recompute each bounded command while the last complete cycle is still usable.
            # The TX deadline never extends the original source's configured lifetime.
            stamps = self._write(
                side,
                position_frames(target),
                now_ns,
                now_ns,
                skip_expired=True,
                target_deadline_ns=min(source.stamps[:3]) + target_age_ns,
            )
            if not stamps:
                self.accepted[side] = {}
                notes.append(f"{side}: position batch expired before send; waiting for fresh input")
                continue
            self.last_pose[side] = target.values
            if teaching:
                self.teaching_holds.commanded.add(side)
            self.accepted_sequence[side] += 1
            self.accepted[side] = dict(
                qpos=target.qpos(),
                source_ns=stamps[-1],
                component_ns=stamps,
                source_component_ns=list(source.stamps),
                session=self.session,
                sequence=self.accepted_sequence[side],
                semantics="accepted_position_batch",
                **({"origin": saturated[side]} if side in saturated else {}),
            )
        self.reason = "; ".join(notes)
