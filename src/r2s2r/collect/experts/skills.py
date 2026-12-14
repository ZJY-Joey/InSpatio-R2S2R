"""Task-independent motion primitives. Experts chain them; every primitive calls ctx.step to advance
the simulation.

Skills keeps "the 14 targets currently sent"; each primitive changes only its own part, so one arm
stays still while the other moves.
No collision checks in this version: paths are joint-space or straight-line TCP interpolations, and
the waypoints the expert chooses make them safe.

Two kinds of arm motion:
- move_joints, move_line: one segment at a time, each starting and ending at rest;
- line_segment, joint_segment only plan path segments, which run_motion joins into one continuous
  motion: no stop between segments,
  only at the start and end of the whole motion (see experts/motion.py). Straight segments close to an
  object stay straight outside the blending window and end exactly.
Two kinds of gripper control: grip / open_gripper send fully closed / fully open at once and go on by
contact force; set_gripper and close_until_contact are the older constant-speed form.

Also a continuous-motion set used by the reference scripted expert: stop-free multi-waypoint motion
with PCHIP + S-curves (follow, follow_phases), which can adjust the gripper on the way and calls a
live safety monitor.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .context import ExpertContext, ExpertFailure
from .motion import Segment, blend, joint_path, path_speed
from .planning.kinematics import ArmKinematics, IKError
from .planning.trajectory import plan_cartesian_segment, smooth_joint_trajectory

JOINT_SPEED_RAD_S = 0.9  # default speed of free moves (kept for the older primitives)
TCP_SPEED_M_S = 0.12
TCP_TURN_RAD_S = 0.8
GRIPPER_SPEED_M_S = 0.06
MIN_MOVE_S = 0.3
MAX_JOINT_JUMP_RAD = 0.35  # largest joint change between neighbouring waypoints of a straight move;
# more means the path crossed a configuration branch
RAMP_S = 0.3  # acceleration and deceleration time of each segment of a continuous motion;
# neighbouring segments overlap them
LINE_STEP_M = 0.005  # IK is solved every this many metres along a straight segment
LINE_STEP_RAD = 0.05
CONTACT_FORCE_N = 1.0  # closing: both fingers feel at least this force -> grasped
FREE_FORCE_N = 0.5  # opening: both fingers feel less than this -> released
# Before closing or opening, every measured joint is within this of its target (a few millimetres at
# the TCP)
SETTLE_TOLERANCE_RAD = 0.01
SETTLE_TIMEOUT_S = 1.5


def smooth(u: np.ndarray) -> np.ndarray:
    """Minimum-jerk progress from 0 to 1: zero velocity and acceleration at both ends."""
    return u**3 * (10 - 15 * u + 6 * u**2)


class Skills:
    def __init__(self, ctx: ExpertContext):
        self.ctx = ctx
        self.robot = ctx.robot
        self.kinematics = {side: ArmKinematics(arm) for side, arm in ctx.robot.arms.items()}
        self.command = np.asarray(
            ctx.obs().qpos, dtype=np.float64
        ).copy()  # start from the measured state

    # -- queries --

    def arm_command(self, side: str) -> np.ndarray:
        return self.command[self.robot.arm_slice(side)].copy()

    def commanded_tcp(self, side: str) -> np.ndarray:
        """TCP pose of the joint targets currently sent."""
        return self.kinematics[side].tcp_pose(self.arm_command(side))

    def opening(self, side: str) -> float:
        """Measured gripper opening."""
        return float(self.ctx.obs().qpos[self.robot.gripper_index(side)])

    def solve(self, side: str, pose: np.ndarray, seed=None, **options) -> np.ndarray:
        """IK; raises ExpertFailure without a solution. `seed` defaults to the joint targets sent."""
        try:
            return self.kinematics[side].solve(
                pose, self.arm_command(side) if seed is None else seed, **options
            )
        except IKError as error:
            raise ExpertFailure(f"{side} arm: {error}") from error

    # -- primitives --

    def _rows(self, seconds: float) -> int:
        return max(1, int(np.ceil(seconds / self.ctx.control_dt - 1e-9)))

    def hold(self, seconds: float, phase: str) -> None:
        for _ in range(self._rows(seconds)):
            self.ctx.step(self.command, phase)

    def move_joints(self, side: str, q6, phase: str, speed: float = JOINT_SPEED_RAD_S) -> None:
        """Move smoothly to q6 in joint space."""
        start, goal = self.arm_command(side), np.asarray(q6, float)
        rows = self._rows(max(MIN_MOVE_S, 1.875 * np.abs(goal - start).max() / speed))
        for progress in smooth(np.arange(1, rows + 1) / rows):
            self.command[self.robot.arm_slice(side)] = start + (goal - start) * progress
            self.ctx.step(self.command, phase)

    def move_waypoints_smooth(
        self,
        side: str,
        waypoints: np.ndarray,
        phase: str,
        *,
        max_vel: float = 1.55,
        max_acc: float = 4.2,
        gripper_goal_m: float | None = None,
        on_step: Callable[[int], None] | None = None,
    ) -> None:
        """Execute a single segment or multi-waypoint joint motion through PCHIP + C2 S-curves,
        optionally adjusting the gripper opening smoothly at the same time."""
        start = self.arm_command(side)
        wps = np.asarray(waypoints, dtype=np.float64)
        if wps.ndim == 1:
            wps = wps.reshape(1, -1)
        full_wps = np.vstack([start.reshape(1, -1), wps])
        traj = smooth_joint_trajectory(
            full_wps, self.ctx.control_dt, max_vel_rad_s=max_vel, max_acc_rad_s2=max_acc
        )
        if len(traj) == 0:
            return
        self.follow(side, traj, phase, gripper_goal_m=gripper_goal_m, on_step=on_step)

    def move_tcp(self, side: str, pose, phase: str, seed=None) -> None:
        """Solve IK for the target and move there in joint space. The TCP path is not straight."""
        self.move_joints(side, self.solve(side, pose, seed), phase)

    def plan_line(
        self,
        side: str,
        pose,
        start_q=None,
        speed: float = TCP_SPEED_M_S,
        *,
        rot_speed: float = TCP_TURN_RAD_S,
        max_joint_vel: float = 1.65,
        profile: str = "s_curve",
    ) -> np.ndarray:
        """Joint targets per row that move the TCP straight to `pose` (orientation by spherical
        interpolation); plans only, does not execute."""
        q0 = self.arm_command(side) if start_q is None else np.asarray(start_q, float)
        return plan_cartesian_segment(
            self.kinematics[side],
            q0,
            pose,
            self.ctx.control_dt,
            lin_speed=speed,
            rot_speed=rot_speed,
            max_joint_vel=max_joint_vel,
            profile=profile,
        )

    def follow(
        self,
        side: str,
        path: np.ndarray,
        phase: str,
        *,
        gripper_goal_m: float | None = None,
        on_step: Callable[[int], None] | None = None,
    ) -> None:
        """Execute a joint trajectory row by row; optionally blend the gripper linearly on the way and
        call the safety monitor every step."""
        n = len(path)
        if n == 0:
            return
        arm_sl = self.robot.arm_slice(side)
        gi = self.robot.gripper_index(side)
        g_start = float(self.command[gi])
        g_goal = (
            float(np.clip(gripper_goal_m, 0.0, self.robot.gripper_max_opening_m))
            if gripper_goal_m is not None
            else None
        )
        for i, q in enumerate(path):
            self.command[arm_sl] = q
            if g_goal is not None:
                frac = (i + 1) / n
                self.command[gi] = g_start + (g_goal - g_start) * frac
            self.ctx.step(self.command, phase)
            if on_step is not None:
                on_step(i)

    def follow_phases(
        self,
        side: str,
        path: np.ndarray,
        phases: list[str],
        *,
        gripper_path: np.ndarray | None = None,
        on_step: Callable[[int], None] | None = None,
    ) -> None:
        """Execute several continuous trajectory segments row by row: every frame may carry its own
        phase label and gripper target, and the safety monitor is called every step."""
        n = len(path)
        if n == 0:
            return
        arm_sl = self.robot.arm_slice(side)
        gi = self.robot.gripper_index(side)
        max_open = self.robot.gripper_max_opening_m
        for i, q in enumerate(path):
            self.command[arm_sl] = q
            if gripper_path is not None:
                self.command[gi] = float(np.clip(gripper_path[i], 0.0, max_open))
            self.ctx.step(self.command, phases[i])
            if on_step is not None:
                on_step(i)

    def move_line(
        self,
        side: str,
        pose,
        phase: str,
        speed: float = TCP_SPEED_M_S,
        *,
        rot_speed: float = TCP_TURN_RAD_S,
        max_joint_vel: float = 1.65,
        gripper_goal_m: float | None = None,
        on_step: Callable[[int], None] | None = None,
    ) -> None:
        """Move the TCP straight to `pose`. For approaches, lifts and lowerings close to an object."""
        path = self.plan_line(
            side, pose, speed=speed, rot_speed=rot_speed, max_joint_vel=max_joint_vel
        )
        self.follow(side, path, phase, gripper_goal_m=gripper_goal_m, on_step=on_step)

    def set_gripper(
        self, side: str, opening_m: float, phase: str, speed: float = GRIPPER_SPEED_M_S
    ) -> None:
        """Change the gripper opening target to opening_m at constant speed."""
        index = self.robot.gripper_index(side)
        start = self.command[index]
        goal = float(np.clip(opening_m, 0.0, self.robot.gripper_max_opening_m))
        if abs(goal - start) < 1e-4:
            self.command[index] = goal
            self.ctx.step(self.command, phase)
            return
        rows = self._rows(abs(goal - start) / speed)
        for progress in np.arange(1, rows + 1) / rows:
            self.command[index] = start + (goal - start) * progress
            self.ctx.step(self.command, phase)

    def close_until_contact(
        self,
        side: str,
        phase: str,
        *,
        min_force_n: float = 0.8,
        confirm_rows: int = 2,
        squeeze_m: float = 0.032,
        squeeze_rows: int = 3,
        speed: float = 0.085,
        expected_width_m: float | None = None,
        settle_s: float = 0.0,
        direct: bool = False,
        timeout_s: float = 1.5,
    ) -> bool:
        """Close smoothly until both fingers feel force, then raise the grip in smooth steps (no pause
        at rest; returns False early on an empty grasp).

        direct=True: the opening command goes to 0 on the first row and stays 0; the closing speed is
        set by the finger joint speed limit
        (robot_cfg.GRIPPER_FINGER_MAX_VELOCITY_M_S). When it counts as grasped and how many rows follow
        are unchanged; returns False when nothing is grasped within timeout_s.
        """
        index = self.robot.gripper_index(side)
        confirmed = 0
        slow_thresh = (expected_width_m + 0.012) if expected_width_m is not None else -1.0
        min_valid_open = (
            max(0.002, (expected_width_m - 0.016)) if expected_width_m is not None else 0.0
        )
        rows_left = self._rows(timeout_s) if direct else 0
        if direct:
            self.command[index] = 0.0
        while self.command[index] > 0.0 or rows_left > 0:
            rows_left -= 1
            v = min(speed, 0.048) if self.command[index] <= slow_thresh else speed
            self.command[index] = max(0.0, self.command[index] - v * self.ctx.control_dt)
            self.ctx.step(self.command, phase)
            forces = self.ctx.state().finger_contact_n[side]
            meas_open = self.opening(side)
            confirmed = confirmed + 1 if float(forces.min()) >= min_force_n else 0
            if confirmed >= confirm_rows:
                # Keep lowering the target opening smoothly (it changes every step, no dead stop)
                # while the drive builds up 12 to 20 N for a firm grip of heavy objects
                start_cmd = float(self.command[index])
                target_open = max(0.0, min(start_cmd, meas_open) - squeeze_m)
                steps = max(1, int(squeeze_rows))
                for k in range(1, steps + 1):
                    self.command[index] = start_cmd + (target_open - start_cmd) * (k / steps)
                    self.ctx.step(self.command, phase)
                if settle_s > 0.0:
                    self.hold(settle_s, phase)
                return True
            # With direct the command is always 0, so an empty grasp is judged by the measured opening
            # only on rows without contact on both fingers
            if (
                expected_width_m is not None
                and meas_open < min_valid_open
                and self.command[index] < min_valid_open
                and not (direct and confirmed > 0)
            ):
                return False
        return False

    # -- continuous motion --

    def line_segment(
        self, side: str, start_q, pose, name: str, speed: float = TCP_SPEED_M_S
    ) -> Segment:
        """Path segment moving the TCP straight from the pose of start_q to `pose` (orientation by
        spherical interpolation); plans only, does not execute."""
        kinematics = self.kinematics[side]
        start_q = np.asarray(start_q, float)
        start, goal = kinematics.tcp_pose(start_q), np.asarray(pose, float)
        distance = float(np.linalg.norm(goal[:3, 3] - start[:3, 3]))
        angle = float(Rotation.from_matrix(start[:3, :3].T @ goal[:3, :3]).magnitude())
        samples = max(2, int(np.ceil(max(distance / LINE_STEP_M, angle / LINE_STEP_RAD)))) + 1
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix([start[:3, :3], goal[:3, :3]]))
        path, q = [start_q], start_q
        for progress in np.linspace(0.0, 1.0, samples)[1:]:
            waypoint = np.eye(4)
            waypoint[:3, :3] = slerp([progress]).as_matrix()[0]
            waypoint[:3, 3] = start[:3, 3] + (goal[:3, 3] - start[:3, 3]) * progress
            try:
                following = kinematics.solve(waypoint, q, global_search=False)
            except IKError as error:
                raise ExpertFailure(f"{side} arm straight path ({name}): {error}") from error
            if np.abs(following - q).max() > MAX_JOINT_JUMP_RAD:
                raise ExpertFailure(
                    f"{side} arm straight path ({name}) crossed a joint configuration branch"
                )
            path.append(following)
            q = following
        path = np.asarray(path)
        return Segment(
            path, path_speed(path, JOINT_SPEED_RAD_S, distance, speed, angle, TCP_TURN_RAD_S), name
        )

    def joint_segment(
        self, start_q, goal_q, name: str, speed: float = JOINT_SPEED_RAD_S
    ) -> Segment:
        """Path segment interpolating linearly in joint space from start_q to goal_q; the TCP path is
        not straight."""
        path = joint_path(start_q, goal_q)
        return Segment(path, path_speed(path, speed), name)

    def run_motion(
        self, side: str, segments: list, checks: dict | None = None, ramp_s: float = RAMP_S
    ) -> None:
        """Join several path segments into one continuous motion and execute it. The first segment must
        start at the joint targets currently sent.

        `checks` is {segment index: function}: called once when that segment starts decelerating into
        the next; it may raise ExpertFailure to end early.
        """
        if np.abs(segments[0].path[0] - self.arm_command(side)).max() > 1e-6:
            raise ValueError(
                "the continuous motion does not start at the joint targets currently sent"
            )
        q, phases, ends = blend(segments, self.ctx.control_dt, ramp_s)
        pending = dict(checks or {})
        for row in range(len(q)):
            self.command[self.robot.arm_slice(side)] = q[row]
            self.ctx.step(self.command, phases[row])
            elapsed = (row + 1) * self.ctx.control_dt
            for index in sorted(i for i in pending if ends[i] - ramp_s <= elapsed + 1e-9):
                pending.pop(index)()

    def settle(
        self,
        side: str,
        phase: str,
        *,
        tolerance_rad: float = SETTLE_TOLERANCE_RAD,
        timeout_s: float = SETTLE_TIMEOUT_S,
    ) -> int:
        """Keep the target and wait until the measured joints of this arm catch up (every joint error
        below tolerance_rad). Returns how many rows it waited.

        With the arm far out, gravity loads the shoulder and the drives lag; at the end of a continuous
        motion the measured pose may trail the target by several centimetres.
        It waits no row when already caught up, so it only stops when needed; on timeout it returns
        too and the next action judges success.
        """
        arm = self.robot.arm_slice(side)
        for row in range(self._rows(timeout_s)):
            if np.abs(self.ctx.obs().qpos[arm] - self.command[arm]).max() < tolerance_rad:
                return row
            self.ctx.step(self.command, phase)
        return self._rows(timeout_s)

    # -- gripper: fully closed or fully open at once --

    def grip(
        self,
        side: str,
        phase: str,
        *,
        after_s: float = 0.1,
        timeout_s: float = 1.0,
        min_force_n: float = CONTACT_FORCE_N,
    ) -> bool:
        """Send opening 0 at once. Returns True after_s seconds after both fingers feel force; False
        when closed fully or timed out without contact on both fingers.

        The target stays 0: the grip force comes from the gripper drive stiffness and force limit, which
        slips less while carrying than leaving a small margin.
        """
        index = self.robot.gripper_index(side)
        self.command[index] = 0.0
        for _ in range(self._rows(timeout_s)):
            self.ctx.step(self.command, phase)
            if self.ctx.state().finger_contact_n[side].min() >= min_force_n:
                self.hold(after_s, phase)
                return True
            if self.opening(side) < 0.002:
                return False
        return False

    def open_gripper(
        self,
        side: str,
        phase: str,
        *,
        after_s: float = 0.1,
        timeout_s: float = 1.0,
        free_force_n: float = FREE_FORCE_N,
    ) -> None:
        """Send the maximum opening at once. Waits after_s seconds after neither finger feels force;
        returns on timeout too (whether the object is placed is up to the task's success check)."""
        self.command[self.robot.gripper_index(side)] = self.robot.gripper_max_opening_m
        for _ in range(self._rows(timeout_s)):
            self.ctx.step(self.command, phase)
            if self.ctx.state().finger_contact_n[side].max() <= free_force_n:
                break
        self.hold(after_s, phase)
