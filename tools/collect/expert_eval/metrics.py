"""Strict physical, collision, smoothness, and forensic diagnostics for expert rollouts.

Zero simulator imports: operates purely on recorded SimContext trajectories, assets, and Pinocchio FK.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from tools.collect.expert_eval.failure_category import failure_category

from r2s2r.collect.experts.context import ARMS, RobotInfo
from r2s2r.collect.experts.planning.kinematics import ArmKinematics
from r2s2r.simulators.isaac.assets.registry import get_scene

# Static obstacle bounds in the world frame, registered in assets/asset_manifest.json (measured from scene.usdc)
LEFT_WALL_MAX_X_M = get_scene().left_wall_x_m
BACKDROP_MIN_Y_M = get_scene().backdrop_y_m

# Hard process constraint thresholds
MAX_BASKET_TILT_DEG = 10.0
MAX_BASKET_SHIFT_MM = 25.0
MAX_BASKET_SHIFT_SOFT_MM = 30.0
MAX_CONTINUOUS_PAUSE_S = 0.30
MAX_PAUSE_RATIO = 0.12
MIN_NON_FINGER_TABLE_CLEAR_M = 0.002
MAX_FINGER_TABLE_PEN_M = 0.0035
WALL_MARGIN_M = 0.001
MAX_TRACKING_ERR_RAD = 0.18


# Key TCP-frame sample points for Piper gripper_base, wrist camera, and fingers (measured from robot.usdc)
_PALM_AND_CAM_TCP_PTS = np.array(
    [
        # gripper_base (palm housing: x in [-42, 33]mm, y in [-82, 82]mm, z in [-138, -73]mm)
        [-0.040, -0.080, -0.075],
        [-0.040, 0.080, -0.075],
        [0.032, -0.080, -0.075],
        [0.032, 0.080, -0.075],
        [-0.040, -0.080, -0.136],
        [-0.040, 0.080, -0.136],
        [0.032, -0.080, -0.136],
        [0.032, 0.080, -0.136],
        # camera_link + camera_stand_link (x in [-90.5, -15]mm, y in [-74, 34]mm, z in [-138, -90]mm)
        [-0.089, -0.072, -0.092],
        [-0.089, 0.016, -0.092],
        [-0.089, -0.072, -0.122],
        [-0.089, 0.016, -0.122],
        [-0.060, -0.072, -0.122],
        [-0.088, -0.062, -0.137],
    ],
    dtype=np.float64,
)


def _finger_tcp_points(opening_m: float) -> np.ndarray:
    """Representative outer corners of Piper gripper_link1/2 in TCP frame at given opening."""
    half = 0.5 * float(np.clip(opening_m, 0.0, 0.10))
    pts = []
    # 4 slices along Z from fingertip (-2mm) up to wide upper bracket (-75mm)
    slices = (
        (-0.002, 0.012, half + 0.008),
        (-0.025, 0.016, half + 0.013),
        (-0.048, 0.021, half + 0.020),
        (-0.074, 0.027, half + 0.026),
    )
    for z, hx, oy in slices:
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                pts.append([sx * hx, sy * oy, z])
    return np.asarray(pts, dtype=np.float64)


def _pose7_to_pos_rot(pose7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(pose7[:3], dtype=np.float64)
    rot = Rotation.from_quat(pose7[3:7]).as_matrix()
    return pos, rot


class TrajectoryAuditor:
    """Reusable Pinocchio-backed kinematic & physical trajectory auditor."""

    def __init__(self, robot: RobotInfo):
        self.robot = robot
        self.kin = {side: ArmKinematics(arm) for side, arm in robot.arms.items()}
        self.table_top_z = float(get_scene().table_top_z_m)

    def audit(
        self,
        trajectory: dict[str, np.ndarray],
        result: dict[str, Any],
        variant: dict[str, Any],
        replay_entities: list[str] | tuple[str, ...],
        control_hz: int = 20,
    ) -> dict[str, Any]:
        control_dt = 1.0 / control_hz
        action = np.asarray(trajectory["action"], dtype=np.float64)
        qpos = np.asarray(trajectory["qpos"], dtype=np.float64)
        phase = np.asarray(trajectory["phase"], dtype=str)
        replay_q = np.asarray(trajectory["replay_joint_pos"], dtype=np.float64)
        replay_obj = np.asarray(trajectory["replay_object_pose"], dtype=np.float64)
        finger_force = np.asarray(trajectory["finger_contact_n"], dtype=np.float64)
        rows = len(action)

        # Determine active arm(s)
        arm_var = variant.get("arm", "auto")
        if arm_var in ARMS:
            active_arms = [arm_var]
        else:
            # Infer moved arm(s) from action span
            active_arms = []
            for s in ARMS:
                sl = self.robot.arm_slice(s)
                if rows > 0 and float(np.ptp(action[:, sl])) > 0.05:
                    active_arms.append(s)
            if not active_arms:
                active_arms = ["left"]

        # 1. Basket stability (shift & tilt across entire trajectory)
        basket_idx = list(replay_entities).index("basket") if "basket" in replay_entities else -1
        basket_max_shift_mm = 0.0
        basket_final_shift_mm = 0.0
        basket_max_tilt_deg = 0.0
        basket_final_tilt_deg = 0.0
        if basket_idx >= 0 and len(replay_obj) > 0:
            p0, _ = _pose7_to_pos_rot(replay_obj[0, basket_idx])
            shifts = np.linalg.norm(replay_obj[:, basket_idx, :2] - p0[:2], axis=1) * 1000.0
            basket_max_shift_mm = float(shifts.max())
            basket_final_shift_mm = float(shifts[-1])
            tilts = []
            for k in range(len(replay_obj)):
                _, r_mat = _pose7_to_pos_rot(replay_obj[k, basket_idx])
                tilts.append(math.degrees(math.acos(float(np.clip(r_mat[2, 2], -1.0, 1.0)))))
            basket_max_tilt_deg = float(max(tilts))
            basket_final_tilt_deg = float(tilts[-1])

        basket_upright = basket_max_tilt_deg <= MAX_BASKET_TILT_DEG
        basket_shift_ok = basket_max_shift_mm <= MAX_BASKET_SHIFT_MM
        basket_shift_soft_ok = basket_max_shift_mm <= MAX_BASKET_SHIFT_SOFT_MM

        # 2. Environment collision audit (Table, LeftWall, Backdrop, inter-arm, tracking stall)
        min_non_finger_z = float("inf")
        min_finger_z = float("inf")
        min_x_all = float("inf")
        max_y_all = -float("inf")
        min_inter_arm_dist = float("inf")
        collision_events: list[str] = []

        # Subsample every 2 frames + endpoints for speed while preserving fidelity
        sample_indices = list(range(0, len(replay_q), 2))
        if len(replay_q) > 0 and sample_indices[-1] != len(replay_q) - 1:
            sample_indices.append(len(replay_q) - 1)

        for idx in sample_indices:
            q_full = replay_q[idx]
            # layout of full_joint_pos: left (6 arm + 2 grip), right (6 arm + 2 grip)
            arm_link_pts = {}
            for arm_i, side in enumerate(ARMS):
                q6 = q_full[arm_i * 8 : arm_i * 8 + 6]
                opening = float(q_full[arm_i * 8 + 6] - q_full[arm_i * 8 + 7])
                kin = self.kin[side]
                tcp = kin.tcp_pose(q6)
                r_tcp, p_tcp = tcp[:3, :3], tcp[:3, 3]

                # Non-finger link centers (link2..link6) + palm/camera outer points
                link_pts = [
                    kin.link_pose(q6, lnk)[:3, 3] for lnk in ("link3", "link4", "link5", "link6")
                ]
                palm_cam_w = _PALM_AND_CAM_TCP_PTS @ r_tcp.T + p_tcp
                non_finger_w = np.vstack([np.asarray(link_pts), palm_cam_w])
                finger_w = _finger_tcp_points(opening) @ r_tcp.T + p_tcp
                all_w = np.vstack([non_finger_w, finger_w])

                arm_link_pts[side] = all_w

                nf_z = float(non_finger_w[:, 2].min()) - self.table_top_z
                f_z = float(finger_w[:, 2].min()) - self.table_top_z
                min_non_finger_z = min(min_non_finger_z, nf_z)
                min_finger_z = min(min_finger_z, f_z)
                min_x_all = min(min_x_all, float(all_w[:, 0].min()))
                max_y_all = max(max_y_all, float(all_w[:, 1].max()))

            # Quick inter-arm clearance
            d_arms = float(
                np.linalg.norm(
                    arm_link_pts["left"][:, None, :] - arm_link_pts["right"][None, :, :], axis=-1
                ).min()
            )
            min_inter_arm_dist = min(min_inter_arm_dist, d_arms)

        table_hit = (min_non_finger_z < MIN_NON_FINGER_TABLE_CLEAR_M) or (
            min_finger_z < -MAX_FINGER_TABLE_PEN_M
        )
        left_wall_hit = min_x_all < (LEFT_WALL_MAX_X_M + WALL_MARGIN_M)
        backdrop_hit = max_y_all > (BACKDROP_MIN_Y_M - WALL_MARGIN_M)
        inter_arm_hit = min_inter_arm_dist < 0.015

        if table_hit:
            collision_events.append(
                f"table(non_finger={min_non_finger_z * 1000:.1f}mm,finger={min_finger_z * 1000:.1f}mm)"
            )
        if left_wall_hit:
            collision_events.append(f"left_wall(min_x={min_x_all:.4f}m)")
        if backdrop_hit:
            collision_events.append(f"backdrop(max_y={max_y_all:.4f}m)")
        if inter_arm_hit:
            collision_events.append(f"inter_arm(min_d={min_inter_arm_dist * 1000:.1f}mm)")

        # Tracking error check (catches unexpected hard jamming)
        max_track_err = 0.0
        if rows >= 2:
            for side in active_arms:
                sl = self.robot.arm_slice(side)
                # Compare next-step measured qpos[t+1] to commanded action[t]
                err = float(np.abs(qpos[1:, sl] - action[:-1, sl]).max())
                max_track_err = max(max_track_err, err)

        # Unexpected finger impact outside close/lift/transfer/lower/release
        max_transit_idle_force = 0.0
        if rows > 0:
            free_mask = np.isin(phase, ["pregrasp", "retreat", "home"])
            if free_mask.any():
                max_transit_idle_force = float(finger_force[free_mask].max())

        no_env_collision = (
            (not table_hit) and (not left_wall_hit) and (not backdrop_hit) and (not inter_arm_hit)
        )

        # 3. Smoothness & pause audit (on expert active frames, excluding trailing settle)
        active_idx = np.where(phase != "settle")[0]
        expert_rows = len(active_idx)
        expert_duration_s = expert_rows * control_dt
        max_continuous_pause_s = 0.0
        pause_ratio = 0.0
        max_joint_vel_rad_s = 0.0
        max_joint_acc_rad_s2 = 0.0
        longest_pause_phase = ""

        if expert_rows >= 2:
            act_sub = action[active_idx]
            qpos_sub = qpos[active_idx]
            ph_sub = phase[active_idx]
            dq_arm = np.zeros(expert_rows - 1, dtype=np.float64)
            dg_grip = np.zeros(expert_rows - 1, dtype=np.float64)
            dg_meas = np.zeros(expert_rows - 1, dtype=np.float64)
            for side in active_arms:
                sl = self.robot.arm_slice(side)
                gi = self.robot.gripper_index(side)
                dq = np.abs(np.diff(act_sub[:, sl], axis=0))
                dq_arm = np.maximum(dq_arm, dq.max(axis=1))
                dg_grip = np.maximum(dg_grip, np.abs(np.diff(act_sub[:, gi])))
                dg_meas = np.maximum(dg_meas, np.abs(np.diff(qpos_sub[:, gi])))
                if len(dq) >= 2:
                    ddq = np.abs(np.diff(np.diff(act_sub[:, sl], axis=0), axis=0)) / (control_dt**2)
                    max_joint_acc_rad_s2 = max(max_joint_acc_rad_s2, float(ddq.max()))
            max_joint_vel_rad_s = float(dq_arm.max()) / control_dt
            # The target stays at 0 while the fingers close. Exclude close frames and
            # measured finger motion from stall counts.
            stalled = (
                (dq_arm < 0.002) & (dg_grip < 0.0005) & (dg_meas < 0.0005) & (ph_sub[1:] != "close")
            )
            pause_ratio = float(stalled.mean())
            cur_run = 0
            best_run = 0
            best_end = 0
            for i, st in enumerate(stalled):
                if st:
                    cur_run += 1
                    if cur_run > best_run:
                        best_run = cur_run
                        best_end = i
                else:
                    cur_run = 0
            max_continuous_pause_s = best_run * control_dt
            if best_run > 0:
                longest_pause_phase = str(ph_sub[best_end])

        no_obvious_pause = (max_continuous_pause_s <= MAX_CONTINUOUS_PAUSE_S) and (
            pause_ratio <= MAX_PAUSE_RATIO
        )

        # 4. Phase timeline summary
        phase_timeline: list[dict[str, Any]] = []
        if rows > 0:
            start_i = 0
            for i in range(1, rows + 1):
                if i == rows or phase[i] != phase[start_i]:
                    phase_timeline.append(
                        {
                            "phase": str(phase[start_i]),
                            "start": int(start_i),
                            "end": int(i),
                            "dur_s": round((i - start_i) * control_dt, 2),
                        }
                    )
                    start_i = i

        # 5. Failure categorization
        task_success = bool(result.get("success", False))
        failure = result.get("failure")
        checks = result.get("checks", {})
        if (
            task_success
            and basket_upright
            and basket_shift_ok
            and no_env_collision
            and no_obvious_pause
        ):
            category = "PASS"
        elif failure is not None:
            category = failure_category(failure.get("kind", ""), failure.get("reason", ""))
        elif not task_success:
            if not checks.get("fingers_free", True):
                category = "FINGERS_NOT_FREE"
            elif not checks.get("at_rest", True):
                category = "NOT_AT_REST"
            elif not checks.get("no_point_outside_inner_walls", True):
                category = "WALL_OR_RIM_STRADDLE"
            elif not checks.get("com_inside_cavity", True) or not checks.get(
                "lowest_point_ok", True
            ):
                category = "NOT_IN_BASKET"
            else:
                category = "TASK_CHECK_FAIL"
        else:
            # Task succeeded, failed hard process constraint(s)
            if not basket_upright or not basket_shift_ok:
                category = "BASKET_TIP_OR_SHIFT"
            elif not no_env_collision:
                category = "ENV_COLLISION"
            else:
                category = "PAUSE_VIOLATION"

        strict_pass = bool(
            task_success
            and basket_upright
            and basket_shift_ok
            and no_env_collision
            and no_obvious_pause
        )
        return {
            "task_success": task_success,
            "strict_pass": strict_pass,
            "category": category,
            "basket_upright": basket_upright,
            "basket_shift_ok": basket_shift_ok,
            "basket_shift_soft_ok": basket_shift_soft_ok,
            "basket_max_shift_mm": round(basket_max_shift_mm, 2),
            "basket_final_shift_mm": round(basket_final_shift_mm, 2),
            "basket_max_tilt_deg": round(basket_max_tilt_deg, 2),
            "basket_final_tilt_deg": round(basket_final_tilt_deg, 2),
            "no_env_collision": no_env_collision,
            "collision_events": collision_events,
            "min_non_finger_table_mm": round(min_non_finger_z * 1000.0, 2)
            if np.isfinite(min_non_finger_z)
            else None,
            "min_finger_table_mm": round(min_finger_z * 1000.0, 2)
            if np.isfinite(min_finger_z)
            else None,
            "min_x_m": round(min_x_all, 4) if np.isfinite(min_x_all) else None,
            "max_y_m": round(max_y_all, 4) if np.isfinite(max_y_all) else None,
            "min_inter_arm_mm": round(min_inter_arm_dist * 1000.0, 1)
            if np.isfinite(min_inter_arm_dist)
            else None,
            "max_track_err_rad": round(max_track_err, 4),
            "max_free_finger_force_n": round(max_transit_idle_force, 2),
            "no_obvious_pause": no_obvious_pause,
            "expert_duration_s": round(expert_duration_s, 2),
            "max_continuous_pause_s": round(max_continuous_pause_s, 2),
            "longest_pause_phase": longest_pause_phase,
            "pause_ratio": round(pause_ratio, 4),
            "max_joint_vel_rad_s": round(max_joint_vel_rad_s, 3),
            "max_joint_acc_rad_s2": round(max_joint_acc_rad_s2, 2),
            "phase_timeline": phase_timeline,
        }
