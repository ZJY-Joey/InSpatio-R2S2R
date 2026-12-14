"""Zero-privilege dual-arm classical RGB-D PickBin policy built on `r2s2r.policies.code_policy.classical`.

Demonstrates:
- 2-pass IRLS tilted tabletop plane fitting + FK robot-link point masking
- 4-wall container solidity lock (`bin_rim_present_at_pose`) & empty-table zero-bin-grasp stop
- Dual-channel primary depth (>26 mm top-slicing) + RGB CIELAB flat-item segmentation
- OBB collision-free grasp yaw selection
- Live 2D interior empty-slot bin placement (`find_emptiest_bin_slot_xy`)
- Live mid-transit & Final Pre-Open Gate moving-bin re-routing
- Zero-wait bimanual overlap concurrency (`DualArmOverlapScheduler`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from r2s2r.policies.code_policy.classical import (
    ContainerDetection,
    DualArmOverlapScheduler,
    ItemDetection,
    bin_rim_present_at_pose,
    compute_behind_bin_approach,
    detect_hollow_container,
    detect_tabletop_items,
    find_emptiest_bin_slot_xy,
    fit_tilted_table_plane,
    mask_robot_points,
    smooth_resample_trajectory,
    unproject_rgbd_to_world,
)
from r2s2r.policies.code_policy.interfaces import Action, Observation, PolicyBase


@dataclass
class _ActiveJob:
    side: str
    item: ItemDetection
    stage: (
        str  # "approach" | "descend" | "close" | "lift" | "transit" | "lower" | "open" | "retract"
    )
    grasp_yaw: float
    target_slot_xy: np.ndarray
    transit_z: float
    release_z: float
    wait_steps: int = 0


class DualArmClassicalPickBinPolicy(PolicyBase):
    """100% zero-privilege classical PickBin policy identical in simulation and on hardware."""

    def __init__(self, task_info: dict[str, Any]):
        self.task_info = task_info
        self.sides = list(task_info["robot"]["sides"])
        self.dt = 1.0 / float(task_info["policy_io"]["control_hz"])
        self.park_poses = {
            s: np.asarray(task_info["robot"]["park_poses"][s], dtype=np.float64) for s in self.sides
        }
        self.base_poses = {
            s: np.asarray(task_info["robot"]["base_poses_world_m"][s][:2], dtype=np.float64)
            for s in self.sides
        }
        c_cfg = task_info["assets"]["containers"][0]
        self.bin_L = float(c_cfg["outer_length_m"])
        self.bin_W = float(c_cfg["outer_width_m"])
        self.bin_H = float(c_cfg["height_m"])
        roi = task_info["task"]["workspace_roi"]
        self.roi_x = tuple(float(v) for v in roi["x_m"])
        self.roi_y = tuple(float(v) for v in roi["y_m"])

        self.scheduler = DualArmOverlapScheduler(self.sides, self.park_poses, park_grip=0.090)
        self.cached_bin: ContainerDetection | None = None
        self.placed_world_xys: list[np.ndarray] = []
        self.job: _ActiveJob | None = None
        self.empty_confirm_count = 0

    def reset(self, task_info: dict[str, Any]) -> None:
        self.task_info = task_info
        self.scheduler = DualArmOverlapScheduler(self.sides, self.park_poses, park_grip=0.090)
        self.cached_bin = None
        self.placed_world_xys = []
        self.job = None
        self.empty_confirm_count = 0

    def _fk_robot_mask_pts(self, obs: Observation) -> np.ndarray:
        """Compute wrist & jaw FK points strictly from measured joint encoders (zero privilege)."""
        pts: list[np.ndarray] = []
        for s in self.sides:
            q = obs.q_pos[s]
            p = q[:3]
            pts.append(p + np.array([0.0, 0.0, 0.03]))
            pts.append(p + np.array([0.0, 0.0, 0.08]))
            pts.append(p + np.array([0.0, 0.0, 0.13]))
        return np.asarray(pts, dtype=np.float64)

    def _perceive(self, obs: Observation):
        cam = obs.cameras["front"]
        pts, lab = unproject_rgbd_to_world(
            cam.depth_m, cam.rgb, cam.K, cam.T_world_optical, z_min=0.10, z_max=2.0
        )
        in_roi = (
            (pts[:, 0] >= self.roi_x[0])
            & (pts[:, 0] <= self.roi_x[1])
            & (pts[:, 1] >= self.roi_y[0])
            & (pts[:, 1] <= self.roi_y[1])
        )
        pts = pts[in_roi]
        lab = lab[in_roi]

        keep = mask_robot_points(pts, self._fk_robot_mask_pts(obs), radius_m=0.070)
        pts = pts[keep]
        lab = lab[keep]

        plane = fit_tilted_table_plane(pts, nominal_z=0.0)
        prev_bin = self.cached_bin
        det_bin = detect_hollow_container(
            pts,
            plane,
            nominal_length_m=self.bin_L,
            nominal_width_m=self.bin_W,
            nominal_height_m=self.bin_H,
            cached_bin=self.cached_bin,
        )
        if det_bin is not None:
            if (
                prev_bin is not None
                and float(np.linalg.norm(det_bin.center_xy - prev_bin.center_xy)) > 0.025
            ):
                self.placed_world_xys.clear()
            self.cached_bin = det_bin

        items = detect_tabletop_items(pts, lab, plane, self.cached_bin)
        return pts, plane, self.cached_bin, items

    def _plan_segment(
        self, q_start: np.ndarray, q_end: np.ndarray, speed: float = 0.36
    ) -> np.ndarray:
        """Plan smooth S-curve respecting translational speed (m/s) and rotational speed (rad/s) independently."""
        qs = np.asarray(q_start, dtype=np.float64)
        qe = np.asarray(q_end, dtype=np.float64)
        # Scale angular axes down by rot/trans speed ratio so smooth_resample_trajectory respects both limits
        rot_scale = speed / 2.2
        scale = np.array([1.0, 1.0, 1.0, rot_scale, rot_scale, rot_scale], dtype=np.float64)
        traj_scaled = smooth_resample_trajectory(
            np.vstack([qs * scale, qe * scale]), dt_s=self.dt, v_max=speed
        )
        return traj_scaled / scale

    @staticmethod
    def _wrap_parallel_jaw_yaw(yaw_rad: float, current_rz: float) -> float:
        """Wrap symmetric 180-deg parallel-jaw yaw to the branch closest to `current_rz`."""
        best = yaw_rad
        best_err = float("inf")
        for k in (-2, -1, 0, 1, 2):
            cand = yaw_rad + k * math.pi
            if abs(cand) > math.pi:
                continue
            err = abs(cand - current_rz)
            if err < best_err:
                best_err = err
                best = cand
        return best

    def _choose_arm_and_item(
        self, items: list[ItemDetection], obs: Observation
    ) -> tuple[str, ItemDetection] | None:
        if not items:
            return None
        # Pick extra-tall items first, else closest to an available arm
        best: tuple[float, str, ItemDetection] | None = None
        for it in items:
            side = "left" if it.center_xy[0] < 0.0 else "right"
            if not self.scheduler.is_available_for_dispatch(side):
                continue
            d = float(np.linalg.norm(it.center_xy - self.base_poses[side]))
            tall_bonus = -0.20 if it.height_m >= 0.085 else 0.0
            score = d + tall_bonus
            if best is None or score < best[0]:
                best = (score, side, it)
        return (best[1], best[2]) if best is not None else None

    def _check_bin_moved_and_retarget(self, obs: Observation, job: _ActiveJob) -> bool:
        """Live bin tracking + Final Pre-Open Gate: detect mid-transit bin shift and re-route mid-air."""
        if self.cached_bin is None:
            return False
        pts, plane, cur_bin, _ = self._perceive(obs)
        if cur_bin is None:
            return False
        if not bin_rim_present_at_pose(pts, plane, cur_bin):
            fresh = detect_hollow_container(
                pts,
                plane,
                nominal_length_m=self.bin_L,
                nominal_width_m=self.bin_W,
                nominal_height_m=self.bin_H,
            )
            if fresh is not None:
                cur_bin = fresh
                self.cached_bin = fresh
                self.placed_world_xys.clear()
        shift = float(np.linalg.norm(cur_bin.center_xy - job.target_slot_xy))
        if shift > 0.072:
            slot = find_emptiest_bin_slot_xy(
                pts,
                plane,
                cur_bin,
                item_long_m=job.item.long_m,
                item_short_m=job.item.short_m,
                item_height_m=job.item.height_m,
                arm_side_sign=-1.0 if job.side == "left" else 1.0,
                remaining_items=1,
                placed_world_xys=self.placed_world_xys,
            )
            job.target_slot_xy = slot.world_xy
            job.transit_z = max(0.22, slot.transit_z_m)
            job.release_z = max(0.065, slot.release_z_m)
            return True
        return False

    def act(self, obs: Observation) -> Action:
        # Advance currently queued active/homing trajectories (supports simultaneous dual-arm overlap!)
        if self.job is not None:
            side = self.job.side
            if self.scheduler._queues[side].q_steps:
                q_cmd, g_cmd = self.scheduler.pop_step(obs.q_pos, obs.gripper_pos)
                return Action(
                    joint_targets=q_cmd, gripper_targets=g_cmd, metadata={"stage": self.job.stage}
                )

            if self.job.wait_steps > 0:
                self.job.wait_steps -= 1
                q_cmd, g_cmd = self.scheduler.pop_step(obs.q_pos, obs.gripper_pos)
                g_cmd[side] = (
                    0.012 if self.job.stage in ("close", "lift", "transit", "lower") else 0.092
                )
                return Action(
                    joint_targets=q_cmd, gripper_targets=g_cmd, metadata={"stage": self.job.stage}
                )

            q_cur = obs.q_pos[side].copy()
            j = self.job
            open_g = min(0.094, max(0.065, j.item.short_m + 0.036))

            if j.stage == "approach":
                # Ensure XY and wrist yaw converged above target before descending vertically
                xy_err = float(np.linalg.norm(q_cur[:2] - j.item.center_xy))
                rz_err = abs(q_cur[5] - j.grasp_yaw)
                if xy_err > 0.010 or rz_err > 0.08:
                    hover_z = max(0.18, j.item.height_m + 0.11)
                    q_pre = np.array(
                        [j.item.center_xy[0], j.item.center_xy[1], hover_z, 0.0, 0.0, j.grasp_yaw]
                    )
                    self.scheduler.enqueue(
                        side, self._plan_segment(q_cur, q_pre, speed=0.35), open_g, phase="active"
                    )
                else:
                    grasp_z = max(0.005, min(0.036, 0.45 * j.item.height_m))
                    q_dn = np.array(
                        [j.item.center_xy[0], j.item.center_xy[1], grasp_z, 0.0, 0.0, j.grasp_yaw]
                    )
                    self.scheduler.enqueue(
                        side, self._plan_segment(q_cur, q_dn, speed=0.28), open_g, phase="active"
                    )
                    j.stage = "descend"
            elif j.stage == "descend":
                j.stage = "close"
                j.wait_steps = 8
            elif j.stage == "close":
                q_up = q_cur.copy()
                q_up[2] = j.transit_z
                self.scheduler.enqueue(
                    side, self._plan_segment(q_cur, q_up, speed=0.32), 0.012, phase="active"
                )
                j.stage = "lift"
            elif j.stage == "lift":
                # Live mid-transit bin check before flying over container
                self._check_bin_moved_and_retarget(obs, j)
                q_over = np.array(
                    [j.target_slot_xy[0], j.target_slot_xy[1], j.transit_z, 0.0, 0.0, 0.0]
                )
                self.scheduler.enqueue(
                    side, self._plan_segment(q_cur, q_over, speed=0.38), 0.012, phase="active"
                )
                j.stage = "transit"
            elif j.stage == "transit":
                # Final Pre-Open Gate: if bin shifted mid-transit, re-route mid-air BEFORE lowering!
                if self._check_bin_moved_and_retarget(obs, j):
                    q_over = np.array(
                        [j.target_slot_xy[0], j.target_slot_xy[1], j.transit_z, 0.0, 0.0, 0.0]
                    )
                    self.scheduler.enqueue(
                        side, self._plan_segment(q_cur, q_over, speed=0.38), 0.012, phase="active"
                    )
                else:
                    q_rel = np.array(
                        [j.target_slot_xy[0], j.target_slot_xy[1], j.release_z, 0.0, 0.0, 0.0]
                    )
                    self.scheduler.enqueue(
                        side, self._plan_segment(q_cur, q_rel, speed=0.30), 0.012, phase="active"
                    )
                    j.stage = "lower"
            elif j.stage == "lower":
                # Final check right before opening jaws: if bin moved during lowering, lift & reroute!
                if self._check_bin_moved_and_retarget(obs, j):
                    q_up = q_cur.copy()
                    q_up[2] = j.transit_z
                    self.scheduler.enqueue(
                        side, self._plan_segment(q_cur, q_up, speed=0.35), 0.012, phase="active"
                    )
                    j.stage = "lift"
                else:
                    j.stage = "open"
                    j.wait_steps = 5
            elif j.stage == "open":
                self.placed_world_xys.append(j.target_slot_xy.copy())
                q_clr = q_cur.copy()
                q_clr[2] = j.transit_z
                self.scheduler.enqueue(
                    side, self._plan_segment(q_cur, q_clr, speed=0.40), 0.092, phase="active"
                )
                j.stage = "retract"
            elif j.stage == "retract":
                # ZERO-WAIT BIMANUAL OVERLAP: enqueue background homing and immediately release `self.job`
                # so the opposite arm starts picking on the VERY NEXT STEP concurrently!
                q_home = self.park_poses[side]
                self.scheduler.enqueue(
                    side, self._plan_segment(q_cur, q_home, speed=0.42), 0.092, phase="homing"
                )
                self.job = None

            q_cmd, g_cmd = self.scheduler.pop_step(obs.q_pos, obs.gripper_pos)
            return Action(
                joint_targets=q_cmd,
                gripper_targets=g_cmd,
                metadata={"stage": self.job.stage if self.job else "overlap_dispatch"},
            )

        # No active job: perceive scene and immediately dispatch next available arm (even while other arm homes!)
        pts, plane, cur_bin, items = self._perceive(obs)
        pick = self._choose_arm_and_item(items, obs)

        if pick is not None and cur_bin is not None:
            self.empty_confirm_count = 0
            side, item = pick
            other_items = [it for it in items if it is not item]
            approach = compute_behind_bin_approach(
                self.base_poses[side],
                item,
                cur_bin,
                other_items,
                current_joint6_rad=float(obs.q_pos[side][5]),
            )
            slot = find_emptiest_bin_slot_xy(
                pts,
                plane,
                cur_bin,
                item_long_m=item.long_m,
                item_short_m=item.short_m,
                item_height_m=item.height_m,
                arm_side_sign=-1.0 if side == "left" else 1.0,
                remaining_items=len(items),
                placed_world_xys=self.placed_world_xys,
            )
            q_cur = obs.q_pos[side].copy()
            # Gripper pads open along local +X/-X, so aligning jaw X with item short axis pinches across short_m
            grasp_yaw = self._wrap_parallel_jaw_yaw(approach.grasp_yaw_rad, float(q_cur[5]))
            hover_z = max(0.18, item.height_m + 0.11)
            q_pre = np.array([item.center_xy[0], item.center_xy[1], hover_z, 0.0, 0.0, grasp_yaw])
            open_g = min(0.094, max(0.065, item.short_m + 0.036))
            self.scheduler.enqueue(
                side, self._plan_segment(q_cur, q_pre, speed=0.40), open_g, phase="active"
            )
            self.job = _ActiveJob(
                side=side,
                item=item,
                stage="approach",
                grasp_yaw=grasp_yaw,
                target_slot_xy=slot.world_xy,
                transit_z=max(0.22, slot.transit_z_m),
                release_z=max(0.070, slot.release_z_m),
            )
            q_cmd, g_cmd = self.scheduler.pop_step(obs.q_pos, obs.gripper_pos)
            return Action(
                joint_targets=q_cmd,
                gripper_targets=g_cmd,
                metadata={"stage": "dispatch", "side": side},
            )

        # Let any background homing finish cleanly before declaring done
        if self.scheduler.has_pending_motion():
            q_cmd, g_cmd = self.scheduler.pop_step(obs.q_pos, obs.gripper_pos)
            return Action(
                joint_targets=q_cmd, gripper_targets=g_cmd, metadata={"stage": "homing_finish"}
            )

        # Empty-table zero-bin-grasp confirmation (2 frames with 0 non-bin items -> clean done)
        self.empty_confirm_count += 1
        return Action(
            joint_targets={s: obs.q_pos[s].copy() for s in self.sides},
            gripper_targets=dict.fromkeys(self.sides, 0.09),
            hold=True,
            done=(self.empty_confirm_count >= 2),
            metadata={"stage": "done_check", "empty_confirm": self.empty_confirm_count},
        )


def build_policy(task_info: dict[str, Any]) -> PolicyBase:
    return DualArmClassicalPickBinPolicy(task_info)
