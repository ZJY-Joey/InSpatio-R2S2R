"""PiPER dual-arm single-item pick-into-basket policy, written by a coding agent with the harness.

Zero-privilege classical RGB-D + kinematics: one item per episode, and the arm whose base is nearer
the detected item picks it. Tall items (>= 70 mm) get a forward radial-tilt side-cradle grasp; flat
items get a top-down grasp across the short axis, and long ones are turned to the basket's long axis
before release. Clamping, release and parking wait on the physical gripper encoders.

Origin: written by Qwen4-Max against this task's contract and MuJoCo backend; the
agent's version "v53" has SHA-256 f10669be402a.... Changes made to it here, all re-evaluated in
simulation (README.md):
  1. imports: `sim2real_station.*` -> `r2s2r.policies.code_policy.*`;
  2. the radial tilts of the wrist-limit IK fallback are passed explicitly (RADIAL_TILTS_RAD);
  3. the loaded transport segments (cradle, swing, reach, align) are joined into one trajectory
     that passes its waypoints at a steady speed (`_merge_carry_phases`, `_blend_through`);
  4. the closed jaws hold the item 0.5 s before the lift instead of 1.4 s (SQUEEZE_STEPS).

Only Observation fields and static robot kinematics are used; the policy never reads simulator
state.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from r2s2r.policies.code_policy.classical import (
    ContainerDetection,
    GripperGateConfig,
    ItemDetection,
    JointArrivalMonitor,
    MuJoCoArmKinematics,
    PhysicalGripperGate,
    detect_hollow_container,
    detect_tabletop_items,
    fit_tilted_table_plane,
    make_radial_grasp_rotation,
    mask_robot_points,
    smooth_resample_trajectory,
    unproject_rgbd_to_world,
)
from r2s2r.policies.code_policy.interfaces import Action, Observation, PolicyBase

# Radial tilts tried by the wrist-limit IK fallback: the table this policy was developed with.
RADIAL_TILTS_RAD = (0.0, -0.35, -0.55, -0.75, -1.05, -1.25, 0.15, 0.22, 0.30, 0.36)
# Loaded segments joined into one continuous "carry" trajectory, and its speed as a fraction of
# the joint speed limit (the slowest of the segments it replaces).
CARRY_PHASES = ("cradle", "swing", "reach", "align")
CARRY_V_FRAC = 0.50
# Ticks the closed jaws hold the item before it is lifted: 0.5 s at 50 Hz (the original held 1.4 s).
SQUEEZE_STEPS = 25
TALL_HEIGHT_M = 0.070
TALL_BOTTLE_M = 0.150
JAW_LENGTH_M = 0.0765
JAW_THICK_M = 0.0265
JAW_MID_OFFSET_M = -0.005


def _blend_through(
    waypoints: np.ndarray, dt_s: float, v_max: float, accel_frac: float = 0.22
) -> np.ndarray:
    """One trajectory through all waypoints at a steady joint speed, stopping only at the ends.

    The path is a shape-preserving spline through the waypoints. It is re-timed by the distance
    actually travelled (largest joint change), so the fastest joint keeps `v_max` through every
    intermediate waypoint; an S-curve ramps the speed up and down at the two ends.
    """
    from scipy.interpolate import PchipInterpolator

    wp = np.asarray(waypoints, dtype=np.float64)
    keep = [0] + [i for i in range(1, len(wp)) if float(np.max(np.abs(wp[i] - wp[i - 1]))) > 1e-6]
    wp = wp[keep]
    if len(wp) < 2:
        return wp.copy()
    knots = np.concatenate([[0.0], np.cumsum(np.max(np.abs(np.diff(wp, axis=0)), axis=1))])
    fine = PchipInterpolator(knots, wp, axis=0)(np.linspace(0.0, knots[-1], 4000))
    dist = np.concatenate([[0.0], np.cumsum(np.max(np.abs(np.diff(fine, axis=0)), axis=1))])
    a = float(np.clip(accel_frac, 0.05, 0.45))
    n = max(2, math.ceil(dist[-1] / (v_max * (1.0 - a)) / dt_s) + 1)
    u = np.linspace(0.0, 1.0, n)
    peak = 1.0 / (1.0 - a)
    ramp = lambda x: peak * (0.5 * x - (a / (2.0 * math.pi)) * np.sin(math.pi * x / a))  # noqa: E731
    prog = np.where(
        u < a, ramp(u), np.where(u <= 1.0 - a, peak * (0.5 * a + (u - a)), 1.0 - ramp(1.0 - u))
    )
    target = np.clip(prog, 0.0, 1.0) * dist[-1]
    return np.column_stack([np.interp(target, dist, fine[:, j]) for j in range(fine.shape[1])])


class PiperPickBinPolicy(PolicyBase):
    def __init__(self, task_info: dict[str, Any]):
        self.task_info = task_info
        robot = task_info["robot"]
        self.sides = [str(s) for s in robot["sides"]]
        self.dt = 1.0 / float(task_info["policy_io"]["control_hz"])
        self.max_vel = float(robot["max_joint_vel_rad_s"])
        self.startup_q = np.radians(np.asarray(robot["startup_q_deg"], dtype=np.float64))
        self.park_q = np.radians(np.asarray(robot["park_rest_q_deg"], dtype=np.float64))
        self.grip_open = float(robot["gripper"]["max_opening_m"])
        self.base_xy = {
            s: np.asarray(robot["base_poses_world_m"][s][:2], dtype=np.float64) for s in self.sides
        }

        kin_path = Path(robot.get("kinematics_model_abspath") or robot["kinematics_model_path"])
        self.kin: dict[str, MuJoCoArmKinematics] = {}
        for s in self.sides:
            self.kin[s] = MuJoCoArmKinematics(
                kin_path,
                joint_names=[f"{s}_joint{i}" for i in range(1, 7)],
                ee_site=f"{s}_pinch",
                arm_body_names=[f"{s}_base_link"]
                + [f"{s}_link{i}" for i in range(1, 7)]
                + [f"{s}_gripper_link1", f"{s}_gripper_link2"],
            )
            self.kin[s].verify_tool_geometry(self.startup_q)

        c_cfg = task_info["assets"]["containers"][0]
        self.bin_L = float(c_cfg["outer_length_m"])
        self.bin_W = float(c_cfg["outer_width_m"])
        self.bin_H = float(c_cfg["height_m"])
        self.bin_wall_t = float(c_cfg.get("wall_thickness_m", 0.004))
        self.bin_floor_t = float(c_cfg.get("floor_thickness_m", 0.0025))
        roi = task_info["task"]["workspace_roi"]
        self.roi_x = tuple(float(v) for v in roi["x_m"])
        self.roi_y = tuple(float(v) for v in roi["y_m"])
        self.table_z = float(roi["table_nominal_z_m"])

        self.arrival = JointArrivalMonitor()
        self.grip_gate = PhysicalGripperGate(GripperGateConfig.from_contract(robot))
        self._reset_state()

    def _reset_state(self) -> None:
        self.phase = "scan"
        self.arm = self.sides[0]
        self.cached_bin: ContainerDetection | None = None
        self.active_item: ItemDetection | None = None
        self.phases: list[dict[str, Any]] = []
        self.pi = 0
        self.ti = 0
        self.scan_tries = 0
        self.g_cmd = self.grip_open
        self.q_hold = self.startup_q.copy()
        self.grip_stall = None
        self.loss_streak = 0
        self.held_peak_mm = 0.0
        self.drop_streak = 0
        self.regrasp_count = 0
        self.arrival.reset()

    def reset(self, task_info: dict[str, Any]) -> None:
        self.task_info = task_info
        self.grip_gate = PhysicalGripperGate(GripperGateConfig.from_contract(task_info["robot"]))
        self._reset_state()

    # -- perception ---------------------------------------------------------------------
    def _perceive(
        self, obs: Observation
    ) -> tuple[ContainerDetection | None, list[ItemDetection], Any]:
        cam = obs.get_camera("front")
        if cam is None:
            return self.cached_bin, [], None, np.zeros((0, 3))
        pts, lab = unproject_rgbd_to_world(
            cam.depth_m, cam.rgb, cam.K, cam.T_world_optical, z_min=0.10, z_max=2.2
        )
        in_roi = (
            (pts[:, 0] >= self.roi_x[0])
            & (pts[:, 0] <= self.roi_x[1])
            & (pts[:, 1] >= self.roi_y[0])
            & (pts[:, 1] <= self.roi_y[1])
        )
        pts, lab = pts[in_roi], lab[in_roi]
        fk_pts = np.vstack([self.kin[s].link_positions(obs.q_pos[s]) for s in self.sides])
        keep = mask_robot_points(pts, fk_pts, radius_m=0.068)
        pts, lab = pts[keep], lab[keep]
        plane = fit_tilted_table_plane(pts, nominal_z=self.table_z)
        det_bin = detect_hollow_container(
            pts,
            plane,
            nominal_length_m=self.bin_L,
            nominal_width_m=self.bin_W,
            nominal_height_m=self.bin_H,
            cached_bin=self.cached_bin,
        )
        if det_bin is not None:
            self.cached_bin = det_bin
        items = detect_tabletop_items(pts, lab, plane, container=self.cached_bin)
        return self.cached_bin, items, plane, pts

    def _solve(
        self, side: str, xyz: np.ndarray, yaw: float, q_seed: np.ndarray
    ) -> np.ndarray | None:
        res = self.kin[side].solve_ik_with_radial_tilt(
            xyz, yaw, base_xy=self.base_xy[side], q_init=q_seed, radial_tilts_rad=RADIAL_TILTS_RAD
        )
        return res.q if res.success else None

    def _solve_rot(
        self, side: str, xyz: np.ndarray, rot_tgt: np.ndarray, q_seed: np.ndarray
    ) -> np.ndarray | None:
        res = self.kin[side].solve_ik(xyz, rot_tgt, q_init=q_seed)
        return res.q if res.success else None

    # -- planning -----------------------------------------------------------------------
    def _plan(self, obs: Observation) -> str:
        det_bin, items, plane, pts = self._perceive(obs)
        if det_bin is None or plane is None or not items:
            return "retry"
        item = max(items, key=lambda it: it.n_points)
        side = min(
            self.sides, key=lambda s: float(np.linalg.norm(item.center_xy - self.base_xy[s]))
        )
        self.arm = side
        self.active_item = item
        self._pts = pts
        q_cur = obs.q_pos[side]
        base = self.base_xy[side]
        ray = item.center_xy - base
        ray = ray / max(float(np.linalg.norm(ray)), 1e-6)
        perp = np.array([-ray[1], ray[0]])
        tz = float(plane.z_at(float(item.center_xy[0]), float(item.center_xy[1])))
        rim_z = tz + det_bin.rim_z_m
        floor_z = tz + self.bin_floor_t
        item_h = float(item.height_m)
        bin_yaw = float(det_bin.yaw_rad)
        slot_xy = det_bin.center_xy.copy()

        if item_h >= TALL_HEIGHT_M:
            ok = self._plan_tall(side, item, q_cur, ray, perp, tz, rim_z, floor_z, slot_xy, item_h)
        elif item_h < 0.032:
            ok = self._plan_thin_round(side, item, q_cur, ray, tz, rim_z, slot_xy, item_h)
        else:
            ok = self._plan_flat(side, item, q_cur, tz, rim_z, slot_xy, bin_yaw, item_h)
        if not ok:
            return "retry"
        self.pi = 0
        self.ti = 0
        self.phase = self.phases[0]["name"]
        self.arrival.reset(side)
        return "planned"

    def _grasp_height(self, item, tz, item_h) -> float:
        fallback = float(np.clip(0.44 * item_h, 0.048, 0.105))
        pts = getattr(self, "_pts", None)
        if pts is None or len(pts) < 60:
            return fallback
        r = np.linalg.norm(pts[:, :2] - item.center_xy, axis=1)
        z = pts[:, 2] - tz
        rmax = 0.5 * max(float(item.long_m), float(item.short_m))
        hi = 0.40 * item_h if item_h >= TALL_BOTTLE_M else 0.58 * item_h
        sel = (r < rmax * 1.15) & (z > 0.010) & (z < hi + 0.02)
        if int(sel.sum()) < 60:
            return fallback
        r, z = r[sel], z[sel]
        edges = np.linspace(0.015, hi, 13)
        best_z, best_r = None, -1.0
        for i in range(len(edges) - 1):
            m = (z >= edges[i]) & (z < edges[i + 1])
            if int(m.sum()) < 10:
                continue
            rr = float(np.percentile(r[m], 80))
            if rr > best_r:
                best_r, best_z = rr, 0.5 * (edges[i] + edges[i + 1])
        return fallback if best_z is None else float(np.clip(best_z, 0.035, 0.105))

    def _plan_tall(self, side, item, q_cur, ray, perp, tz, rim_z, floor_z, slot_xy, item_h) -> bool:
        base = self.base_xy[side]
        long_dir = np.array([math.cos(item.yaw_long_rad), math.sin(item.yaw_long_rad)])
        short_dir = np.array([-long_dir[1], long_dir[0]])
        r_ray = 0.5 * (
            item.long_m * abs(float(np.dot(long_dir, ray)))
            + item.short_m * abs(float(np.dot(short_dir, ray)))
        )
        depth = float(np.clip(0.0697 - r_ray, 0.020, 0.036))
        jaw_axis = perp
        seeds = self._flat_seeds(q_cur)
        ray_r = slot_xy - base
        ray_r = ray_r / max(float(np.linalg.norm(ray_r)), 1e-6)
        tilts = (75.0, 70.0, 65.0, 60.0, 55.0)
        zc = self._grasp_height(item, tz, item_h)
        for tilt in tilts:
            rot = make_radial_grasp_rotation(jaw_axis, math.radians(tilt), ray, jaw_axis="y")
            comp = JAW_MID_OFFSET_M * rot[:, 1]
            rise = math.cos(math.radians(tilt))
            tip_z = max(tz + 0.020, tz + zc - depth * rise)
            tip = (
                np.array(
                    [item.center_xy[0] + ray[0] * depth, item.center_xy[1] + ray[1] * depth, tip_z]
                )
                - comp
            )
            q_grasp = self._solve_multi(side, tip, rot, seeds, 0.05)
            if q_grasp is None:
                continue
            sg = [q_grasp, *seeds]
            pre = tip - np.array([ray[0] * 0.060, ray[1] * 0.060, -0.030])
            q_pre = self._solve_multi(side, pre, rot, sg, 0.03)
            if q_pre is None:
                continue
            # Joint-decoupled upward-tilt cradle lift: pure J2 with dJ5 == 0, so the light wrist
            # never snaps down ahead of the heavy shoulder (substep-0 -2g..-11g jackhammer that
            # ratchets the item out). ee_tilt rises past 90deg so gravity seats it into the palm.
            p_g, _ = self.kin[side].fk(q_grasp)
            r_g = float(np.linalg.norm(p_g[:2] - base))
            q_cradle = self._joint_reach(side, q_grasp, r_g + 0.05, tz + 0.245)
            p_c, rot_c = self.kin[side].fk(q_cradle)
            tilt_c = math.degrees(math.acos(float(np.clip(-rot_c[2, 2], -1.0, 1.0))))
            if p_c[2] < tz + 0.205 or tilt_c < 86.0:
                continue
            ray_b = slot_xy - base
            ray_b = ray_b / max(float(np.linalg.norm(ray_b)), 1e-6)
            d_j1 = math.atan2(ray_b[1], ray_b[0]) - math.atan2(ray[1], ray[0])
            d_j1 = math.atan2(math.sin(d_j1), math.cos(d_j1))
            kin = self.kin[side]
            # Pure J2 lift shortens the radial reach, so extend on J2/J3 (J5 still frozen -> no
            # opposing wrist step) out to the bin radius before the pure J1 swing.
            q_swing = q_cradle.copy()
            q_swing[0] = float(np.clip(q_cradle[0] + d_j1, kin.q_min[0], kin.q_max[0]))
            q_reach = self._joint_reach(
                side, q_swing, float(np.linalg.norm(slot_xy - base)) + 0.03, tz + 0.245
            )
            q_rel = self._joint_lift(side, q_reach, tz + 0.168, upward=False)
            q_ret = self._joint_lift(side, q_rel, tz + 0.270, upward=True)
            approach = smooth_resample_trajectory(
                np.vstack([q_cur, q_pre, q_grasp]),
                dt_s=self.dt,
                v_max=0.92 * self.max_vel,
                accel_frac=0.18,
            )
            cradle = smooth_resample_trajectory(
                np.vstack([q_grasp, q_cradle]),
                dt_s=self.dt,
                v_max=0.55 * self.max_vel,
                accel_frac=0.22,
            )
            reach = smooth_resample_trajectory(
                np.vstack([q_swing, q_reach]),
                dt_s=self.dt,
                v_max=0.50 * self.max_vel,
                accel_frac=0.22,
            )
            swing = smooth_resample_trajectory(
                np.vstack([q_cradle, q_swing]),
                dt_s=self.dt,
                v_max=0.55 * self.max_vel,
                accel_frac=0.22,
            )
            lower = smooth_resample_trajectory(
                np.vstack([q_reach, q_rel]),
                dt_s=self.dt,
                v_max=0.40 * self.max_vel,
                accel_frac=0.25,
            )
            retract = smooth_resample_trajectory(
                np.vstack([q_rel, q_ret, self.park_q]),
                dt_s=self.dt,
                v_max=0.92 * self.max_vel,
                accel_frac=0.18,
            )
            self.phases = [
                {
                    "name": "approach",
                    "kind": "traj",
                    "traj": approach,
                    "grip": self.grip_open,
                    "loaded": False,
                },
                {"name": "close", "kind": "close", "grip": 0.0, "loaded": False},
                {
                    "name": "squeeze",
                    "kind": "traj",
                    "traj": np.tile(q_grasp, (SQUEEZE_STEPS, 1)),
                    "grip": 0.0,
                    "loaded": True,
                    "guard": True,
                },
                {"name": "cradle", "kind": "traj", "traj": cradle, "grip": 0.0, "loaded": True},
                {"name": "swing", "kind": "traj", "traj": swing, "grip": 0.0, "loaded": True},
                {"name": "reach", "kind": "traj", "traj": reach, "grip": 0.0, "loaded": True},
                {"name": "lower", "kind": "traj", "traj": lower, "grip": 0.0, "loaded": True},
                {"name": "release", "kind": "release", "grip": self.grip_open, "loaded": True},
                {
                    "name": "retract",
                    "kind": "traj",
                    "traj": retract,
                    "grip": self.grip_open,
                    "loaded": False,
                },
                {
                    "name": "park",
                    "kind": "park",
                    "traj": self.park_q.reshape(1, -1),
                    "grip": self.grip_open,
                    "loaded": False,
                },
            ]
            return True
        return False

    def _joint_reach(self, side, q0, r_target, z_target):
        """Radial extension on J2/J3 only (J4/J5/J6 frozen), so no opposing wrist step is commanded."""
        kin = self.kin[side]
        base = self.base_xy[side]
        q = np.asarray(q0, dtype=np.float64).copy()
        for _ in range(160):
            p, _ = kin.fk(q)
            dxy = p[:2] - base
            r = float(np.linalg.norm(dxy))
            err = np.array([r_target - r, z_target - p[2]])
            if float(np.linalg.norm(err)) < 0.003:
                break
            jac_p, _ = kin._jacobian(p)
            u = dxy / max(r, 1e-6)
            jac_r = u @ jac_p[0:2, :]
            jac2 = np.vstack([jac_r[1:3], jac_p[2, 1:3]])
            dq = np.linalg.solve(jac2.T @ jac2 + 1e-4 * np.eye(2), jac2.T @ err)
            q[1:3] = np.clip(q[1:3] + 0.5 * dq, kin.q_min[1:3], kin.q_max[1:3])
        return q

    def _joint_lift(self, side, q0, z_target, upward=True):
        """Pure shoulder-J2 vertical move (dJ1=dJ3=dJ4=dJ5=dJ6=0): no opposing wrist step, so no
        intra-step inertial mismatch and no 50 Hz downward chatter."""
        kin = self.kin[side]
        q = np.asarray(q0, dtype=np.float64).copy()
        sgn = -1.0 if upward else 1.0
        for _ in range(500):
            p, _ = kin.fk(q)
            if (upward and p[2] >= z_target) or (not upward and p[2] <= z_target):
                break
            nxt = float(np.clip(q[1] + sgn * 0.004, kin.q_min[1], kin.q_max[1]))
            if abs(nxt - q[1]) < 1e-9:
                break
            q[1] = nxt
        return q

    def _solve_multi(self, side, pos, rot, seeds, min_margin=0.04):
        kin = self.kin[side]
        best = None
        ref = np.asarray(seeds[0], dtype=np.float64)
        for sd in seeds:
            res = kin.solve_ik(
                np.asarray(pos, dtype=np.float64),
                rot,
                q_init=np.asarray(sd, dtype=np.float64),
                max_iters=120,
            )
            if not res.success or res.limit_margin_rad < min_margin:
                continue
            score = res.limit_margin_rad - 0.03 * float(np.linalg.norm(res.q - ref))
            if best is None or score > best[0]:
                best = (score, res.q.copy())
        return best[1] if best is not None else None

    def _flat_seeds(self, q_cur):
        deg = (
            (0, 0, 0, 0, 0, 0),
            (0, 60, -60, 0, 60, 0),
            (0, 90, -30, 0, 50, 0),
            (0, 110, -25, 0, -55, 0),
            (0, 120, -45, 0, -50, 0),
            (0, 125, -90, 0, 60, 90),
            (0, 125, -90, 0, 60, -90),
        )
        return [q_cur] + [np.radians(np.asarray(s, dtype=np.float64)) for s in deg]

    def _jac_lift(self, side, q_start, xy, z_target):
        kin = self.kin[side]
        q = np.asarray(q_start, dtype=np.float64).copy()
        tgt = np.array([xy[0], xy[1], z_target])
        for _ in range(80):
            p, _ = kin.fk(q)
            err = tgt - p
            if float(np.linalg.norm(err)) < 0.003:
                break
            jac_p, _ = kin._jacobian(p)
            dq = np.linalg.solve(jac_p.T @ jac_p + 1e-4 * np.eye(6), jac_p.T @ err)
            q = np.clip(q + 0.5 * dq, kin.q_min, kin.q_max)
        return q

    def _plan_thin_round(self, side, item, q_cur, ray, tz, rim_z, slot_xy, item_h) -> bool:
        """PiPER's inner jaw wall is chamfered in z_tool=[-6,0]mm and flat vertical at <=-10mm.
        tip_z=tz+4mm puts a 22mm cylinder at item_z=-6.2mm on the outward wedge; tip_z=tz+1.2mm
        seats it at ~-10mm on the flat wall (avg_nz<0) with zero table contact. Then a short
        decoupled J2/J3 lift-and-extend + gentle pure J1 swing replaces the 37s wrist-flip carry."""
        kin = self.kin[side]
        base = self.base_xy[side]
        long_dir = np.array([math.cos(item.yaw_long_rad), math.sin(item.yaw_long_rad)])
        short_dir = np.array([-long_dir[1], long_dir[0]])
        seeds = self._flat_seeds(q_cur)
        tip_z = tz + 0.0004
        q_grasp, rot_g = None, None
        for sgn in (1.0, -1.0):
            rot = make_radial_grasp_rotation(short_dir * sgn, 0.0, ray, jaw_axis="y")
            tip = np.array([item.center_xy[0], item.center_xy[1], tip_z])
            qg = self._solve_multi(side, tip, rot, seeds, 0.05)
            if qg is not None:
                q_grasp, rot_g = qg, rot
                break
        if q_grasp is None:
            return False
        gxy, _ = kin.fk(q_grasp)
        q_hover = None
        for dh in (0.050, 0.035, 0.020):
            q_hover = self._solve_multi(
                side, np.array([gxy[0], gxy[1], tip_z + dh]), rot_g, [q_grasp, *seeds], 0.03
            )
            if q_hover is not None:
                break
        if q_hover is None:
            q_hover = q_grasp.copy()
        ray_b = slot_xy - base
        ray_b = ray_b / max(float(np.linalg.norm(ray_b)), 1e-6)
        d_j1 = math.atan2(ray_b[1], ray_b[0]) - math.atan2(ray[1], ray[0])
        d_j1 = math.atan2(math.sin(d_j1), math.cos(d_j1))
        apex = rim_z + 0.090
        r_bin = float(np.linalg.norm(slot_xy - base))
        q_ext = self._joint_reach(side, q_grasp, r_bin, apex)
        q_swing = q_ext.copy()
        q_swing[0] = float(np.clip(q_ext[0] + d_j1, kin.q_min[0], kin.q_max[0]))
        q_rel = self._joint_lift(side, q_swing, tz + 0.132, upward=False)
        q_ret = self._joint_lift(side, q_rel, tz + 0.250, upward=True)
        approach = smooth_resample_trajectory(
            np.vstack([q_cur, q_hover, q_grasp]),
            dt_s=self.dt,
            v_max=0.92 * self.max_vel,
            accel_frac=0.18,
        )
        ext = smooth_resample_trajectory(
            np.vstack([q_grasp, q_ext]), dt_s=self.dt, v_max=0.50 * self.max_vel, accel_frac=0.26
        )
        swing = smooth_resample_trajectory(
            np.vstack([q_ext, q_swing]), dt_s=self.dt, v_max=0.58 * self.max_vel, accel_frac=0.24
        )
        lower = smooth_resample_trajectory(
            np.vstack([q_swing, q_rel]), dt_s=self.dt, v_max=0.30 * self.max_vel, accel_frac=0.30
        )
        retract = smooth_resample_trajectory(
            np.vstack([q_rel, q_ret, self.park_q]),
            dt_s=self.dt,
            v_max=0.92 * self.max_vel,
            accel_frac=0.18,
        )
        self.phases = [
            {
                "name": "approach",
                "kind": "traj",
                "traj": approach,
                "grip": self.grip_open,
                "loaded": False,
            },
            {"name": "close", "kind": "close", "grip": 0.0, "loaded": False},
            {
                "name": "squeeze",
                "kind": "traj",
                "traj": np.tile(q_grasp, (SQUEEZE_STEPS, 1)),
                "grip": 0.0,
                "loaded": True,
                "guard": True,
            },
            {"name": "cradle", "kind": "traj", "traj": ext, "grip": 0.0, "loaded": True},
            {"name": "swing", "kind": "traj", "traj": swing, "grip": 0.0, "loaded": True},
            {"name": "lower", "kind": "traj", "traj": lower, "grip": 0.0, "loaded": True},
            {"name": "release", "kind": "release", "grip": self.grip_open, "loaded": True},
            {
                "name": "retract",
                "kind": "traj",
                "traj": retract,
                "grip": self.grip_open,
                "loaded": False,
            },
            {
                "name": "park",
                "kind": "park",
                "traj": self.park_q.reshape(1, -1),
                "grip": self.grip_open,
                "loaded": False,
            },
        ]
        return True

    def _plan_flat(self, side, item, q_cur, tz, rim_z, slot_xy, bin_yaw, item_h) -> bool:
        """Flat boxes: decoupled J2/J3 lift (no opposing wrist step), pure J1 swing, J2/J3 reach,
        then a pure J6 yaw to align the long axis with the bin before a pure J2 lower."""
        kin = self.kin[side]
        base = self.base_xy[side]
        long_dir = np.array([math.cos(item.yaw_long_rad), math.sin(item.yaw_long_rad)])
        short_dir = np.array([-long_dir[1], long_dir[0]])
        ray = item.center_xy - base
        ray = ray / max(float(np.linalg.norm(ray)), 1e-6)
        seeds = self._flat_seeds(q_cur)
        tip_z = tz + 0.004
        q_grasp = None
        best_m = -1.0
        for tilt in (0.0, 15.0, 20.0, 25.0):
            for sgn in (1.0, -1.0):
                rot = make_radial_grasp_rotation(
                    short_dir * sgn, math.radians(tilt), ray, jaw_axis="y"
                )
                tip = np.array([item.center_xy[0], item.center_xy[1], tip_z])
                qg = self._solve_multi(side, tip, rot, seeds, 0.05)
                if qg is None:
                    continue
                m = float(np.min(np.minimum(qg - kin.q_min, kin.q_max - qg)))
                if m > best_m:
                    best_m, q_grasp = m, qg
            if q_grasp is not None:
                break
        if q_grasp is None:
            return False
        p_g, _ = kin.fk(q_grasp)
        r_g = float(np.linalg.norm(p_g[:2] - base))
        lift_z = rim_z + 0.048
        q_lift = self._joint_reach(side, q_grasp, r_g, lift_z)
        ray_b = slot_xy - base
        ray_b = ray_b / max(float(np.linalg.norm(ray_b)), 1e-6)
        d_j1 = math.atan2(ray_b[1], ray_b[0]) - math.atan2(ray[1], ray[0])
        d_j1 = math.atan2(math.sin(d_j1), math.cos(d_j1))
        q_swing = q_lift.copy()
        q_swing[0] = float(np.clip(q_lift[0] + d_j1, kin.q_min[0], kin.q_max[0]))
        r_bin = float(np.linalg.norm(slot_xy - base))
        q_reach = self._joint_reach(side, q_swing, r_bin + 0.02, lift_z)
        # pure J6 yaw: align the carried long axis (tool_X) with the bin long axis, shortest branch
        _, rot_r = kin.fk(q_reach)
        cur = math.atan2(float(rot_r[1, 0]), float(rot_r[0, 0]))
        err = math.atan2(math.sin(bin_yaw - cur), math.cos(bin_yaw - cur))
        if err > math.pi / 2:
            err -= math.pi
        elif err < -math.pi / 2:
            err += math.pi
        q_align = q_reach.copy()
        best_e = 1e9
        for k in range(37):
            dj = -math.pi / 2 + math.pi * k / 36.0
            qt = q_reach.copy()
            qt[5] = float(np.clip(q_reach[5] + dj, kin.q_min[5], kin.q_max[5]))
            _, rot_t = kin.fk(qt)
            a = math.atan2(float(rot_t[1, 0]), float(rot_t[0, 0]))
            e = abs(math.atan2(math.sin(bin_yaw - a), math.cos(bin_yaw - a)))
            e = min(e, math.pi - e) + 0.02 * abs(dj)
            if e < best_e:
                best_e, q_align = e, qt
        rel_z = tz + 0.095
        q_rel = self._joint_lift(side, q_align, rel_z, upward=False)
        q_ret = self._joint_lift(side, q_rel, tz + 0.240, upward=True)
        approach = smooth_resample_trajectory(
            np.vstack([q_cur, q_grasp]), dt_s=self.dt, v_max=0.92 * self.max_vel, accel_frac=0.18
        )
        lift = smooth_resample_trajectory(
            np.vstack([q_grasp, q_lift]), dt_s=self.dt, v_max=0.55 * self.max_vel, accel_frac=0.22
        )
        swing = smooth_resample_trajectory(
            np.vstack([q_lift, q_swing]), dt_s=self.dt, v_max=0.55 * self.max_vel, accel_frac=0.22
        )
        reach = smooth_resample_trajectory(
            np.vstack([q_swing, q_reach]), dt_s=self.dt, v_max=0.50 * self.max_vel, accel_frac=0.22
        )
        align = smooth_resample_trajectory(
            np.vstack([q_reach, q_align]), dt_s=self.dt, v_max=0.45 * self.max_vel, accel_frac=0.25
        )
        lower = smooth_resample_trajectory(
            np.vstack([q_align, q_rel]), dt_s=self.dt, v_max=0.26 * self.max_vel, accel_frac=0.34
        )
        retract = smooth_resample_trajectory(
            np.vstack([q_rel, q_ret, self.park_q]),
            dt_s=self.dt,
            v_max=0.92 * self.max_vel,
            accel_frac=0.18,
        )
        self.phases = [
            {
                "name": "approach",
                "kind": "traj",
                "traj": approach,
                "grip": self.grip_open,
                "loaded": False,
            },
            {"name": "close", "kind": "close", "grip": 0.0, "loaded": False},
            {
                "name": "squeeze",
                "kind": "traj",
                "traj": np.tile(q_grasp, (SQUEEZE_STEPS, 1)),
                "grip": 0.0,
                "loaded": True,
                "guard": True,
            },
            {"name": "cradle", "kind": "traj", "traj": lift, "grip": 0.0, "loaded": True},
            {"name": "swing", "kind": "traj", "traj": swing, "grip": 0.0, "loaded": True},
            {"name": "reach", "kind": "traj", "traj": reach, "grip": 0.0, "loaded": True},
            {"name": "align", "kind": "traj", "traj": align, "grip": 0.0, "loaded": True},
            {"name": "lower", "kind": "traj", "traj": lower, "grip": 0.0, "loaded": True},
            {"name": "release", "kind": "release", "grip": self.grip_open, "loaded": True},
            {
                "name": "retract",
                "kind": "traj",
                "traj": retract,
                "grip": self.grip_open,
                "loaded": False,
            },
            {
                "name": "park",
                "kind": "park",
                "traj": self.park_q.reshape(1, -1),
                "grip": self.grip_open,
                "loaded": False,
            },
        ]
        return True

    # -- execution ----------------------------------------------------------------------
    def _idle(self) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        jt = {s: self.startup_q.copy() for s in self.sides if s != self.arm}
        gt = {s: self.grip_open for s in self.sides if s != self.arm}
        return jt, gt

    def _emit(
        self,
        q: np.ndarray,
        grip: float,
        phase: str,
        status: str,
        *,
        done: bool = False,
        hold: bool = False,
    ) -> Action:
        jt, gt = self._idle()
        jt[self.arm] = np.asarray(q, dtype=np.float64)
        gt[self.arm] = float(grip)
        return Action(
            joint_targets=jt,
            gripper_targets=gt,
            hold=hold,
            done=done,
            metadata={"phase": phase, "arm": self.arm, "status": status},
        )

    def _merge_carry_phases(self) -> None:
        """Join the loaded transport segments (cradle, swing, reach, align) into one continuous
        trajectory through their end points, so the arm does not brake to a stop and wait for
        arrival between them. Approach, squeeze, lower, release and retract are unchanged."""
        out: list[dict] = []
        run: list[dict] = []

        def flush() -> None:
            if len(run) >= 2:
                wps = np.vstack([run[0]["traj"][0]] + [ph["traj"][-1] for ph in run])
                traj = _blend_through(wps, self.dt, CARRY_V_FRAC * self.max_vel)
                out.append(
                    {"name": "carry", "kind": "traj", "traj": traj, "grip": 0.0, "loaded": True}
                )
            else:
                out.extend(run)
            run.clear()

        for ph in self.phases:
            if ph["kind"] == "traj" and ph["name"] in CARRY_PHASES and not ph.get("guard"):
                run.append(ph)
            else:
                flush()
                out.append(ph)
        flush()
        self.phases = out
        self.phase = self.phases[0]["name"]

    def _advance(self, obs: Observation) -> None:
        self.pi += 1
        self.ti = 0
        self.arrival.reset(self.arm)
        if self.pi >= len(self.phases):
            self.phase = "scan"
            return
        ph = self.phases[self.pi]
        self.phase = ph["name"]
        now = float(obs.sim_time_s)
        g = float(obs.gripper_pos.get(self.arm, self.grip_open))
        if ph["kind"] == "close":
            self.grip_gate.begin_close(self.arm, g, now)
        elif ph["kind"] == "release":
            self.grip_gate.begin_release(self.arm, g, now)

    def _abort_drop(self, side, g_meas, now):
        """Encoder collapse over the bin means the item already fell in: open jaws in place with
        zero downward travel, then retract up. Continuing to lower closed jaws crushes it."""
        q_now = self.q_hold.copy()
        p_now, _ = self.kin[side].fk(q_now)
        q_up = self._joint_lift(side, q_now, float(p_now[2]) + 0.130, upward=True)
        self.phases = [
            {"name": "release", "kind": "release", "grip": self.grip_open, "loaded": True},
            {
                "name": "retract",
                "kind": "traj",
                "traj": smooth_resample_trajectory(
                    np.vstack([q_now, q_up, self.park_q]),
                    dt_s=self.dt,
                    v_max=0.92 * self.max_vel,
                    accel_frac=0.18,
                ),
                "grip": self.grip_open,
                "loaded": False,
            },
            {
                "name": "park",
                "kind": "park",
                "traj": self.park_q.reshape(1, -1),
                "grip": self.grip_open,
                "loaded": False,
            },
        ]
        self.pi = 0
        self.ti = 0
        self.phase = "release"
        self.drop_streak = 0
        self.held_peak_mm = 0.0
        self.q_hold = q_now
        self.arrival.reset(side)
        self.grip_gate.begin_release(side, g_meas, now)
        g_cmd, _, _ = self.grip_gate.step_release(side, g_meas, now, self.dt)
        return self._emit(q_now, g_cmd, "release", "drop_guard_open_in_place")

    def act(self, obs: Observation) -> Action:
        side = self.arm
        q_meas = obs.q_pos[side]
        q_vel = obs.q_vel[side]
        g_meas = float(obs.gripper_pos.get(side, self.grip_open))
        now = float(obs.sim_time_s)

        if self.phase == "scan":
            self.scan_tries += 1
            if self.scan_tries % 25 != 1:
                return self._emit(self.q_hold, self.grip_open, "scan", "cooldown")
            status = self._plan(obs)
            if status == "planned":
                self._merge_carry_phases()
                ph = self.phases[0]
                q0 = ph["traj"][0] if ph["kind"] == "traj" else q_meas
                self.q_hold = np.asarray(q0, dtype=np.float64).copy()
                self.ti = 1 if ph["kind"] == "traj" else 0
                return self._emit(q0, ph["grip"], self.phase, "planned")
            return self._emit(self.q_hold, self.grip_open, "scan", status)

        ph = self.phases[self.pi]
        kind = ph["name"]
        if ph["loaded"]:
            self.held_peak_mm = max(self.held_peak_mm, g_meas * 1000.0)
            if kind in ("reach", "lower") and self.held_peak_mm >= 15.0 and g_meas * 1000.0 < 5.0:
                self.drop_streak += 1
                if self.drop_streak >= 4:
                    return self._abort_drop(side, g_meas, now)
            else:
                self.drop_streak = 0
        if ph["kind"] == "close":
            g_cmd, closed, note = self.grip_gate.step_close(
                side,
                g_meas,
                now,
                self.dt,
                item_height_m=float(self.active_item.height_m) if self.active_item else None,
            )
            self.g_cmd = g_cmd
            if closed:
                self._advance(obs)
            return self._emit(self.q_hold, g_cmd, kind, note)
        if ph["kind"] == "release":
            g_cmd, released, note = self.grip_gate.step_release(side, g_meas, now, self.dt)
            self.g_cmd = g_cmd
            if released:
                self._advance(obs)
            return self._emit(self.q_hold, g_cmd, kind, note)

        traj = ph["traj"]
        if self.ti < len(traj):
            q_out = traj[self.ti]
            self.ti += 1
            self.q_hold = q_out.copy()
            self.g_cmd = ph["grip"]
            return self._emit(q_out, self.g_cmd, kind, f"stream({self.ti}/{len(traj)})")
        # segment exhausted: wait for physical arrival before advancing
        q_goal = traj[-1]
        arrived, note = self.arrival.check(side, q_meas, q_goal, q_vel, now, loaded=ph["loaded"])
        if ph["kind"] == "park":
            grip_ok = self.grip_gate.is_physically_open(g_meas)
            if arrived and grip_ok:
                return self._emit(
                    self.park_q, self.grip_open, "done", "parked_and_open", done=True, hold=True
                )
            return self._emit(q_goal, self.grip_open, kind, note if not arrived else "wait_open")
        if arrived:
            self._advance(obs)
            nxt = self.phases[self.pi] if self.pi < len(self.phases) else None
            if nxt is not None and nxt["kind"] == "traj":
                self.ti = 1
                return self._emit(nxt["traj"][0], nxt["grip"], nxt["name"], "blend")
        return self._emit(q_goal, ph["grip"], kind, note)


def build_policy(task_info: dict[str, Any]) -> PolicyBase:
    return PiperPickBinPolicy(task_info)
