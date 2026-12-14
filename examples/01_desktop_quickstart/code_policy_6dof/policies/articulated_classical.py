"""Reference zero-privilege 6-DOF articulated-arm PickBin policy using `r2s2r.policies.code_policy.classical`.

Copy & adapt this pattern for ANY 5/6/7-DOF single-arm or dual-arm robot:
  1. `MuJoCoArmKinematics` loads ONLY the robot-only MJCF (`assets/arm_6dof_robot.xml`) -> zero scene privilege.
  2. `verify_tool_geometry()` confirms exact tool axes & pinch offset from FK at startup.
  3. `perception.py` detects container + items from calibrated RGB-D with FK robot-link point masking.
  4. `sample_diverse_bin_slots()` + `verify_release_clears_container()` pick collision-free interior slots.
  5. `JointArrivalMonitor` + `PhysicalGripperGate` + `EmptyTableGuard` guarantee deadlock-free arrival
     under PD droop, decisive clamping/release under finite jaw speeds, full tabletop clearing, and clean park.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from r2s2r.policies.code_policy.classical import (
    ContainerDetection,
    EmptyTableGuard,
    GripperGateConfig,
    ItemDetection,
    JointArrivalMonitor,
    MuJoCoArmKinematics,
    PhysicalGripperGate,
    detect_hollow_container,
    detect_tabletop_items,
    fit_tilted_table_plane,
    mask_robot_points,
    payload_carry_speed,
    sample_diverse_bin_slots,
    unproject_rgbd_to_world,
    verify_release_clears_container,
)
from r2s2r.policies.code_policy.interfaces import Action, Observation, PolicyBase


class Articulated6DOFClassicalPolicy(PolicyBase):
    """Zero-privilege, contract-driven 6-DOF articulated PickBin reference policy."""

    SIDE = "right"

    def __init__(self, task_info: dict[str, Any]):
        self.task_info = task_info
        robot = task_info["robot"]
        self.dt = 1.0 / float(task_info["policy_io"]["control_hz"])
        self.park_q = np.radians(np.asarray(robot["park_rest_q_deg"], dtype=np.float64))
        self.base_xy = np.asarray(robot["base_poses_world_m"][self.SIDE][:2], dtype=np.float64)
        self.max_vel = float(robot["max_joint_vel_rad_s"])
        self.grip_open_m = float(robot["gripper"]["max_opening_m"])

        # Resolve robot-only MJCF path (works both in task_dir and inside frozen bundles).
        kin_path = Path(robot.get("kinematics_model_abspath") or robot["kinematics_model_path"])
        if not kin_path.is_file():
            kin_path = Path(__file__).resolve().parents[1] / "assets" / "arm_6dof_robot.xml"
        self.kin = MuJoCoArmKinematics(
            kin_path,
            joint_names=[f"right_j{i}" for i in range(1, 7)],
            ee_site="right_pinch",
            arm_body_names=[
                "right_base",
                "right_link1",
                "right_link2",
                "right_link3",
                "right_link4",
                "right_link5",
                "right_link6",
                "right_finger_l",
                "right_finger_r",
            ],
        )
        self.tool_info = self.kin.verify_tool_geometry(self.park_q)

        c_cfg = task_info["assets"]["containers"][0]
        self.bin_L = float(c_cfg["outer_length_m"])
        self.bin_W = float(c_cfg["outer_width_m"])
        self.bin_H = float(c_cfg["height_m"])
        self.bin_wall_t = float(c_cfg.get("wall_thickness_m", 0.003))
        self.bin_floor_t = float(c_cfg.get("floor_thickness_m", 0.003))

        roi = task_info["task"]["workspace_roi"]
        self.roi_x = tuple(float(v) for v in roi["x_m"])
        self.roi_y = tuple(float(v) for v in roi["y_m"])

        self.arrival = JointArrivalMonitor()
        self.grip_gate = PhysicalGripperGate(GripperGateConfig.from_contract(robot))
        self.empty_guard = EmptyTableGuard(confirm_frames=2)

        self.phase = "scan"
        self.cached_bin: ContainerDetection | None = None
        self.placed_xys: list[np.ndarray] = []
        self.active_item: ItemDetection | None = None
        self.q_goal = self.park_q.copy()
        self.q_cmd = self.park_q.copy()
        self.g_cmd = self.grip_open_m
        self.waypoints: list[tuple[str, np.ndarray, bool]] = []
        self.release_slot_xy = np.zeros(2, dtype=np.float64)
        self.release_z = 0.055
        self.transit_z = 0.21
        self.grasp_yaw = 0.0

    def reset(self, task_info: dict[str, Any]) -> None:
        self.task_info = task_info
        self.arrival.reset()
        self.empty_guard.reset()
        self.grip_gate = PhysicalGripperGate(GripperGateConfig.from_contract(task_info["robot"]))
        self.phase = "scan"
        self.cached_bin = None
        self.placed_xys = []
        self.active_item = None
        self.q_goal = self.park_q.copy()
        self.q_cmd = self.park_q.copy()
        self.g_cmd = self.grip_open_m
        self.waypoints = []

    def _perceive(
        self, obs: Observation
    ) -> tuple[ContainerDetection | None, list[ItemDetection], np.ndarray, Any]:
        cam = obs.get_camera("front")
        if cam is None:
            return self.cached_bin, [], np.zeros((0, 3)), None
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
        fk_pts = self.kin.link_positions(obs.q_pos[self.SIDE])
        keep = mask_robot_points(pts, fk_pts, radius_m=0.068)
        pts, lab = pts[keep], lab[keep]
        plane = fit_tilted_table_plane(pts, nominal_z=0.0)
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
        return self.cached_bin, items, pts, plane

    def _solve_pose(self, xyz: np.ndarray, yaw: float, q_seed: np.ndarray) -> np.ndarray | None:
        res = self.kin.solve_ik_with_radial_tilt(
            xyz,
            yaw,
            base_xy=self.base_xy,
            q_init=q_seed,
            tool_z_points_down=True,
        )
        return res.q if res.success else None

    def _step_toward_goal(self, q_goal: np.ndarray, speed_rad_s: float) -> np.ndarray:
        step_lim = speed_rad_s * self.dt
        self.q_cmd = self.q_cmd + np.clip(q_goal - self.q_cmd, -step_lim, step_lim)
        return self.q_cmd.copy()

    def _plan_pick_and_place(self, obs: Observation) -> str:
        det_bin, items, pts, plane = self._perceive(obs)
        if det_bin is None or plane is None:
            return "retry"
        if not items:
            return "empty"

        # Try nearest tabletop items and diverse wall-verified container slots cleanly.
        items.sort(key=lambda it: float(np.linalg.norm(it.center_xy - self.base_xy)))
        q_cur = obs.q_pos[self.SIDE]

        for item in items:
            slots = sample_diverse_bin_slots(
                pts,
                plane,
                det_bin,
                item_long_m=item.long_m,
                item_short_m=item.short_m,
                item_height_m=item.height_m,
                remaining_items=len(items),
                placed_world_xys=self.placed_xys,
                floor_thickness_m=self.bin_floor_t,
                wall_thickness_m=self.bin_wall_t,
            )
            valid_slots = []
            for cand in slots:
                rel_xyz = np.array(
                    [cand.world_xy[0], cand.world_xy[1], cand.release_z_m + 0.015], dtype=np.float64
                )
                ok, _ = verify_release_clears_container(
                    det_bin,
                    release_world_xyz=rel_xyz,
                    grasp_yaw_rad=det_bin.yaw_rad,
                    open_gap_m=self.grip_open_m,
                    item_long_m=item.long_m,
                    item_short_m=item.short_m,
                    wall_thickness_m=self.bin_wall_t,
                )
                if ok:
                    valid_slots.append(cand)
            if not valid_slots:
                valid_slots = slots[:4]

            grasp_z = max(
                0.018,
                plane.z_at(float(item.center_xy[0]), float(item.center_xy[1]))
                + 0.50 * item.height_m,
            )
            hover_z = max(grasp_z + 0.13, self.bin_H + 0.11)

            q_hover = self._solve_pose(
                np.array([item.center_xy[0], item.center_xy[1], hover_z]), item.yaw_long_rad, q_cur
            )
            if q_hover is None:
                continue
            q_grasp = self._solve_pose(
                np.array([item.center_xy[0], item.center_xy[1], grasp_z]),
                item.yaw_long_rad,
                q_hover,
            )
            if q_grasp is None:
                continue

            for chosen_slot in valid_slots[:6]:
                transit_z = max(chosen_slot.transit_z_m, self.bin_H + 0.13)
                release_z = max(chosen_slot.release_z_m + 0.012, self.bin_floor_t + 0.040)
                q_lift = self._solve_pose(
                    np.array([item.center_xy[0], item.center_xy[1], transit_z]),
                    item.yaw_long_rad,
                    q_grasp,
                )
                if q_lift is None:
                    continue
                q_above_bin = self._solve_pose(
                    np.array([chosen_slot.world_xy[0], chosen_slot.world_xy[1], transit_z]),
                    det_bin.yaw_rad,
                    q_lift,
                )
                if q_above_bin is None:
                    continue
                q_lower = self._solve_pose(
                    np.array([chosen_slot.world_xy[0], chosen_slot.world_xy[1], release_z]),
                    det_bin.yaw_rad,
                    q_above_bin,
                )
                if q_lower is None:
                    continue

                self.active_item = item
                self.release_slot_xy = chosen_slot.world_xy.copy()
                self.waypoints = [
                    ("hover", q_hover, True),
                    ("descend", q_grasp, False),
                    ("close", q_grasp, False),
                    ("lift", q_lift, True),
                    ("transit", q_above_bin, True),
                    ("lower", q_lower, False),
                    ("release", q_lower, False),
                    ("retract", q_above_bin, True),
                    ("return_park", self.park_q.copy(), False),
                ]
                self.phase = self.waypoints[0][0]
                self.q_goal = self.waypoints[0][1].copy()
                self.q_cmd = q_cur.copy()
                self.arrival.reset(self.SIDE)
                return "planned"
        return "retry"

    def act(self, obs: Observation) -> Action:
        q_meas = obs.q_pos[self.SIDE]
        q_vel = obs.q_vel[self.SIDE]
        g_meas = float(obs.gripper_pos.get(self.SIDE, self.grip_open_m))
        now_s = float(obs.sim_time_s)

        if self.phase == "scan":
            plan_status = self._plan_pick_and_place(obs)
            if plan_status == "planned":
                self.empty_guard.update(1, retiring_arms_active=False)
                return self._emit(q_meas, self.grip_open_m, phase=self.phase, status="planned")
            # Only increment empty_views when tabletop is genuinely empty (never on transient retry/occlusion).
            if plan_status == "empty" and self.empty_guard.update(0, retiring_arms_active=False):
                self.phase = "final_park"
                self.q_goal = self.park_q.copy()
                self.q_cmd = q_meas.copy()
                self.arrival.reset(self.SIDE)
            return self._emit(
                self.park_q.copy(), self.grip_open_m, phase="scan", status=plan_status
            )

        if self.phase == "final_park":
            self.g_cmd = self.grip_open_m
            q_out = self._step_toward_goal(self.park_q, self.max_vel)
            arrived, note = self.arrival.check(
                self.SIDE, q_meas, self.park_q, q_vel, now_s, loaded=False
            )
            grip_ok = self.grip_gate.is_physically_open(g_meas)
            if arrived and grip_ok:
                return Action(
                    joint_targets={self.SIDE: self.park_q.copy()},
                    gripper_targets={self.SIDE: self.grip_open_m},
                    hold=True,
                    done=True,
                    metadata={"phase": "done", "arm": self.SIDE, "status": "parked_and_open"},
                )
            return self._emit(
                q_out, self.g_cmd, phase="final_park", status=note if not arrived else "wait_open"
            )

        phase_name, q_tgt, is_via = self.waypoints[0]
        self.phase = phase_name

        if phase_name == "close":
            item_h = self.active_item.height_m if self.active_item is not None else 0.05
            g_cmd, closed, note = self.grip_gate.step_close(
                self.SIDE, g_meas, now_s, self.dt, item_height_m=item_h
            )
            self.g_cmd = g_cmd
            if closed:
                self._advance_waypoint(q_meas, g_meas, now_s)
            return self._emit(q_tgt.copy(), self.g_cmd, phase="close", status=note)

        if phase_name == "release":
            g_cmd, released, note = self.grip_gate.step_release(self.SIDE, g_meas, now_s, self.dt)
            self.g_cmd = g_cmd
            if released:
                self.placed_xys.append(self.release_slot_xy.copy())
                self._advance_waypoint(q_meas, g_meas, now_s)
            return self._emit(q_tgt.copy(), self.g_cmd, phase="release", status=note)

        carrying = phase_name in ("lift", "transit", "lower")
        near_contact = phase_name in ("descend", "lower")
        item_h = self.active_item.height_m if self.active_item is not None else 0.05
        speed = payload_carry_speed(
            self.max_vel, carrying=carrying, item_height_m=item_h, near_contact=near_contact
        )
        if phase_name in ("hover", "descend", "retract", "return_park"):
            self.g_cmd = self.grip_open_m

        q_out = self._step_toward_goal(q_tgt, speed)
        arrived, note = self.arrival.check(
            self.SIDE, q_meas, q_tgt, q_vel, now_s, loaded=carrying, is_via_point=is_via
        )
        if arrived:
            self._advance_waypoint(q_meas, g_meas, now_s)
        return self._emit(q_out, self.g_cmd, phase=phase_name, status=note)

    def _advance_waypoint(self, q_meas: np.ndarray, g_meas: float, now_s: float) -> None:
        self.waypoints.pop(0)
        self.arrival.reset(self.SIDE)
        if not self.waypoints:
            self.phase = "scan"
            self.active_item = None
            return
        nxt = self.waypoints[0][0]
        self.phase = nxt
        self.q_goal = self.waypoints[0][1].copy()
        self.q_cmd = q_meas.copy()
        if nxt == "close":
            self.grip_gate.begin_close(self.SIDE, g_meas, now_s)
        elif nxt == "release":
            self.grip_gate.begin_release(self.SIDE, g_meas, now_s)

    def _emit(self, q_target: np.ndarray, grip_target: float, *, phase: str, status: str) -> Action:
        return Action(
            joint_targets={self.SIDE: q_target},
            gripper_targets={self.SIDE: float(grip_target)},
            hold=False,
            done=False,
            metadata={"phase": phase, "arm": self.SIDE, "status": status},
        )


def build_policy(task_info: dict[str, Any]) -> PolicyBase:
    return Articulated6DOFClassicalPolicy(task_info)
