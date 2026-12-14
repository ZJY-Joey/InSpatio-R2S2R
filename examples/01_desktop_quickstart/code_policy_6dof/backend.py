"""100% open-source procedural 6-DOF articulated-arm MuJoCo TaskBackend using `sim_helpers.py` & `LazyCameraMap`."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

if (
    "MUJOCO_GL" not in os.environ
    and sys.platform.startswith("linux")
    and not os.environ.get("DISPLAY")
):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco

from r2s2r.code_policy.sim_helpers import (
    ActuatorFidelitySimulator,
    HardwareFidelityConfig,
    check_container_safety,
    check_end_of_episode_park,
    is_cleanly_inside_container,
)
from r2s2r.policies.code_policy.interfaces import (
    Action,
    CameraFrame,
    EpisodeResult,
    LazyCameraMap,
    Observation,
    TaskBackend,
)


class Articulated6DOFPickBinBackend(TaskBackend):
    """Real 6-DOF revolute arm PickBin backend with rate-limited gripper, physical ceiling, and droop perturbations."""

    ITEM_BODIES = ("item_red_box", "item_green_box")

    def __init__(self, task_dir: Path, contract: dict[str, Any]):
        self.task_dir = task_dir.resolve()
        self.contract = contract
        xml_path = (self.task_dir / contract["robot"]["model_path"]).resolve()
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=240, width=320)

        self._dt = 1.0 / float(contract["policy_io"]["control_hz"])
        self._substeps = max(1, round(self._dt / float(self.model.opt.timestep)))
        self._max_vel = float(contract["robot"]["max_joint_vel_rad_s"])
        self._park_q = np.radians(
            np.asarray(contract["robot"]["park_rest_q_deg"], dtype=np.float64)
        )
        self._grip_max_m = float(contract["robot"]["gripper"]["max_opening_m"])

        jnames = [f"right_j{i}" for i in range(1, 7)]
        anames = [f"act_right_j{i}" for i in range(1, 7)]
        self._jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jnames]
        self._qadr = [int(self.model.jnt_qposadr[j]) for j in self._jids]
        self._vadr = [int(self.model.jnt_dofadr[j]) for j in self._jids]
        self._aids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in anames
        ]
        self._gl_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_grip_l")
        self._gr_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_grip_r")
        self._gl_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_right_gl")
        self._gr_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_right_gr")

        self._cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        self._bin_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bin_shallow")
        self._bin_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bin_free")
        self._item_bids = {
            n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.ITEM_BODIES
        }
        self._item_jids = {
            "item_red_box": mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, "item_red_free"
            ),
            "item_green_box": mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, "item_green_free"
            ),
        }
        self._item_half_h = {"item_red_box": 0.030, "item_green_box": 0.028}

        self._rng = np.random.default_rng(0)
        self._regime = "nominal_pickbin"
        self._seed = 0
        self._step_idx = 0
        self._bin_init_pos = np.array([0.14, 0.02, 0.0], dtype=np.float64)
        self._fidelity = ActuatorFidelitySimulator(["right"])
        self._cmd_q = self._park_q.copy()

    def task_info(self) -> dict[str, Any]:
        robot_info = dict(self.contract["robot"])
        robot_info["kinematics_model_abspath"] = str(
            (self.task_dir / self.contract["robot"]["kinematics_model_path"]).resolve()
        )
        return {
            "project_name": self.contract["project"]["name"],
            "robot": robot_info,
            "sensors": self.contract["sensors"],
            "policy_io": self.contract["policy_io"],
            "task": self.contract["task"],
            "assets": self.contract["assets"],
        }

    def list_regimes(self, split: str) -> dict[str, list[int]]:
        key = "dev_regimes" if split == "dev" else "sealed_regimes"
        return {k: [int(s) for s in v] for k, v in self.contract["evaluation"][key].items()}

    def _set_free(self, jid: int, xyz: list[float], yaw: float = 0.0) -> None:
        adr = int(self.model.jnt_qposadr[jid])
        self.data.qpos[adr : adr + 3] = xyz
        self.data.qpos[adr + 3 : adr + 7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]

    def reset(self, regime: str, seed: int) -> Observation:
        self._regime = regime
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._step_idx = 0
        mujoco.mj_resetData(self.model, self.data)

        # In sim2real_perturbed, enable realistic hardware non-idealities (finite jaw rate, physical max < cmd max, wrist droop)!
        perturbed = regime == "sim2real_perturbed"
        self._fidelity = ActuatorFidelitySimulator(
            ["right"],
            HardwareFidelityConfig(
                grip_speed_m_s=0.055 if perturbed else 0.14,
                physical_max_opening_m=0.0875 if perturbed else self._grip_max_m,
                unloaded_droop_rad=math.radians(1.0) if perturbed else 0.0,
                loaded_droop_rad=math.radians(2.2) if perturbed else 0.0,
                droop_joint_indices=(4,) if perturbed else (),
            ),
        )
        init_grip = 0.0875 if perturbed else self._grip_max_m
        self._fidelity.reset({"right": init_grip})

        self._cmd_q = self._park_q.copy()
        for q_i, adr, aid in zip(self._park_q, self._qadr, self._aids, strict=False):
            self.data.qpos[adr] = q_i
            self.data.ctrl[aid] = q_i
        half_g = 0.5 * init_grip
        self.data.qpos[int(self.model.jnt_qposadr[self._gl_jid])] = half_g
        self.data.qpos[int(self.model.jnt_qposadr[self._gr_jid])] = half_g
        self.data.ctrl[self._gl_aid] = half_g
        self.data.ctrl[self._gr_aid] = half_g

        bx = 0.14 + float(self._rng.uniform(-0.02, 0.02))
        by = 0.02 + float(self._rng.uniform(-0.02, 0.02))
        self._bin_init_pos = np.array([bx, by, 0.0], dtype=np.float64)
        self._set_free(self._bin_jid, [bx, by, 0.0], yaw=float(self._rng.uniform(-0.05, 0.05)))

        rx = -0.13 + float(self._rng.uniform(-0.025, 0.025))
        ry = -0.05 + float(self._rng.uniform(-0.02, 0.02))
        gx = -0.15 + float(self._rng.uniform(-0.025, 0.025))
        gy = 0.08 + float(self._rng.uniform(-0.02, 0.02))
        self._set_free(
            self._item_jids["item_red_box"],
            [rx, ry, 0.030],
            yaw=float(self._rng.uniform(-0.4, 0.4)),
        )
        self._set_free(
            self._item_jids["item_green_box"],
            [gx, gy, 0.028],
            yaw=float(self._rng.uniform(-0.4, 0.4)),
        )

        mujoco.mj_forward(self.model, self.data)
        for _ in range(25):
            mujoco.mj_step(self.model, self.data)
        return self._make_obs()

    def _render_front(self) -> CameraFrame:
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera="front")
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera="front")
        depth = self.renderer.render().astype(np.float32).copy()
        self.renderer.disable_depth_rendering()

        if self._regime == "sim2real_perturbed":
            valid = np.isfinite(depth) & (depth > 0.05) & (depth < 2.0)
            depth[valid] += self._rng.normal(0.0, 0.0012, size=int(np.sum(valid))).astype(
                np.float32
            )

        h, w = rgb.shape[:2]
        fovy_rad = math.radians(float(self.model.cam_fovy[self._cam_id]))
        fy = 0.5 * h / math.tan(0.5 * fovy_rad)
        kmat = np.array([[fy, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rot_gl = self.data.cam_xmat[self._cam_id].reshape(3, 3)
        rot_cv = rot_gl @ np.diag([1.0, -1.0, -1.0])
        world_from_cam = np.eye(4, dtype=np.float64)
        world_from_cam[:3, :3] = rot_cv
        world_from_cam[:3, 3] = self.data.cam_xpos[self._cam_id]
        return CameraFrame(
            name="front", rgb=rgb, depth_m=depth, K=kmat, T_world_optical=world_from_cam
        )

    def _measured_grip_m(self) -> float:
        gl = float(self.data.qpos[int(self.model.jnt_qposadr[self._gl_jid])])
        gr = float(self.data.qpos[int(self.model.jnt_qposadr[self._gr_jid])])
        return max(0.0, gl + gr)

    def _make_obs(self) -> Observation:
        q_raw = np.array([self.data.qpos[a] for a in self._qadr], dtype=np.float64)
        v_raw = np.array([self.data.qvel[a] for a in self._vadr], dtype=np.float64)
        g_meas = self._measured_grip_m()
        carrying = g_meas < 0.065 and g_meas > 0.015
        q_obs = self._fidelity.apply_droop_to_observed_q(q_raw, carrying=carrying)
        return Observation(
            step=self._step_idx,
            sim_time_s=self._step_idx * self._dt,
            q_pos={"right": q_obs},
            q_vel={"right": v_raw},
            gripper_pos={"right": g_meas},
            cameras=LazyCameraMap({"front": self._render_front}),
        )

    def step(self, action: Action) -> tuple[Observation, bool]:
        self._step_idx += 1
        if not action.hold and "right" in action.joint_targets:
            q_req = np.asarray(action.joint_targets["right"], dtype=np.float64).reshape(-1)
            max_step = self._max_vel * self._dt
            self._cmd_q = self._cmd_q + np.clip(q_req - self._cmd_q, -max_step, max_step)
            for q_i, aid in zip(self._cmd_q, self._aids, strict=False):
                self.data.ctrl[aid] = float(q_i)
        if "right" in action.gripper_targets:
            g_cmd = float(action.gripper_targets["right"])
            g_phys = self._fidelity.step_gripper(
                "right", g_cmd, self._dt, max_cmd_m=self._grip_max_m
            )
            half_g = 0.5 * g_phys
            self.data.ctrl[self._gl_aid] = half_g
            self.data.ctrl[self._gr_aid] = half_g

        for _ in range(self._substeps):
            mujoco.mj_step(self.model, self.data)
        return self._make_obs(), bool(action.done)

    def grade(self) -> EpisodeResult:
        # Post-settle window
        for _ in range(80):
            mujoco.mj_step(self.model, self.data)

        bin_pos = self.data.xpos[self._bin_bid].copy()
        bin_rot = self.data.xmat[self._bin_bid].reshape(3, 3)
        bin_yaw = math.atan2(bin_rot[1, 0], bin_rot[0, 0])
        c_cfg = self.contract["assets"]["containers"][0]

        violations = check_container_safety(
            current_pos_xyz=bin_pos,
            expected_pos_xyz=self._bin_init_pos,
            up_vector_world=bin_rot[:, 2],
            max_tilt_deg=15.0,
            max_shift_m=0.045,
        )

        inside_cnt = 0
        fail_notes: list[str] = []
        for name, bid in self._item_bids.items():
            pos = self.data.xpos[bid].copy()
            ok, reason = is_cleanly_inside_container(
                item_pos_xyz=pos,
                item_bottom_z_m=float(pos[2]) - self._item_half_h[name],
                container_center_xyz=bin_pos,
                container_yaw_rad=bin_yaw,
                container_length_m=float(c_cfg["outer_length_m"]),
                container_width_m=float(c_cfg["outer_width_m"]),
                container_height_m=float(c_cfg["height_m"]),
                wall_thickness_m=float(c_cfg["wall_thickness_m"]),
                floor_thickness_m=float(c_cfg["floor_thickness_m"]),
            )
            if ok:
                inside_cnt += 1
            else:
                fail_notes.append(f"{name}:{reason}")
                if reason == "stack_or_rim_straddle":
                    violations.append(f"rim_straddle:{name}")

        obs_end = self._make_obs()
        park_ok, park_issues = check_end_of_episode_park(
            q_pos=obs_end.q_pos,
            gripper_pos=obs_end.gripper_pos,
            contract=self.contract,
            max_joint_err_deg=6.0,
            min_open_ratio=0.85,
        )
        if not park_ok:
            fail_notes.extend(park_issues)

        safety_passed = len(violations) == 0
        success = (inside_cnt == len(self.ITEM_BODIES)) and safety_passed and park_ok
        return EpisodeResult(
            regime=self._regime,
            split="",
            seed=self._seed,
            success=success,
            subgoals_completed=inside_cnt,
            subgoals_total=len(self.ITEM_BODIES),
            safety_passed=safety_passed,
            safety_violations=violations,
            metrics={
                "park_ok": 1.0 if park_ok else 0.0,
                "final_grip_mm": round(obs_end.gripper_pos["right"] * 1000.0, 1),
            },
            failure_reason=", ".join(fail_notes),
        )

    def close(self) -> None:
        self.renderer.close()
