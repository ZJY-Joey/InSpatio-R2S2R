"""100% open-source procedural MuJoCo dual-arm PickBin TaskBackend with hidden post-settle judge."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Ensure headless Linux EGL works automatically if MUJOCO_GL is unset (never force EGL on macOS/Windows!)
if (
    "MUJOCO_GL" not in os.environ
    and sys.platform.startswith("linux")
    and not os.environ.get("DISPLAY")
):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco

from r2s2r.policies.code_policy.interfaces import (
    Action,
    CameraFrame,
    EpisodeResult,
    LazyCameraMap,
    Observation,
    TaskBackend,
)


class DualArmPickBinDemoBackend(TaskBackend):
    """MuJoCo dual-arm tabletop PickBin backend with realistic RGB-D rendering, D435 noise, and dynamic bin shift."""

    ITEM_BODIES = ("item_can", "item_carton", "item_flat_bar", "item_long_box")

    def __init__(self, task_dir: Path, contract: dict[str, Any]):
        self.task_dir = task_dir.resolve()
        self.contract = contract
        xml_path = (self.task_dir / contract["robot"]["model_path"]).resolve()
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=240, width=320)

        self._sides = list(contract["robot"]["sides"])
        self._dt = 1.0 / float(contract["policy_io"]["control_hz"])
        self._substeps = max(1, round(self._dt / float(self.model.opt.timestep)))
        self._max_vel = float(contract["robot"]["max_joint_vel_rad_s"])
        self._park_poses = {
            s: np.asarray(contract["robot"]["park_poses"][s], dtype=np.float64) for s in self._sides
        }

        # Cache joint & actuator IDs
        self._arm_jids: dict[str, list[int]] = {}
        self._arm_aids: dict[str, list[int]] = {}
        self._grip_jids: dict[str, tuple[int, int]] = {}
        self._grip_aids: dict[str, tuple[int, int]] = {}
        for s in self._sides:
            jnames = [f"{s}_x", f"{s}_y", f"{s}_z", f"{s}_rx", f"{s}_ry", f"{s}_rz"]
            anames = [
                f"act_{s}_x",
                f"act_{s}_y",
                f"act_{s}_z",
                f"act_{s}_rx",
                f"act_{s}_ry",
                f"act_{s}_rz",
            ]
            self._arm_jids[s] = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jnames
            ]
            self._arm_aids[s] = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in anames
            ]
            self._grip_jids[s] = (
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_grip_l"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_grip_r"),
            )
            self._grip_aids[s] = (
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{s}_gl"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{s}_gr"),
            )

        self._cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        self._bin_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bin_shallow")
        self._bin_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bin_free")
        self._item_bids = {
            n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.ITEM_BODIES
        }
        self._item_jnts = {
            n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self._free_joint_name(n))
            for n in self.ITEM_BODIES
        }

        self._rng = np.random.default_rng(0)
        self._regime = "nominal_bimanual"
        self._seed = 0
        self._step_idx = 0
        self._active_items: list[str] = []
        self._disturbance_done = False
        self._overlap_steps = 0
        self._bin_initial_xy = np.zeros(2)
        self._render_count = 0

    @staticmethod
    def _free_joint_name(body_name: str) -> str:
        mapping = {
            "item_can": "item_can_free",
            "item_carton": "item_carton_free",
            "item_flat_bar": "item_flat_free",
            "item_long_box": "item_long_free",
        }
        return mapping[body_name]

    def task_info(self) -> dict[str, Any]:
        return {
            "project_name": self.contract["project"]["name"],
            "robot": self.contract["robot"],
            "sensors": self.contract["sensors"],
            "policy_io": self.contract["policy_io"],
            "task": self.contract["task"],
            "assets": self.contract["assets"],
        }

    def list_regimes(self, split: str) -> dict[str, list[int]]:
        key = "dev_regimes" if split == "dev" else "sealed_regimes"
        return {k: [int(s) for s in v] for k, v in self.contract["evaluation"][key].items()}

    def _set_free_pose(self, jid: int, pos_xyz: list[float], yaw: float = 0.0) -> None:
        adr = int(self.model.jnt_qposadr[jid])
        self.data.qpos[adr : adr + 3] = pos_xyz
        self.data.qpos[adr + 3 : adr + 7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]

    def reset(self, regime: str, seed: int) -> Observation:
        self._regime = regime
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._step_idx = 0
        self._disturbance_done = False
        self._overlap_steps = 0
        self._render_count = 0

        mujoco.mj_resetData(self.model, self.data)

        # Initialize both arms at folded/parked pose outside tabletop ROI
        for s in self._sides:
            qp = self._park_poses[s]
            for j, a, val in zip(self._arm_jids[s], self._arm_aids[s], qp, strict=False):
                self.data.qpos[self.model.jnt_qposadr[j]] = val
                self.data.ctrl[a] = val
            gl, gr = self._grip_jids[s]
            al, ar = self._grip_aids[s]
            self.data.qpos[self.model.jnt_qposadr[gl]] = 0.045
            self.data.qpos[self.model.jnt_qposadr[gr]] = 0.045
            self.data.ctrl[al] = 0.045
            self.data.ctrl[ar] = 0.045

        # Place container near upper tabletop center with seed jitter
        if regime == "dynamic_bin_shift":
            bin_x = float(self._rng.uniform(-0.06, -0.02))
            bin_y = float(self._rng.uniform(0.10, 0.13))
            bin_yaw = float(self._rng.uniform(-0.05, 0.05))
        else:
            bin_x = float(self._rng.uniform(-0.04, 0.04))
            bin_y = float(self._rng.uniform(0.09, 0.13))
            bin_yaw = float(self._rng.uniform(-0.08, 0.08))
        self._set_free_pose(self._bin_jnt, [bin_x, bin_y, 0.0005], bin_yaw)
        self._bin_initial_xy = np.array([bin_x, bin_y], dtype=np.float64)

        # Park all items far off-table first
        for idx, name in enumerate(self.ITEM_BODIES):
            self._set_free_pose(self._item_jnts[name], [3.0 + 0.3 * idx, 3.0, 0.05], 0.0)

        # Spawn active items for this regime (one on left side, one on right side)
        if regime == "flat_and_long_s2r":
            self._active_items = ["item_flat_bar", "item_long_box"]
            self._set_free_pose(
                self._item_jnts["item_flat_bar"],
                [
                    float(self._rng.uniform(-0.26, -0.18)),
                    float(self._rng.uniform(-0.14, -0.04)),
                    0.001,
                ],
                float(self._rng.uniform(-0.45, 0.45)),
            )
            self._set_free_pose(
                self._item_jnts["item_long_box"],
                [
                    float(self._rng.uniform(0.18, 0.26)),
                    float(self._rng.uniform(-0.14, -0.04)),
                    0.001,
                ],
                float(self._rng.uniform(-0.45, 0.45)),
            )
        else:
            self._active_items = ["item_can", "item_carton"]
            self._set_free_pose(
                self._item_jnts["item_can"],
                [
                    float(self._rng.uniform(-0.26, -0.18)),
                    float(self._rng.uniform(-0.12, -0.02)),
                    0.001,
                ],
                float(self._rng.uniform(-0.5, 0.5)),
            )
            self._set_free_pose(
                self._item_jnts["item_carton"],
                [
                    float(self._rng.uniform(0.18, 0.26)),
                    float(self._rng.uniform(-0.12, -0.02)),
                    0.001,
                ],
                float(self._rng.uniform(-0.5, 0.5)),
            )

        # Let scene settle cleanly
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)

        return self._observe()

    def _render_front_camera(self) -> CameraFrame:
        self._render_count += 1
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera="front")
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera="front")
        depth = self.renderer.render().astype(np.float32).copy()
        self.renderer.disable_depth_rendering()

        # Inject realistic D435 Sim2Real sensor noise in s2r regime
        if self._regime == "flat_and_long_s2r":
            depth = depth + self._rng.normal(0.0, 0.0012, size=depth.shape).astype(np.float32)
            drop = self._rng.random(depth.shape) < 0.015
            depth[drop] = 0.0
            gain = self._rng.uniform(0.94, 1.06, size=(1, 1, 3))
            rgb = np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        h, w = depth.shape
        fovy_rad = math.radians(float(self.model.cam_fovy[self._cam_id]))
        fy = 0.5 * h / math.tan(0.5 * fovy_rad)
        fx = fy
        kmat = np.array([[fx, 0.0, 0.5 * w], [0.0, fy, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)

        rot_mj = self.data.cam_xmat[self._cam_id].reshape(3, 3)
        # Convert MuJoCo camera frame (+X right, +Y up, -Z forward) -> OpenCV optical (+X right, +Y down, +Z forward)
        rot_opt = rot_mj @ np.diag([1.0, -1.0, -1.0])
        world_from_cam = np.eye(4, dtype=np.float64)
        world_from_cam[:3, :3] = rot_opt
        world_from_cam[:3, 3] = self.data.cam_xpos[self._cam_id]

        return CameraFrame(
            name="front", rgb=rgb, depth_m=depth, K=kmat, T_world_optical=world_from_cam
        )

    def _observe(self) -> Observation:
        q_pos: dict[str, np.ndarray] = {}
        q_vel: dict[str, np.ndarray] = {}
        grip_pos: dict[str, float] = {}
        for s in self._sides:
            q_pos[s] = np.array(
                [self.data.qpos[self.model.jnt_qposadr[j]] for j in self._arm_jids[s]],
                dtype=np.float64,
            )
            q_vel[s] = np.array(
                [self.data.qvel[self.model.jnt_dofadr[j]] for j in self._arm_jids[s]],
                dtype=np.float64,
            )
            gl, gr = self._grip_jids[s]
            grip_pos[s] = float(
                self.data.qpos[self.model.jnt_qposadr[gl]]
                + self.data.qpos[self.model.jnt_qposadr[gr]]
            )
        return Observation(
            step=self._step_idx,
            sim_time_s=float(self.data.time),
            q_pos=q_pos,
            q_vel=q_vel,
            gripper_pos=grip_pos,
            cameras=LazyCameraMap({"front": self._render_front_camera}),
        )

    def _maybe_trigger_dynamic_disturbance(self) -> None:
        if self._regime != "dynamic_bin_shift" or self._disturbance_done:
            return
        # Trigger once an active item has been lifted clearly into the air (simulates human sliding bin mid-transit)
        for name in self._active_items:
            z = float(self.data.xpos[self._item_bids[name], 2])
            if z > 0.12:
                adr = int(self.model.jnt_qposadr[self._bin_jnt])
                self.data.qpos[adr + 0] += 0.075
                self.data.qpos[adr + 1] -= 0.025
                self.data.qvel[
                    self.model.jnt_dofadr[self._bin_jnt] : self.model.jnt_dofadr[self._bin_jnt] + 6
                ] = 0.0
                mujoco.mj_forward(self.model, self.data)
                self._disturbance_done = True
                break

    def step(self, action: Action) -> tuple[Observation, bool]:
        self._step_idx += 1
        moving_arms = 0
        if not action.hold:
            for s in self._sides:
                q_cur = np.array(
                    [self.data.qpos[self.model.jnt_qposadr[j]] for j in self._arm_jids[s]],
                    dtype=np.float64,
                )
                q_cmd = np.asarray(action.joint_targets.get(s, q_cur), dtype=np.float64)
                # Enforce velocity limit on translation & rotation joints
                max_step = np.array([0.45, 0.45, 0.45, 1.5, 1.5, 2.5], dtype=np.float64) * self._dt
                delta = np.clip(q_cmd - q_cur, -max_step, max_step)
                if float(np.linalg.norm(delta[:3])) > 0.0015:
                    moving_arms += 1
                q_safe = q_cur + delta
                for a, val in zip(self._arm_aids[s], q_safe, strict=False):
                    self.data.ctrl[a] = float(val)
                if s in action.gripper_targets:
                    half_open = float(np.clip(0.5 * action.gripper_targets[s], 0.006, 0.050))
                    al, ar = self._grip_aids[s]
                    self.data.ctrl[al] = half_open
                    self.data.ctrl[ar] = half_open

        if moving_arms >= 2:
            self._overlap_steps += 1

        for _ in range(self._substeps):
            mujoco.mj_step(self.model, self.data)

        self._maybe_trigger_dynamic_disturbance()
        obs = self._observe()
        return obs, bool(action.done)

    def grade(self) -> EpisodeResult:
        # Step physical settle period before hidden grading
        for _ in range(45):
            mujoco.mj_step(self.model, self.data)

        bin_pos = self.data.xpos[self._bin_bid].copy()
        bin_mat = self.data.xmat[self._bin_bid].reshape(3, 3)
        tilt_rad = math.acos(float(np.clip(bin_mat[2, 2], -1.0, 1.0)))
        bin_upright = tilt_rad < math.radians(15.0)

        inside_count = 0
        placed_local_xys: list[np.ndarray] = []
        for name in self._active_items:
            p_world = self.data.xpos[self._item_bids[name]].copy()
            p_loc = bin_mat.T @ (p_world - bin_pos)
            is_in = (
                (abs(p_loc[0]) < 0.125) and (abs(p_loc[1]) < 0.085) and (-0.005 < p_loc[2] < 0.125)
            )
            if is_in:
                inside_count += 1
                placed_local_xys.append(p_loc[:2])

        safety_violations: list[str] = []
        if not bin_upright:
            safety_violations.append(f"bin_tipped_deg={math.degrees(tilt_rad):.1f}")

        slot_sep_mm = 0.0
        if len(placed_local_xys) >= 2:
            slot_sep_mm = float(np.linalg.norm(placed_local_xys[0] - placed_local_xys[1])) * 1000.0

        success = (inside_count == len(self._active_items)) and bin_upright
        reason = (
            ""
            if success
            else f"inside={inside_count}/{len(self._active_items)}, upright={bin_upright}"
        )
        return EpisodeResult(
            regime=self._regime,
            split="",
            seed=self._seed,
            success=success,
            subgoals_completed=inside_count,
            subgoals_total=len(self._active_items),
            safety_passed=len(safety_violations) == 0,
            safety_violations=safety_violations,
            metrics={
                "bin_tilt_deg": math.degrees(tilt_rad),
                "slot_sep_mm": slot_sep_mm,
                "overlap_steps": float(self._overlap_steps),
                "renders_used": float(self._render_count),
            },
            failure_reason=reason,
        )

    def close(self) -> None:
        self.renderer.close()
