"""Generic MuJoCo articulated arm FK, damped-least-squares 6-DOF IK, 180-deg wrist branch selector,
FK link-cloud masking, and kinematic collision checking.

100% zero-privilege: operates strictly on a private static robot MJCF `MjModel`/`MjData` driven by
measured joint encoder readings (identical in simulation and on physical hardware).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    pos_err_m: float
    rot_err_rad: float
    iters: int
    limit_margin_rad: float = 0.0


def _rot_error_vec(rot_cur: np.ndarray, rot_tgt: np.ndarray) -> np.ndarray:
    """3D orientation error vector in world frame rotating `rot_cur` -> `rot_tgt`."""
    rot_delta = rot_tgt @ rot_cur.T
    tr = float(np.clip(np.trace(rot_delta), -1.0, 3.0))
    angle = math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0))))
    if angle < 1e-6:
        return 0.5 * np.array(
            [
                rot_delta[2, 1] - rot_delta[1, 2],
                rot_delta[0, 2] - rot_delta[2, 0],
                rot_delta[1, 0] - rot_delta[0, 1],
            ],
            dtype=np.float64,
        )
    axis = np.array(
        [
            rot_delta[2, 1] - rot_delta[1, 2],
            rot_delta[0, 2] - rot_delta[2, 0],
            rot_delta[1, 0] - rot_delta[0, 1],
        ],
        dtype=np.float64,
    ) / (2.0 * math.sin(angle))
    return axis * angle


def build_topdown_grasp_rotation(
    grasp_yaw_rad: float,
    *,
    tilt_rad: float = 0.0,
    approach_dir_xy: np.ndarray | None = None,
    tool_z_points_down: bool = True,
) -> np.ndarray:
    """Construct a 3x3 world rotation for a parallel-jaw grasp (optionally tilted away from a bin wall)."""
    c, s = math.cos(grasp_yaw_rad), math.sin(grasp_yaw_rad)
    # Local +X aligns with jaw opening axis, local +Z points down (-world Z) by default
    if tool_z_points_down:
        rot_yaw = np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    else:
        rot_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    if abs(tilt_rad) < 1e-5 or approach_dir_xy is None:
        return rot_yaw

    d = np.asarray(approach_dir_xy, dtype=np.float64).reshape(2)
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return rot_yaw
    d = d / n
    # Rotate tool +Z toward -d (tilting wrist away from obstacle along +d)
    axis = np.array([-d[1], d[0], 0.0], dtype=np.float64)
    skew = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    rot_tilt = np.eye(3) + math.sin(tilt_rad) * skew + (1.0 - math.cos(tilt_rad)) * (skew @ skew)
    return rot_tilt @ rot_yaw


def make_radial_grasp_rotation(
    jaw_dir_xy: np.ndarray,
    tilt_rad: float,
    tilt_dir_xy: np.ndarray,
    *,
    jaw_axis: str = "y",
) -> np.ndarray:
    """Build a 3x3 world rotation with `tool +Z` tilted forward along `+tilt_dir_xy` by `tilt_rad`
    from straight down (`-Z`), keeping the parallel-jaw axis (`tool +Y` for PiPER, or `tool +X`)
    aligned with `jaw_dir_xy` (horizontal when `jaw_dir_xy ⊥ tilt_dir_xy`).

    Essential for 6-DOF arms like PiPER whose natural forward-reaching posture tilts `tool +Z`
    30-75 deg away from the arm base (`+ray`), keeping J4/J6 near 0 and J5 well inside limits.
    """
    d = np.asarray(tilt_dir_xy, dtype=np.float64).reshape(2)
    dn = float(np.linalg.norm(d))
    d = (d / dn) if dn > 1e-9 else np.array([0.0, 1.0], dtype=np.float64)
    z = np.array(
        [math.sin(tilt_rad) * d[0], math.sin(tilt_rad) * d[1], -math.cos(tilt_rad)],
        dtype=np.float64,
    )
    j = np.asarray(jaw_dir_xy, dtype=np.float64).reshape(2)
    jn = float(np.linalg.norm(j))
    j3 = (
        np.array([j[0] / jn, j[1] / jn, 0.0], dtype=np.float64)
        if jn > 1e-9
        else np.array([-d[1], d[0], 0.0], dtype=np.float64)
    )
    # Orthogonalize jaw axis against tool +Z (exact horizontal when jaw_dir_xy ⊥ tilt_dir_xy)
    j_orth = j3 - float(np.dot(j3, z)) * z
    jn2 = float(np.linalg.norm(j_orth))
    j_orth = np.array([-d[1], d[0], 0.0], dtype=np.float64) if jn2 < 1e-6 else j_orth / jn2
    if jaw_axis.lower() == "x":
        x = j_orth
        y = np.cross(z, x)
        y /= max(float(np.linalg.norm(y)), 1e-9)
        return np.column_stack([x, y, z])
    y = j_orth
    x = np.cross(y, z)
    x /= max(float(np.linalg.norm(x)), 1e-9)
    return np.column_stack([x, y, z])


class MuJoCoArmKinematics:
    """Zero-privilege kinematic solver for ANY articulated MuJoCo robot arm (Piper, SO-101, FR3, UR5e, YAM)."""

    def __init__(
        self,
        xml_path_or_model: str | Path | object,
        joint_names: Sequence[str],
        *,
        ee_site: str | None = None,
        ee_body: str | None = None,
        tool_offset_local: Sequence[float] = (0.0, 0.0, 0.0),
        arm_body_names: Sequence[str] | None = None,
    ):
        import mujoco

        self._mj = mujoco
        if isinstance(xml_path_or_model, (str, Path)):
            self.model = mujoco.MjModel.from_xml_path(str(xml_path_or_model))
        else:
            self.model = xml_path_or_model
        self.data = mujoco.MjData(self.model)

        self.joint_names = list(joint_names)
        self.jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names
        ]
        if any(j < 0 for j in self.jids):
            missing = [n for n, j in zip(self.joint_names, self.jids, strict=True) if j < 0]
            raise ValueError(f"Unknown joint name(s) in MJCF: {missing}")
        self.qpos_adr = np.array(
            [int(self.model.jnt_qposadr[j]) for j in self.jids], dtype=np.int32
        )
        self.dof_adr = np.array([int(self.model.jnt_dofadr[j]) for j in self.jids], dtype=np.int32)
        self.q_min = np.array(
            [
                self.model.jnt_range[j, 0] if self.model.jnt_limited[j] else -math.pi
                for j in self.jids
            ],
            dtype=np.float64,
        )
        self.q_max = np.array(
            [
                self.model.jnt_range[j, 1] if self.model.jnt_limited[j] else math.pi
                for j in self.jids
            ],
            dtype=np.float64,
        )

        self.ee_site_id = -1
        self.ee_body_id = -1
        if ee_site is not None:
            self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, ee_site)
            if self.ee_site_id < 0:
                raise ValueError(f"Unknown ee_site={ee_site!r}")
        elif ee_body is not None:
            self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, ee_body)
            if self.ee_body_id < 0:
                raise ValueError(f"Unknown ee_body={ee_body!r}")
        else:
            raise ValueError("Specify either `ee_site` or `ee_body`.")

        self.tool_offset_local = np.asarray(tool_offset_local, dtype=np.float64).reshape(3)
        self._has_tool_offset = bool(np.any(self.tool_offset_local != 0.0))
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        if arm_body_names is not None:
            self.arm_body_ids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in arm_body_names
            ]
            self.arm_body_ids = [b for b in self.arm_body_ids if b >= 0]
        else:
            # Automatically collect all bodies owning the arm joints + EE body
            bset = {int(self.model.jnt_bodyid[j]) for j in self.jids}
            if self.ee_body_id >= 0:
                bset.add(self.ee_body_id)
            elif self.ee_site_id >= 0:
                bset.add(int(self.model.site_bodyid[self.ee_site_id]))
            self.arm_body_ids = sorted(bset)

    def _set_q_and_kinematics(self, q: np.ndarray) -> None:
        self.data.qpos[self.qpos_adr] = np.asarray(q, dtype=np.float64)
        self._mj.mj_kinematics(self.model, self.data)
        self._mj.mj_comPos(self.model, self.data)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics -> `(ee_world_pos (3,), ee_world_R (3,3))` including `tool_offset_local`."""
        self._set_q_and_kinematics(q)
        if self.ee_site_id >= 0:
            p = self.data.site_xpos[self.ee_site_id].copy()
            rot = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        else:
            p = self.data.xpos[self.ee_body_id].copy()
            rot = self.data.xmat[self.ee_body_id].reshape(3, 3).copy()
        if np.any(self.tool_offset_local != 0.0):
            p = p + rot @ self.tool_offset_local
        return p, rot

    def link_positions(self, q: np.ndarray, *, include_tip: bool = True) -> np.ndarray:
        """Compute 3D link centers + EE tip for zero-privilege FK robot-body point-cloud masking."""
        tip_p, _ = self.fk(q)
        pts = [self.data.xpos[b].copy() for b in self.arm_body_ids]
        if include_tip:
            pts.append(tip_p)
        return np.asarray(pts, dtype=np.float64).reshape(-1, 3)

    def _jacobian(self, tip_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._jacp.fill(0.0)
        self._jacr.fill(0.0)
        if self.ee_site_id >= 0 and not self._has_tool_offset:
            self._mj.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.ee_site_id)
        else:
            bid = (
                self.ee_body_id
                if self.ee_body_id >= 0
                else int(self.model.site_bodyid[self.ee_site_id])
            )
            self._mj.mj_jac(self.model, self.data, self._jacp, self._jacr, tip_pos, bid)
        return self._jacp[:, self.dof_adr], self._jacr[:, self.dof_adr]

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None = None,
        *,
        q_init: np.ndarray | None = None,
        pos_tol: float = 2.0e-3,
        rot_tol: float = 0.03,
        max_iters: int = 80,
        damping: float = 1.5e-2,
        rot_weight: float = 0.65,
        step_scale: float = 0.7,
        nullspace_q: np.ndarray | None = None,
        nullspace_weight: float = 0.04,
        stagnation_iters: int = 8,
        stagnation_tol: float = 1.0e-4,
    ) -> IKResult:
        """Damped-least-squares (Levenberg-Marquardt) 6-DOF/3-DOF IK respecting exact MJCF joint limits.

        Uses pre-allocated Jacobian buffers, single linear solve per iteration, and stagnation early-exit
        so unreachable or joint-limited candidate poses fail fast instead of burning all `max_iters`.
        Avoid calling `solve_ik` in huge 500+ nested grids inside `act()` — pre-filter geometrically first.
        """
        t_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        tgt_rot = (
            np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
            if target_rot is not None
            else None
        )
        q = (
            np.clip(np.asarray(q_init, dtype=np.float64).copy(), self.q_min, self.q_max)
            if q_init is not None
            else 0.5 * (self.q_min + self.q_max)
        )
        ns_q = np.asarray(nullspace_q, dtype=np.float64) if nullspace_q is not None else q.copy()
        n = len(self.jids)
        eye_n = np.eye(n, dtype=np.float64)
        damp2 = damping * damping

        pos_err = float("inf")
        rot_err = 0.0
        best_metric = float("inf")
        stale = 0
        iters_used = max_iters
        for it in range(1, max_iters + 1):
            iters_used = it
            p_cur, rot_cur = self.fk(q)
            ep = t_pos - p_cur
            pos_err = float(np.linalg.norm(ep))

            if tgt_rot is not None:
                er = _rot_error_vec(rot_cur, tgt_rot)
                rot_err = float(np.linalg.norm(er))
                if pos_err <= pos_tol and rot_err <= rot_tol:
                    margin = float(np.min(np.minimum(q - self.q_min, self.q_max - q)))
                    return IKResult(
                        q=q,
                        success=True,
                        pos_err_m=pos_err,
                        rot_err_rad=rot_err,
                        iters=it,
                        limit_margin_rad=margin,
                    )
                metric = pos_err + rot_weight * rot_err
            else:
                if pos_err <= pos_tol:
                    margin = float(np.min(np.minimum(q - self.q_min, self.q_max - q)))
                    return IKResult(
                        q=q,
                        success=True,
                        pos_err_m=pos_err,
                        rot_err_rad=0.0,
                        iters=it,
                        limit_margin_rad=margin,
                    )
                metric = pos_err

            # Stagnation early-exit for unreachable / joint-limited poses
            if metric + stagnation_tol < best_metric:
                best_metric = metric
                stale = 0
            else:
                stale += 1
                if (
                    stagnation_iters > 0
                    and stale >= stagnation_iters
                    and it >= stagnation_iters + 4
                ):
                    break

            jac_p, jac_r = self._jacobian(p_cur)
            if tgt_rot is not None:
                jac = np.vstack([jac_p, rot_weight * jac_r])
                e = np.concatenate([ep, rot_weight * er])
            else:
                jac = jac_p
                e = ep

            jjt = jac.T @ jac + damp2 * eye_n
            if nullspace_weight > 0.0:
                # Single linear solve reused for both task step and nullspace projection
                jac_pinv = np.linalg.solve(jjt, jac.T)
                dq = jac_pinv @ e + nullspace_weight * ((eye_n - jac_pinv @ jac) @ (ns_q - q))
            else:
                dq = np.linalg.solve(jjt, jac.T @ e)
            max_dq = float(np.max(np.abs(dq)))
            if max_dq > 0.35:
                dq = dq * (0.35 / max_dq)
            q_next = np.clip(q + step_scale * dq, self.q_min, self.q_max)
            if float(np.max(np.abs(q_next - q))) < 1.0e-6 and it >= 6:
                q = q_next
                break
            q = q_next

        p_cur, rot_cur = self.fk(q)
        pos_err = float(np.linalg.norm(t_pos - p_cur))
        rot_err = (
            float(np.linalg.norm(_rot_error_vec(rot_cur, tgt_rot))) if tgt_rot is not None else 0.0
        )
        ok = (pos_err <= pos_tol * 1.5) and (tgt_rot is None or rot_err <= rot_tol * 1.5)
        margin = float(np.min(np.minimum(q - self.q_min, self.q_max - q)))
        return IKResult(
            q=q,
            success=ok,
            pos_err_m=pos_err,
            rot_err_rad=rot_err,
            iters=iters_used,
            limit_margin_rad=margin,
        )

    def solve_ik_180_branches(
        self,
        target_pos: np.ndarray,
        grasp_yaw_rad: float,
        *,
        tilt_rad: float = 0.0,
        approach_dir_xy: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        tool_z_points_down: bool = True,
    ) -> IKResult:
        """FK-verified 180-deg parallel-jaw IK branch selector (picks higher joint-limit margin & closer wrist)."""
        best: IKResult | None = None
        best_score = -1e9
        for flip in (0.0, math.pi):
            rot_tgt = build_topdown_grasp_rotation(
                grasp_yaw_rad + flip,
                tilt_rad=tilt_rad,
                approach_dir_xy=approach_dir_xy,
                tool_z_points_down=tool_z_points_down,
            )
            seeds: list[np.ndarray | None] = [q_init]
            if q_init is not None and flip != 0.0 and len(self.jids) >= 6:
                for delta in (math.pi, -math.pi):
                    cand = np.asarray(q_init, dtype=np.float64).copy()
                    w = cand[-1] + delta
                    if self.q_min[-1] <= w <= self.q_max[-1]:
                        cand[-1] = w
                        seeds.append(cand)
            for seed in seeds:
                res = self.solve_ik(target_pos, rot_tgt, q_init=seed)
                move_pen = (
                    float(np.linalg.norm(res.q - q_init)) * 0.05 if q_init is not None else 0.0
                )
                score = (
                    (10.0 if res.success else -res.pos_err_m * 100.0 - res.rot_err_rad * 10.0)
                    + res.limit_margin_rad
                    - move_pen
                )
                if score > best_score:
                    best_score = score
                    best = res
        assert best is not None
        return best

    def solve_ik_with_radial_tilt(
        self,
        target_pos: np.ndarray,
        grasp_yaw_rad: float,
        *,
        base_xy: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        radial_tilts_rad: Sequence[float] = (0.0, 0.15, 0.22, 0.30, 0.36),
        min_limit_margin_rad: float = 0.05,
        tool_z_points_down: bool = True,
    ) -> IKResult:
        """Try top-down IK first; if wrist hits joint stops (e.g. transverse low box), fall back to radial tilts."""
        tgt = np.asarray(target_pos, dtype=np.float64).reshape(3)
        if base_xy is not None:
            ray = tgt[:2] - np.asarray(base_xy, dtype=np.float64).reshape(2)
        else:
            ray = tgt[:2]
        norm = float(np.linalg.norm(ray))
        approach_dir = (ray / norm) if norm > 1e-6 else np.array([0.0, 1.0], dtype=np.float64)

        best: IKResult | None = None
        for tilt in radial_tilts_rad:
            res = self.solve_ik_180_branches(
                tgt,
                grasp_yaw_rad,
                tilt_rad=float(tilt),
                approach_dir_xy=approach_dir if tilt != 0.0 else None,
                q_init=q_init,
                tool_z_points_down=tool_z_points_down,
            )
            if res.success and res.limit_margin_rad >= min_limit_margin_rad:
                return res
            if (
                best is None
                or (res.success and not best.success)
                or (res.success == best.success and res.limit_margin_rad > best.limit_margin_rad)
            ):
                best = res
        assert best is not None
        return best

    def verify_tool_geometry(self, q_ref: np.ndarray) -> dict[str, Any]:
        """Inspect FK tool position, approach axis, and joint limit margins at `q_ref` (eliminates frame guesswork)."""
        pos, rot = self.fk(q_ref)
        q_arr = np.asarray(q_ref, dtype=np.float64).reshape(-1)
        margins = np.minimum(q_arr - self.q_min, self.q_max - q_arr)
        return {
            "ee_pos_world_m": np.round(pos, 5).tolist(),
            "tool_x_axis_world": np.round(rot[:, 0], 4).tolist(),
            "tool_y_axis_world": np.round(rot[:, 1], 4).tolist(),
            "tool_z_axis_world": np.round(rot[:, 2], 4).tolist(),
            "dof": len(self.jids),
            "q_min_deg": np.round(np.degrees(self.q_min), 1).tolist(),
            "q_max_deg": np.round(np.degrees(self.q_max), 1).tolist(),
            "min_limit_margin_deg": round(float(np.degrees(np.min(margins))), 2)
            if margins.size
            else 0.0,
        }

    def check_trajectory_collision(
        self,
        q_traj: np.ndarray,
        *,
        obstacle_body_names: Sequence[str] = (),
        min_penetration_m: float = 0.002,
    ) -> tuple[bool, int]:
        """Kinematic sweep check returning `(is_collision_free, first_colliding_step_idx)`.

        Checks contacts between `self.arm_body_ids` and any body listed in `obstacle_body_names`
        (or self-collision if `obstacle_body_names` is empty).
        """
        traj = np.asarray(q_traj, dtype=np.float64)
        if traj.ndim == 1:
            traj = traj.reshape(1, -1)
        arm_set = set(self.arm_body_ids)
        obs_set = {
            self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_BODY, name)
            for name in obstacle_body_names
        }
        obs_set.discard(-1)

        for idx, q in enumerate(traj):
            self.data.qpos[self.qpos_adr] = q
            self._mj.mj_kinematics(self.model, self.data)
            self._mj.mj_collision(self.model, self.data)
            for ci in range(int(self.data.ncon)):
                con = self.data.contact[ci]
                if con.dist > -abs(min_penetration_m):
                    continue
                b1 = int(self.model.geom_bodyid[con.geom1])
                b2 = int(self.model.geom_bodyid[con.geom2])
                if obs_set:
                    if (b1 in arm_set and b2 in obs_set) or (b2 in arm_set and b1 in obs_set):
                        return False, idx
                else:
                    if b1 in arm_set and b2 in arm_set and b1 != b2:
                        return False, idx
        return True, -1
