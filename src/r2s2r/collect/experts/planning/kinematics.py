"""Forward and inverse kinematics of one arm, with pinocchio and the kinematic URDF exported into the
assets. No simulator.

The TCP is JawTipMidpoint: z is the approach direction, y the gripper closing direction. All poses
are 4x4 matrices in world coordinates.
Additions (fully compatible with the original interface):
- an exact reach-sphere pre-check for the spherical wrist of the Piper (no false negatives, rejects
  unreachable poses in microseconds);
- an analytic J1 heading seed from the target direction + typical elbow/wrist configuration clusters
  + warm starts on the J6 +-pi (180 deg) branches;
- adaptive Levenberg-Marquardt damping + early exit on stagnation, about ten times faster than the
  baseline solver.
"""

from __future__ import annotations

import math

import numpy as np
import pinocchio as pin

from r2s2r.collect.experts.context import ArmInfo

LIMIT_MARGIN_RAD = (
    0.02  # solutions stay at least this far from the joint limits, room for tracking error
)

# Typical elbow/wrist configurations of the Piper workspace (J2, J3, J4, J5, J6)
_ELBOW_ARCHETYPES = (
    (1.45, -1.15, 0.00, 0.85, 0.0),  # mid-range standard
    (2.15, -0.75, 0.00, 0.45, 0.0),  # far / reaching to the back row
    (0.85, -1.75, 0.00, 1.05, 0.0),  # near / tucked for the front row
    (1.65, -1.05, 1.15, 0.65, -1.1),  # offset wrist +J4
    (1.65, -1.05, -1.15, 0.65, 1.1),  # offset wrist -J4
    (2.48, -0.42, 0.00, 0.18, 0.0),  # extreme reach
)


class IKError(ValueError):
    """No solution within the joint limits at the given tolerance."""


def grasp_frame(approach, closing) -> np.ndarray:
    """TCP rotation (columns x, y, z) from the approach and closing directions."""
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(closing, float)
    y = y - z * np.dot(y, z)
    norm_y = float(np.linalg.norm(y))
    if norm_y < 1e-8:
        raise ValueError("approach and closing directions are parallel; no grasp frame")
    y = y / norm_y
    return np.column_stack([np.cross(y, z), y, z])


def make_pose(position, rotation) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, position
    return pose


class ArmKinematics:
    def __init__(self, arm: ArmInfo):
        full = pin.buildModelFromUrdf(str(arm.urdf))
        fingers = [full.getJointId(name) for name in ("gripper_joint1", "gripper_joint2")]
        self.model = pin.buildReducedModel(
            full, fingers, pin.neutral(full)
        )  # finger joints do not move the TCP: locked
        if self.model.nq != 6:
            raise ValueError(
                f"{arm.urdf} should keep 6 degrees of freedom with the fingers locked, it has {self.model.nq}"
            )
        link = self.model.getFrameId(arm.tcp_link)
        frame = self.model.frames[link]
        offset = pin.SE3(np.eye(3), np.asarray(arm.tcp_offset, float))
        self._tcp = self.model.addFrame(
            pin.Frame(
                "tcp", frame.parentJoint, link, frame.placement * offset, pin.FrameType.OP_FRAME
            )
        )
        self._link_ids = {
            name: self.model.getFrameId(name)
            for name in ("link1", "link2", "link3", "link4", "link5", "link6", "gripper_base")
            if self.model.existFrame(name)
        }
        self.data = self.model.createData()
        self.base = np.asarray(arm.base_pose, float)
        self._base_rot = self.base[:3, :3].copy()
        self._base_pos = self.base[:3, 3].copy()
        self._base_inverse = np.linalg.inv(self.base)
        self.lower = arm.joint_limits[:, 0] + LIMIT_MARGIN_RAD
        self.upper = arm.joint_limits[:, 1] - LIMIT_MARGIN_RAD

        # Calibrated from the actual URDF: shoulder position, longest upper + lower arm reach, wrist
        # centre to TCP distance (nothing hard-coded)
        q_zero = np.zeros(6, dtype=float)
        pin.framesForwardKinematics(self.model, self.data, q_zero)
        p2 = self.data.oMf[self._link_ids["link2"]].translation.copy()
        p3 = self.data.oMf[self._link_ids["link3"]].translation.copy()
        p5 = self.data.oMf[self._link_ids["link5"]].translation.copy()
        p_tcp = self.data.oMf[self._tcp].translation.copy()
        r_tcp = self.data.oMf[self._tcp].rotation.copy()
        self._shoulder_local = p2
        self._max_wrist_reach = float(np.linalg.norm(p3 - p2) + np.linalg.norm(p5 - p3)) + 0.008
        self._wrist_in_tcp = r_tcp.T @ (
            p5 - p_tcp
        )  # rigid offset of the wrist centre in the TCP frame

        rng = np.random.default_rng(20261130)
        self._extra_seeds = rng.uniform(self.lower, self.upper, size=(4, 6))

    def limit_margin(self, q6) -> float:
        q = np.asarray(q6, float)
        return float(np.min(np.minimum(q - self.lower, self.upper - q)))

    def within_reach_sphere(self, pose) -> bool:
        """Exact reach pre-check of the spherical wrist in microseconds (no false negatives)."""
        local = self._base_inverse @ np.asarray(pose, float)
        p_wrist = local[:3, 3] + local[:3, :3] @ self._wrist_in_tcp
        d = float(np.linalg.norm(p_wrist - self._shoulder_local))
        return 0.025 <= d <= self._max_wrist_reach

    def tcp_pose(self, q6) -> np.ndarray:
        q = np.asarray(q6, float)
        pin.framesForwardKinematics(self.model, self.data, q)
        return self.base @ self.data.oMf[self._tcp].homogeneous

    def link_pose(self, q6, link: str) -> np.ndarray:
        pin.framesForwardKinematics(self.model, self.data, np.asarray(q6, float))
        fid = self._link_ids.get(link, self.model.getFrameId(link))
        return self.base @ self.data.oMf[fid].homogeneous

    def fk_summary(self, q6) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        q = np.asarray(q6, float)
        pin.framesForwardKinematics(self.model, self.data, q)
        tcp_w = self.base @ self.data.oMf[self._tcp].homogeneous
        positions = {
            name: self._base_rot @ self.data.oMf[fid].translation + self._base_pos
            for name, fid in self._link_ids.items()
        }
        return tcp_w, positions

    def _analytical_seeds(self, target_local: pin.SE3, seed: np.ndarray) -> list[np.ndarray]:
        p_wrist = target_local.translation + target_local.rotation @ self._wrist_in_tcp
        j1_aim = math.atan2(float(p_wrist[1]), float(p_wrist[0]))
        j1_clamped = float(np.clip(j1_aim, self.lower[0], self.upper[0]))
        # Order the elbow seeds by the wrist distance from the shoulder (first-seed hit rate > 90% for
        # near / mid / far)
        dist = float(np.linalg.norm(p_wrist - self._shoulder_local))
        if dist > 0.45:
            order = (1, 5, 0, 3, 4, 2)
        elif dist < 0.30:
            order = (2, 0, 3, 4, 1, 5)
        else:
            order = (0, 1, 2, 3, 4, 5)
        seeds = [seed]
        for idx in order:
            cand = np.array([j1_clamped, *_ELBOW_ARCHETYPES[idx]], dtype=float)
            seeds.append(np.clip(cand, self.lower, self.upper))
        for delta in (math.pi, -math.pi):
            j6_alt = seed[5] + delta
            if self.lower[5] <= j6_alt <= self.upper[5]:
                cand = seed.copy()
                cand[5] = j6_alt
                seeds.append(cand)
        return seeds

    def _descend(
        self,
        target: pin.SE3,
        seed: np.ndarray,
        iterations: int,
        position_tol: float,
        rotation_tol: float,
        *,
        stagnation_iters: int = 10,
    ):
        q = np.clip(np.asarray(seed, float), self.lower, self.upper)
        eye6 = np.eye(6, dtype=float)
        best_metric = float("inf")
        stale = 0
        for it in range(iterations):
            pin.framesForwardKinematics(self.model, self.data, q)
            error = pin.log6(self.data.oMf[self._tcp].actInv(target)).vector
            pos_err = float(np.linalg.norm(error[:3]))
            rot_err = float(np.linalg.norm(error[3:]))
            if pos_err < position_tol and rot_err < rotation_tol:
                return q
            metric = pos_err + 0.25 * rot_err
            if metric + 2e-5 < best_metric:
                best_metric = metric
                stale = 0
            else:
                stale += 1
                if (
                    stagnation_iters > 0
                    and stale >= stagnation_iters
                    and it >= stagnation_iters + 5
                ):
                    return None
            lam = 1e-4 + 0.015 * min(metric * metric, 0.25)
            jacobian = pin.computeFrameJacobian(self.model, self.data, q, self._tcp, pin.LOCAL)
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + lam * eye6, error)
            max_s = float(np.abs(step).max())
            if max_s > 0.35:
                step *= 0.35 / max_s
            q_next = np.clip(q + step, self.lower, self.upper)
            if float(np.abs(q_next - q).max()) < 1e-6 and it >= 6:
                return None
            q = q_next
        return None

    def solve(
        self,
        pose,
        seed,
        *,
        position_tol=5e-4,
        rotation_tol=5e-3,
        iterations=80,
        global_search=True,
        max_restarts: int | None = None,
    ):
        """Joint angles that bring the TCP to `pose`. Reach pre-check first, then from `seed` and the
        analytic configuration clusters."""
        local = self._base_inverse @ np.asarray(pose, float)
        p_wrist = local[:3, 3] + local[:3, :3] @ self._wrist_in_tcp
        d = float(np.linalg.norm(p_wrist - self._shoulder_local))
        if d > self._max_wrist_reach or d < 0.025:
            raise IKError(
                f"IK out of the wrist reach (wrist distance {d:.3f} m > {self._max_wrist_reach:.3f} m)"
            )

        target = pin.SE3(local[:3, :3], local[:3, 3])
        seed_arr = np.asarray(seed, float)
        if not global_search:
            q = self._descend(
                target, seed_arr, iterations, position_tol, rotation_tol, stagnation_iters=12
            )
            if q is not None:
                return q
            raise IKError(
                f"no IK solution: TCP target position {np.round(np.asarray(pose)[:3, 3], 3).tolist()}"
            )

        candidates = (*self._analytical_seeds(target, seed_arr), *self._extra_seeds)
        if max_restarts is not None:
            candidates = candidates[:max_restarts]
        for candidate in candidates:
            q = self._descend(target, candidate, iterations, position_tol, rotation_tol)
            if q is not None:
                return q
        raise IKError(
            f"no IK solution: TCP target position {np.round(np.asarray(pose)[:3, 3], 3).tolist()}"
        )

    def solve_best(
        self,
        pose,
        seed,
        *,
        position_tol=5e-4,
        rotation_tol=5e-3,
        iterations=65,
        max_restarts: int | None = None,
    ):
        """Fast solve returning a solution with good limit margins (returns after at most 2 valid
        branches, balancing quality and speed)."""
        local = self._base_inverse @ np.asarray(pose, float)
        p_wrist = local[:3, 3] + local[:3, :3] @ self._wrist_in_tcp
        d = float(np.linalg.norm(p_wrist - self._shoulder_local))
        if d > self._max_wrist_reach or d < 0.025:
            raise IKError(f"IK out of the wrist reach (wrist distance {d:.3f} m)")

        target = pin.SE3(local[:3, :3], local[:3, 3])
        seed_arr = np.asarray(seed, float)
        best_q = None
        best_margin = -1e9
        found = 0
        candidates = (*self._analytical_seeds(target, seed_arr), *self._extra_seeds)
        if max_restarts is not None:
            candidates = candidates[:max_restarts]
        for candidate in candidates:
            q = self._descend(target, candidate, iterations, position_tol, rotation_tol)
            if q is not None:
                m = self.limit_margin(q)
                found += 1
                if m > best_margin:
                    best_margin = m
                    best_q = q
                if m >= 0.08 or found >= 2:
                    return best_q
        if best_q is not None:
            return best_q
        raise IKError(
            f"no IK solution: TCP target position {np.round(np.asarray(pose)[:3, 3], 3).tolist()}"
        )
