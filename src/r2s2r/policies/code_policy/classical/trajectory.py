"""Smooth 50/100 Hz PCHIP + C2 S-curve trajectory planning and zero-wait bimanual overlap scheduling."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator


def smooth_resample_trajectory(
    waypoints: np.ndarray,
    *,
    dt_s: float = 0.02,
    v_max: float = 0.28,
    accel_frac: float = 0.22,
) -> np.ndarray:
    """Resample joint waypoints `(K, D)` via shape-preserving PCHIP + C2 cosine-blended S-curve clamped to `v_max`."""
    wp = np.asarray(waypoints, dtype=np.float64)
    if wp.ndim == 1:
        return wp.reshape(1, -1)
    if wp.shape[0] <= 1:
        return wp.copy()

    # Deduplicate consecutive near-identical waypoints
    keep = [0]
    for i in range(1, wp.shape[0]):
        if float(np.max(np.abs(wp[i] - wp[keep[-1]]))) > 1e-6:
            keep.append(i)
    wp = wp[keep]
    if wp.shape[0] <= 1:
        return wp.copy()

    seg_lens = np.max(np.abs(np.diff(wp, axis=0)), axis=1)
    s_knots = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_s = float(s_knots[-1])
    if total_s < 1e-6:
        return wp[-1:].copy()

    interp = PchipInterpolator(s_knots, wp, axis=0)
    # Cosine-blended trapezoidal velocity profile has peak velocity = 1 / (1 - accel_frac) * mean_vel
    a_f = min(0.45, max(0.05, float(accel_frac)))
    total_t = max(dt_s, total_s / (v_max * (1.0 - a_f)))
    n_steps = max(2, math.ceil(total_t / dt_s) + 1)
    u = np.linspace(0.0, 1.0, n_steps)

    # C2-smooth S-curve parameter s(u) in [0, 1]
    t_a = a_f
    v_peak = 1.0 / (1.0 - t_a)
    s_norm = np.empty_like(u)
    for idx, ui in enumerate(u):
        if ui < t_a:
            s_norm[idx] = v_peak * (
                0.5 * ui - (t_a / (2.0 * math.pi)) * math.sin(math.pi * ui / t_a)
            )
        elif ui <= 1.0 - t_a:
            s_norm[idx] = v_peak * (0.5 * t_a + (ui - t_a))
        else:
            w = 1.0 - ui
            s_norm[idx] = 1.0 - v_peak * (
                0.5 * w - (t_a / (2.0 * math.pi)) * math.sin(math.pi * w / t_a)
            )

    traj = interp(np.clip(s_norm, 0.0, 1.0) * total_s)

    # Strict final safety clamp pass against v_max
    max_step = v_max * dt_s
    diffs = np.max(np.abs(np.diff(traj, axis=0)), axis=1)
    worst = float(np.max(diffs)) if diffs.size else 0.0
    if worst > max_step * 1.01:
        scale = worst / max_step
        n_ref = max(n_steps + 1, math.ceil(n_steps * scale))
        t_old = np.linspace(0.0, 1.0, traj.shape[0])
        t_new = np.linspace(0.0, 1.0, n_ref)
        traj = np.column_stack([np.interp(t_new, t_old, traj[:, j]) for j in range(traj.shape[1])])
    return traj


def resample_from_measured(
    q_meas: np.ndarray,
    planned_seg: np.ndarray,
    *,
    dt_s: float = 0.02,
    v_max: float = 0.28,
    gap_thresh_rad: float = 0.008,
) -> np.ndarray:
    """Prepend a smooth measured-state ramp whenever servo lag exceeds `gap_thresh_rad` (prevents `[MAX_VEL]`)."""
    seg = np.asarray(planned_seg, dtype=np.float64)
    qm = np.asarray(q_meas, dtype=np.float64)
    if seg.shape[0] == 0:
        return seg
    gap = float(np.max(np.abs(seg[0] - qm)))
    if gap <= gap_thresh_rad:
        return seg
    ramp = smooth_resample_trajectory(np.vstack([qm, seg[0]]), dt_s=dt_s, v_max=v_max)
    return np.vstack([ramp[:-1], seg])


@dataclass
class _ArmQueue:
    q_steps: deque[np.ndarray] = field(default_factory=deque)
    grip_steps: deque[float] = field(default_factory=deque)
    phase: str = "parked"  # "parked" | "active" | "homing"


class DualArmOverlapScheduler:
    """Zero-wait bimanual trajectory scheduler: overlaps Arm A homing with Arm B next pick."""

    def __init__(self, sides: list[str], park_q: dict[str, np.ndarray], park_grip: float = 0.0):
        self.sides = list(sides)
        self.park_q = {s: np.asarray(park_q[s], dtype=np.float64).copy() for s in sides}
        self.park_grip = float(park_grip)
        self._hold_q = {s: self.park_q[s].copy() for s in sides}
        self._hold_grip = dict.fromkeys(sides, self.park_grip)
        self._queues = {s: _ArmQueue() for s in sides}
        self.overlap_steps = 0

    def enqueue(
        self, side: str, traj_q: np.ndarray, grip_target: float, *, phase: str = "active"
    ) -> None:
        q = self._queues[side]
        for row in np.asarray(traj_q, dtype=np.float64):
            q.q_steps.append(row.copy())
            q.grip_steps.append(float(grip_target))
        q.phase = phase

    def is_available_for_dispatch(self, side: str) -> bool:
        """An arm is available as soon as it is parked OR only finishing background homing."""
        q = self._queues[side]
        return (len(q.q_steps) == 0) or (q.phase == "parked")

    def other_arm_is_clear_for_overlap(self, busy_side: str) -> bool:
        """True once the other arm has cleared the active workspace and entered background `homing`."""
        return self._queues[busy_side].phase in ("parked", "homing")

    def has_pending_motion(self) -> bool:
        return any(len(q.q_steps) > 0 for q in self._queues.values())

    def pop_step(
        self, current_q: dict[str, np.ndarray], current_grip: dict[str, float]
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Advance all queued arms concurrently by one control step."""
        out_q: dict[str, np.ndarray] = {}
        out_g: dict[str, float] = {}
        moving_phases: list[str] = []
        for s in self.sides:
            q = self._queues[s]
            if q.q_steps:
                out_q[s] = q.q_steps.popleft()
                out_g[s] = q.grip_steps.popleft()
                self._hold_q[s] = out_q[s].copy()
                self._hold_grip[s] = out_g[s]
                moving_phases.append(q.phase)
                if not q.q_steps:
                    q.phase = "parked" if q.phase == "homing" else "active"
            else:
                out_q[s] = self._hold_q[s].copy()
                out_g[s] = self._hold_grip[s]
        if "active" in moving_phases and "homing" in moving_phases:
            self.overlap_steps += 1
        return out_q, out_g
