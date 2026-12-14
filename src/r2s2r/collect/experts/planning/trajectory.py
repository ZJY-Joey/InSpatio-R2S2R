"""Smooth trajectory planning without stops (C1 PCHIP splines + C2 cosine-blended trapezoidal S-curves +
Cartesian straight lines).

Design goals (for VLA imitation learning and transfer to the real robot):
- no needless stops, no sharp corners, no overshoot of joint limits;
- strict joint speed and acceleration bounds (matching the measured 100 Hz Piper response and the
  offline test limit of < 0.12 rad/step);
- joint interpolation over several waypoints, blending lift -> transit -> above into one fluent motion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from r2s2r.collect.experts.context import ExpertFailure
from r2s2r.collect.experts.planning.kinematics import ArmKinematics, IKError

MAX_JOINT_JUMP_RAD = 0.35


@dataclass
class PathSegment:
    """A geometric path segment (no timing): dense joint waypoints, the local speed and acceleration
    limits of each edge, and the phase name."""

    q: np.ndarray  # (N, dof), N >= 1
    v_lim: np.ndarray  # (N - 1,) joint L_inf speed limits (rad/s)
    a_lim: np.ndarray  # (N - 1,) joint L_inf acceleration limits (rad/s^2)
    phase: str  # phase label of this segment


def smooth_joint_trajectory(
    waypoints: np.ndarray,
    control_dt: float,
    *,
    max_vel_rad_s: float = 1.55,
    max_acc_rad_s2: float = 4.2,
    min_steps: int = 2,
    include_start: bool = False,
) -> np.ndarray:
    """Smooth joint trajectory without overshoot from shape-preserving PCHIP splines and C2
    cosine-blended trapezoidal S-curves.

    waypoints[0] is not included by default (as ctx.step advances row by row; sending the start again
    would cause a pause).
    """
    raw = np.asarray(waypoints, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if len(raw) <= 1:
        return raw.copy() if include_start else np.zeros((0, raw.shape[1]), dtype=np.float64)

    # Drop repeated neighbouring waypoints
    kept = [raw[0]]
    for k in range(1, len(raw)):
        if float(np.max(np.abs(raw[k] - kept[-1]))) > 1e-6:
            kept.append(raw[k])
    wps = np.asarray(kept, dtype=np.float64)
    if len(wps) <= 1:
        return wps.copy() if include_start else np.zeros((0, wps.shape[1]), dtype=np.float64)

    seg_d = np.max(np.abs(np.diff(wps, axis=0)), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_d)])
    total_s = float(cum_s[-1])
    if total_s < 1e-7:
        return wps[:1].copy() if include_start else np.zeros((0, wps.shape[1]), dtype=np.float64)

    v_max = max(float(max_vel_rad_s), 0.1)
    a_max = max(float(max_acc_rad_s2), 0.5)
    dt = max(float(control_dt), 0.005)

    # C2 raised-cosine ramps: peak acceleration a_peak = (pi / 2) * v_max / t_ramp
    t_ramp = (0.5 * math.pi) * v_max / a_max
    s_ramp = 0.5 * v_max * t_ramp
    interp = PchipInterpolator(cum_s, wps, axis=0) if len(wps) >= 3 else None

    if total_s >= 2.0 * s_ramp:
        t_cruise = (total_s - 2.0 * s_ramp) / v_max
        total_t = 2.0 * t_ramp + t_cruise
    else:
        t_cruise = 0.0
        vel_dur = (0.5 * math.pi) * total_s / v_max
        acc_dur = math.sqrt(0.5 * (math.pi**2) * total_s / a_max)
        total_t = max(min_steps * dt, vel_dur, acc_dur)

    def _eval(n_steps: int) -> np.ndarray:
        if total_s >= 2.0 * s_ramp:
            ts = np.linspace(0.0, total_t, n_steps + 1)
            sq = np.empty_like(ts)
            for i, t in enumerate(ts):
                if t <= t_ramp:
                    sq[i] = 0.5 * v_max * (t - (t_ramp / math.pi) * math.sin(math.pi * t / t_ramp))
                elif t <= t_ramp + t_cruise:
                    sq[i] = s_ramp + v_max * (t - t_ramp)
                else:
                    td = total_t - t
                    sq[i] = total_s - 0.5 * v_max * (
                        td - (t_ramp / math.pi) * math.sin(math.pi * td / t_ramp)
                    )
        else:
            u = np.linspace(0.0, 1.0, n_steps + 1)
            sq = total_s * 0.5 * (1.0 - np.cos(math.pi * u))
        sq = np.clip(sq, 0.0, total_s)
        if interp is not None:
            pts = np.asarray(interp(sq), dtype=np.float64)
        else:
            frac = (sq / total_s)[:, None]
            pts = (1.0 - frac) * wps[0:1] + frac * wps[1:2]
        pts[0] = wps[0]
        pts[-1] = wps[-1]
        return pts

    n_steps = max(min_steps, math.ceil(total_t / dt - 1e-9))
    out = _eval(n_steps)
    # When the PCHIP curvature makes a local peak speed slightly exceed the limit, add steps until it
    # holds strictly
    peak_vel = float(np.max(np.abs(np.diff(out, axis=0)))) / dt
    if peak_vel > v_max * 1.02:
        n_steps = max(n_steps + 1, math.ceil(n_steps * (peak_vel / v_max)))
        out = _eval(n_steps)

    return out if include_start else out[1:]


def plan_cartesian_segment(
    kinematics: ArmKinematics,
    start_q: np.ndarray,
    goal_pose: np.ndarray,
    control_dt: float,
    *,
    lin_speed: float = 0.18,
    rot_speed: float = 1.3,
    max_joint_vel: float = 1.55,
    min_steps: int = 3,
    profile: str = "s_curve",
) -> np.ndarray:
    """Joint targets per row moving the TCP from the pose of start_q to goal_pose along a Cartesian
    straight line with SLERP orientation."""
    q_curr = np.asarray(start_q, dtype=np.float64)
    start = kinematics.tcp_pose(q_curr)
    goal = np.asarray(goal_pose, dtype=np.float64)
    distance = float(np.linalg.norm(goal[:3, 3] - start[:3, 3]))
    angle = float(Rotation.from_matrix(start[:3, :3].T @ goal[:3, :3]).magnitude())
    if distance < 1e-4 and angle < 1e-3:
        return q_curr.reshape(1, -1)

    # Peak-to-mean speed ratio of the raised cosine is pi/2 ~ 1.571 (tighter than 1.875 of the quintic,
    # with smooth start and end acceleration)
    peak_factor = 1.571 if profile == "s_curve" else 1.875
    dur = max(
        min_steps * control_dt,
        peak_factor * distance / max(lin_speed, 0.02),
        peak_factor * angle / max(rot_speed, 0.2),
    )
    rows = max(min_steps, math.ceil(dur / control_dt - 1e-9))
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix([start[:3, :3], goal[:3, :3]]))

    def _solve_for_rows(n_rows: int) -> np.ndarray:
        u = np.arange(1, n_rows + 1, dtype=np.float64) / n_rows
        if profile == "s_curve":
            prog = 0.5 * (1.0 - np.cos(math.pi * u))
        else:
            prog = u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
        path = []
        q = q_curr
        for s in prog:
            wp = np.eye(4)
            wp[:3, :3] = slerp([float(s)]).as_matrix()[0]
            wp[:3, 3] = start[:3, 3] + (goal[:3, 3] - start[:3, 3]) * float(s)
            try:
                nxt = kinematics.solve(wp, q, global_search=False)
            except IKError as err:
                raise ExpertFailure(f"straight path: {err}") from err
            if float(np.abs(nxt - q).max()) > MAX_JOINT_JUMP_RAD:
                raise ExpertFailure("straight path crossed a joint configuration branch")
            path.append(nxt)
            q = nxt
        return np.asarray(path, dtype=np.float64)

    try:
        path = _solve_for_rows(rows)
    except ExpertFailure:
        if rows < 45:
            rows = min(80, rows * 2)
            path = _solve_for_rows(rows)
        else:
            raise
    # Check the per-step joint speed limit (against sudden joint overspeed near singularities)
    full = np.vstack([q_curr.reshape(1, -1), path])
    peak_jv = float(np.max(np.abs(np.diff(full, axis=0)))) / control_dt
    if peak_jv > max_joint_vel * 1.10:
        scale = peak_jv / max_joint_vel
        rows2 = max(rows + 1, math.ceil(rows * scale))
        if rows2 <= 160:
            path = _solve_for_rows(rows2)
    return path


def sample_joint_segment(
    waypoints: np.ndarray,
    *,
    max_vel: float = 1.55,
    max_acc: float = 4.2,
    max_step_rad: float = 0.025,
    phase: str = "",
) -> PathSegment:
    """Sample a dense geometric path segment in joint space with PCHIP or linearly (no timing)."""
    raw = np.asarray(waypoints, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    kept = [raw[0]]
    for k in range(1, len(raw)):
        if float(np.max(np.abs(raw[k] - kept[-1]))) > 1e-6:
            kept.append(raw[k])
    wps = np.asarray(kept, dtype=np.float64)
    if len(wps) <= 1:
        return PathSegment(
            q=wps[:1].copy(),
            v_lim=np.zeros((0,), dtype=np.float64),
            a_lim=np.zeros((0,), dtype=np.float64),
            phase=phase,
        )

    seg_d = np.max(np.abs(np.diff(wps, axis=0)), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_d)])
    total_s = float(cum_s[-1])
    n_edges = max(2, math.ceil(total_s / max(float(max_step_rad), 1e-3)))
    sq = np.linspace(0.0, total_s, n_edges + 1)
    if len(wps) >= 3:
        pts = np.asarray(PchipInterpolator(cum_s, wps, axis=0)(sq), dtype=np.float64)
    else:
        frac = (sq / total_s)[:, None]
        pts = (1.0 - frac) * wps[0:1] + frac * wps[1:2]
    pts[0] = wps[0]
    pts[-1] = wps[-1]
    v_cap = max(float(max_vel), 0.1)
    a_cap = max(float(max_acc), 0.5)
    return PathSegment(
        q=pts,
        v_lim=np.full(n_edges, v_cap, dtype=np.float64),
        a_lim=np.full(n_edges, a_cap, dtype=np.float64),
        phase=phase,
    )


def sample_cartesian_segment(
    kinematics: ArmKinematics,
    start_q: np.ndarray,
    goal_pose: np.ndarray,
    *,
    lin_speed: float = 0.18,
    rot_speed: float = 1.3,
    max_joint_vel: float = 1.55,
    max_joint_acc: float = 3.8,
    step_m: float = 0.005,
    step_rad: float = 0.04,
    phase: str = "",
) -> PathSegment:
    """Sample a dense joint path segment along a Cartesian straight line with SLERP, converting the
    end-effector speed limit exactly into per-edge joint speed limits."""
    q_curr = np.asarray(start_q, dtype=np.float64)
    start = kinematics.tcp_pose(q_curr)
    goal = np.asarray(goal_pose, dtype=np.float64)
    distance = float(np.linalg.norm(goal[:3, 3] - start[:3, 3]))
    angle = float(Rotation.from_matrix(start[:3, :3].T @ goal[:3, :3]).magnitude())
    if distance < 1e-4 and angle < 1e-3:
        return PathSegment(
            q=q_curr.reshape(1, -1).copy(),
            v_lim=np.zeros((0,), dtype=np.float64),
            a_lim=np.zeros((0,), dtype=np.float64),
            phase=phase,
        )

    n_steps = max(
        4,
        math.ceil(distance / max(float(step_m), 1e-3)),
        math.ceil(angle / max(float(step_rad), 1e-2)),
    )
    n_steps = min(80, n_steps)
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix([start[:3, :3], goal[:3, :3]]))

    def _solve_geom(n_edges: int) -> np.ndarray:
        pts = [q_curr]
        q = q_curr
        for k in range(1, n_edges + 1):
            frac = k / n_edges
            wp = np.eye(4)
            wp[:3, :3] = slerp([frac]).as_matrix()[0]
            wp[:3, 3] = start[:3, 3] + (goal[:3, 3] - start[:3, 3]) * frac
            try:
                nxt = kinematics.solve(wp, q, global_search=False)
            except IKError as err:
                raise ExpertFailure(f"straight path: {err}") from err
            if float(np.abs(nxt - q).max()) > MAX_JOINT_JUMP_RAD:
                raise ExpertFailure("straight path crossed a joint configuration branch")
            pts.append(nxt)
            q = nxt
        return np.asarray(pts, dtype=np.float64)

    try:
        q_pts = _solve_geom(n_steps)
    except ExpertFailure:
        if n_steps < 45:
            n_steps = min(80, n_steps * 2)
            q_pts = _solve_geom(n_steps)
        else:
            raise

    n_edges = len(q_pts) - 1
    dp = distance / n_edges
    dtheta = angle / n_edges
    v_jmax = max(float(max_joint_vel), 0.1)
    a_jmax = max(float(max_joint_acc), 0.5)
    t_cart = max(dp / max(float(lin_speed), 0.02), dtheta / max(float(rot_speed), 0.2), 1e-6)
    ds_q = np.max(np.abs(np.diff(q_pts, axis=0)), axis=1)
    dt_edge = np.maximum(t_cart, ds_q / v_jmax)
    v_lim = np.minimum(v_jmax, np.where(ds_q > 1e-7, ds_q / np.maximum(dt_edge, 1e-6), v_jmax))
    a_lim = np.full(n_edges, a_jmax, dtype=np.float64)
    return PathSegment(q=q_pts, v_lim=v_lim, a_lim=a_lim, phase=phase)


def _polyline_arc_lengths(q_pts: np.ndarray) -> np.ndarray:
    if len(q_pts) <= 1:
        return np.zeros((len(q_pts),), dtype=np.float64)
    ds = np.max(np.abs(np.diff(q_pts, axis=0)), axis=1)
    return np.concatenate([[0.0], np.cumsum(ds)])


def _split_segment_prefix(
    seg: PathSegment, cut_s: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut the part of seg before arc length cut_s; returns (q_prefix, v_lim_prefix, a_lim_prefix, p_cut)."""
    cum_s = _polyline_arc_lengths(seg.q)
    total_s = float(cum_s[-1])
    cut_s = float(np.clip(cut_s, 0.0, total_s))
    idx = int(np.searchsorted(cum_s, cut_s, side="right")) - 1
    idx = max(0, min(idx, len(seg.q) - 2))
    seg_len = float(cum_s[idx + 1] - cum_s[idx])
    alpha = (cut_s - float(cum_s[idx])) / seg_len if seg_len > 1e-9 else 0.0
    p_cut = (1.0 - alpha) * seg.q[idx] + alpha * seg.q[idx + 1]
    if alpha <= 1e-6:
        return (
            seg.q[: idx + 1].copy(),
            seg.v_lim[:idx].copy(),
            seg.a_lim[:idx].copy(),
            seg.q[idx].copy(),
        )
    if alpha >= 1.0 - 1e-6:
        return (
            seg.q[: idx + 2].copy(),
            seg.v_lim[: idx + 1].copy(),
            seg.a_lim[: idx + 1].copy(),
            seg.q[idx + 1].copy(),
        )
    q_pref = np.vstack([seg.q[: idx + 1], p_cut.reshape(1, -1)])
    v_pref = np.concatenate([seg.v_lim[:idx], [seg.v_lim[idx]]])
    a_pref = np.concatenate([seg.a_lim[:idx], [seg.a_lim[idx]]])
    return q_pref, v_pref, a_pref, p_cut


def _split_segment_suffix(
    seg: PathSegment, cut_s: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut the part of seg after arc length cut_s; returns (q_suffix, v_lim_suffix, a_lim_suffix, p_cut)."""
    cum_s = _polyline_arc_lengths(seg.q)
    total_s = float(cum_s[-1])
    cut_s = float(np.clip(cut_s, 0.0, total_s))
    idx = int(np.searchsorted(cum_s, cut_s, side="right")) - 1
    idx = max(0, min(idx, len(seg.q) - 2))
    seg_len = float(cum_s[idx + 1] - cum_s[idx])
    alpha = (cut_s - float(cum_s[idx])) / seg_len if seg_len > 1e-9 else 0.0
    p_cut = (1.0 - alpha) * seg.q[idx] + alpha * seg.q[idx + 1]
    if alpha <= 1e-6:
        return seg.q[idx:].copy(), seg.v_lim[idx:].copy(), seg.a_lim[idx:].copy(), seg.q[idx].copy()
    if alpha >= 1.0 - 1e-6:
        return (
            seg.q[idx + 1 :].copy(),
            seg.v_lim[idx + 1 :].copy(),
            seg.a_lim[idx + 1 :].copy(),
            seg.q[idx + 1].copy(),
        )
    q_suf = np.vstack([p_cut.reshape(1, -1), seg.q[idx + 1 :]])
    v_suf = np.concatenate([[seg.v_lim[idx]], seg.v_lim[idx + 1 :]])
    a_suf = np.concatenate([[seg.a_lim[idx]], seg.a_lim[idx + 1 :]])
    return q_suf, v_suf, a_suf, p_cut


def blend_two_segments(
    seg_a: PathSegment,
    seg_b: PathSegment,
    *,
    blend_frac_a: float = 0.25,
    blend_frac_b: float = 0.25,
    max_blend_rad_a: float = 0.28,
    max_blend_rad_b: float = 0.16,
    n_blend_steps: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], tuple[int, int]]:
    """Insert a quadratic Bezier fillet inside the convex hull at the corner between two neighbouring
    paths; returns the joined polyline and the index range of the fillet.

    Fillet points lie strictly inside the hull of (P0, Q_corner, P3), never cross joint limits, and the
    radius can be reduced directly when a collision check fails.
    """
    if len(seg_a.q) <= 1 and len(seg_b.q) <= 1:
        q0 = seg_b.q[:1] if len(seg_b.q) >= 1 else seg_a.q[:1]
        return q0.copy(), np.zeros((0,)), np.zeros((0,)), [], (0, 0)
    if len(seg_a.q) <= 1:
        return (
            seg_b.q.copy(),
            seg_b.v_lim.copy(),
            seg_b.a_lim.copy(),
            [seg_b.phase] * len(seg_b.v_lim),
            (0, 0),
        )
    if len(seg_b.q) <= 1:
        return (
            seg_a.q.copy(),
            seg_a.v_lim.copy(),
            seg_a.a_lim.copy(),
            [seg_a.phase] * len(seg_a.v_lim),
            (0, 0),
        )

    len_a = float(_polyline_arc_lengths(seg_a.q)[-1])
    len_b = float(_polyline_arc_lengths(seg_b.q)[-1])
    r_a = min(max(0.0, float(blend_frac_a)) * len_a, max(0.0, float(max_blend_rad_a)))
    r_b = min(max(0.0, float(blend_frac_b)) * len_b, max(0.0, float(max_blend_rad_b)))

    if r_a < 1e-4 or r_b < 1e-4 or len_a < 1e-5 or len_b < 1e-5:
        q_all = np.vstack([seg_a.q, seg_b.q[1:]])
        v_all = np.concatenate([seg_a.v_lim, seg_b.v_lim])
        a_all = np.concatenate([seg_a.a_lim, seg_b.a_lim])
        ph_all = [seg_a.phase] * len(seg_a.v_lim) + [seg_b.phase] * len(seg_b.v_lim)
        j_idx = len(seg_a.q) - 1
        return q_all, v_all, a_all, ph_all, (j_idx, j_idx)

    q_pref, v_pref, a_pref, p0 = _split_segment_prefix(seg_a, len_a - r_a)
    q_suf, v_suf, a_suf, p3 = _split_segment_suffix(seg_b, r_b)
    q_corner = 0.5 * (seg_a.q[-1] + seg_b.q[0])

    n_b = max(4, int(n_blend_steps))
    u = np.linspace(0.0, 1.0, n_b + 1)
    # Quadratic Bezier fillet: strictly inside the hull of (p0, q_corner, p3), with start and end
    # tangents along the original polyline
    b_pts = (
        ((1.0 - u) ** 2)[:, None] * p0[None, :]
        + (2.0 * u * (1.0 - u))[:, None] * q_corner[None, :]
        + (u**2)[:, None] * p3[None, :]
    )
    b_pts[0] = p0
    b_pts[-1] = p3

    v_a_end = float(seg_a.v_lim[-1])
    v_b_start = float(seg_b.v_lim[0])
    a_blend = min(float(seg_a.a_lim[-1]), float(seg_b.a_lim[0]))

    v_blend = np.empty(n_b, dtype=np.float64)
    ph_blend: list[str] = []
    for k in range(n_b):
        um = (k + 0.5) / n_b
        ph_blend.append(seg_a.phase if um <= 0.5 else seg_b.phase)
        if v_b_start < v_a_end:
            # Decelerating transitions (such as pregrasp->approach, transfer->lower): the second half
            # takes the slow limit early, so it never enters the close segment too fast
            v_blend[k] = v_a_end + (v_b_start - v_a_end) * min(1.0, um / 0.65)
        else:
            # Accelerating transitions (such as retreat->home): past halfway out of the basket, release
            # smoothly to the high limit
            v_blend[k] = v_a_end + (v_b_start - v_a_end) * um
    a_blend_arr = np.full(n_b, a_blend, dtype=np.float64)

    blend_start_idx = len(q_pref) - 1
    blend_end_idx = blend_start_idx + n_b
    q_all = np.vstack([q_pref, b_pts[1:], q_suf[1:]])
    v_all = np.concatenate([v_pref, v_blend, v_suf])
    a_all = np.concatenate([a_pref, a_blend_arr, a_suf])
    ph_all = [seg_a.phase] * len(v_pref) + ph_blend + [seg_b.phase] * len(v_suf)
    return q_all, v_all, a_all, ph_all, (blend_start_idx, blend_end_idx)


def time_parameterize_polyline(
    q_pts: np.ndarray,
    v_lim_edges: np.ndarray,
    a_lim_edges: np.ndarray,
    edge_phases: list[str],
    control_dt: float,
    *,
    v_start: float = 0.0,
    v_end: float = 0.0,
    max_step_rad: float = 0.112,
    min_steps: int = 2,
    include_start: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """1D forward/backward speed envelope planning over the joined geometric paths (a simplified
    TOPP), without stops at intermediate transitions.

    It respects the per-edge speed and acceleration limits, the centripetal acceleration in curves and
    the largest per-step change max_step_rad,
    and keeps the original phase order when resampling to the fixed control_dt (at least 1 frame per
    segment).
    """
    pts_raw = np.asarray(q_pts, dtype=np.float64)
    if pts_raw.ndim == 1:
        pts_raw = pts_raw.reshape(1, -1)
    if len(pts_raw) <= 1:
        ph0 = [edge_phases[0]] if edge_phases else [""]
        return (pts_raw[:1].copy(), ph0) if include_start else (np.zeros((0, pts_raw.shape[1])), [])

    # Drop degenerate zero-length edges
    q_list = [pts_raw[0]]
    v_list: list[float] = []
    a_list: list[float] = []
    p_list: list[str] = []
    for i in range(len(pts_raw) - 1):
        d = float(np.max(np.abs(pts_raw[i + 1] - q_list[-1])))
        if d > 1e-7:
            q_list.append(pts_raw[i + 1])
            v_list.append(max(float(v_lim_edges[i]), 0.05))
            a_list.append(max(float(a_lim_edges[i]), 0.4))
            p_list.append(
                edge_phases[i] if i < len(edge_phases) else (p_list[-1] if p_list else "")
            )
    if len(q_list) <= 1:
        ph0 = [edge_phases[0]] if edge_phases else [""]
        return (pts_raw[:1].copy(), ph0) if include_start else (np.zeros((0, pts_raw.shape[1])), [])

    q = np.asarray(q_list, dtype=np.float64)
    v_lim = np.asarray(v_list, dtype=np.float64)
    a_lim = np.asarray(a_list, dtype=np.float64)
    m = len(v_lim)
    dt = max(float(control_dt), 0.005)

    dq = np.diff(q, axis=0)
    ds = np.max(np.abs(dq), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(ds)])
    total_s = float(cum_s[-1])
    u_dir = dq / ds[:, None]

    # 1. Local vertex speed limits (edge limits + centripetal limit from curvature + step guard at sharp angles)
    v = np.empty(m + 1, dtype=np.float64)
    v[0] = min(max(0.0, float(v_start)), v_lim[0])
    v[m] = min(max(0.0, float(v_end)), v_lim[-1])
    for i in range(1, m):
        v_cap = min(v_lim[i - 1], v_lim[i])
        du = float(np.max(np.abs(u_dir[i] - u_dir[i - 1])))
        if du > 1e-6:
            a_loc = min(a_lim[i - 1], a_lim[i])
            ds_eff = max(0.5 * (ds[i - 1] + ds[i]), 0.010)
            kappa = du / ds_eff
            v_curv = math.sqrt(0.90 * a_loc / kappa)
            v_kink = (1.15 * a_loc * dt) / du
            v_cap = min(v_cap, v_curv, v_kink)
        v[i] = max(0.02, v_cap)

    # 2. Forward acceleration sweep
    for i in range(m):
        v_reach = math.sqrt(v[i] * v[i] + 2.0 * a_lim[i] * ds[i])
        if v_reach < v[i + 1]:
            v[i + 1] = v_reach

    # 3. Backward deceleration sweep
    for i in range(m - 1, -1, -1):
        v_reach = math.sqrt(v[i + 1] * v[i + 1] + 2.0 * a_lim[i] * ds[i])
        if v_reach < v[i]:
            v[i] = v_reach

    # 4. Exact time per edge (constant acceleration along the arc)
    v_avg = np.maximum(0.5 * (v[:-1] + v[1:]), 1e-3)
    dt_edges = ds / v_avg
    t_nodes = np.concatenate([[0.0], np.cumsum(dt_edges)])
    total_t = float(t_nodes[-1])

    interp = PchipInterpolator(cum_s, q, axis=0) if len(q) >= 3 else None

    def _sample(n_steps: int) -> tuple[np.ndarray, list[str]]:
        ts = np.linspace(0.0, total_t, n_steps + 1)
        sq = np.empty_like(ts)
        ph: list[str] = []
        edge_idx = np.clip(np.searchsorted(t_nodes, ts, side="right") - 1, 0, m - 1)
        for k, (t_val, ei) in enumerate(zip(ts, edge_idx, strict=False)):
            dti = float(dt_edges[ei])
            tau = float(t_val - t_nodes[ei])
            acc = float(v[ei + 1] - v[ei]) / max(dti, 1e-9)
            s_loc = float(v[ei]) * tau + 0.5 * acc * tau * tau
            sq[k] = float(cum_s[ei]) + float(np.clip(s_loc, 0.0, float(ds[ei])))
            ph.append(p_list[int(ei)])
        sq = np.clip(sq, 0.0, total_s)
        if interp is not None:
            out = np.asarray(interp(sq), dtype=np.float64)
        else:
            frac = (sq / total_s)[:, None]
            out = (1.0 - frac) * q[0:1] + frac * q[1:2]
        out[0] = q[0]
        out[-1] = q[-1]
        return out, ph

    n_steps = max(min_steps, math.ceil(total_t / dt - 1e-9))
    out, ph = _sample(n_steps)

    # 5. Strict per-step clamp (the offline test contract of < 0.12 rad/step)
    v_ceiling = min(float(max_step_rad) / dt, float(np.max(v_lim)) * 1.06)
    for _ in range(2):
        peak_vel = float(np.max(np.abs(np.diff(out, axis=0)))) / dt
        if peak_vel <= v_ceiling:
            break
        n_steps = max(n_steps + 1, math.ceil(n_steps * (peak_vel / v_ceiling)))
        out, ph = _sample(n_steps)

    res_q = out if include_start else out[1:]
    res_ph = ph if include_start else ph[1:]

    # 6. With two different phases, the first and the last phase keep at least 1 output frame each
    # (the phase contract)
    distinct_expected: list[str] = []
    for name in p_list:
        if not distinct_expected or distinct_expected[-1] != name:
            distinct_expected.append(name)
    if len(distinct_expected) == 2 and len(res_ph) >= 2:
        if distinct_expected[0] not in res_ph:
            res_ph[0] = distinct_expected[0]
        if distinct_expected[1] not in res_ph:
            res_ph[-1] = distinct_expected[1]

    return res_q, res_ph
