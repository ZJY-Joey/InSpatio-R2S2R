"""Time offset between a moving wrist camera's frame times and its arm's joint feedback, measured
on the static table only.

A frame is exposed at its time stamp plus ``dt`` on the feedback clock. For every pair of
consecutive frames, corners on the table (not on any object's mask, not on the fingers, away from
the image border) are tracked. For a candidate ``dt`` each corner of the first frame is cast onto
the table plane through that frame's camera pose (hand-eye on the feedback at stamp + ``dt``) and
projected into the second frame through its pose; the pair's error is the median distance to
where the corner was tracked. The offset minimizes the mean error over the pairs in which the
camera moves, pooled over the episodes given. Objects and tool points play no part.
"""

from __future__ import annotations

import numpy as np

from r2s2r.datasets.episode_log import EpisodeLog
from r2s2r.real2sim.assembly import silhouette as sil
from r2s2r.real2sim.assembly.registration import finger_mask
from r2s2r.real2sim.assembly.station_layer import Station
from r2s2r.real2sim.assembly.world import Task

GRID = np.round(np.arange(-0.200, 0.2001, 0.002), 4)  # candidate offsets, seconds
BORDER, MIN_MOTION, MIN_PAIRS, FINGER_GROW, OBJECT_GROW = 12, 2.0, 30, 20, 10


def pair_errors(
    station: Station, task: Task, log: EpisodeLog, arm: str, frames
) -> np.ndarray | None:
    """Transfer error (grid, pairs) of one episode's wrist camera over the pairs in which the
    camera moves, or None when the arm stands still or too few pairs move."""
    import cv2

    view, model, z = station.wrist_view(arm), station.arms[arm], station.table_z
    times = log.frame_times[view.key]
    rows = log.measured(arm, times)
    if float(np.ptp(rows[:, :-1], axis=0).max()) < 0.01:
        return None
    width, height = view.size
    inner = np.zeros((height, width), bool)
    inner[BORDER:-BORDER, BORDER:-BORDER] = True
    fingers: dict[int, np.ndarray] = {}
    pairs, previous = [], None
    for k, image in enumerate(frames):
        if k >= len(times):
            break
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        taken = np.zeros(gray.shape, bool)
        for item in task.objects.values():
            mask = item.cue.mask(image, view.key, "wrist", k)
            if mask is not None:
                taken |= sil.filled(mask)
        key = round(float(rows[k, -1]) * 2000)
        if key not in fingers:
            fingers[key] = finger_mask(model, view, key / 2000, FINGER_GROW)
        usable = inner & ~fingers[key] & ~sil.grown(taken, OBJECT_GROW)
        if previous is not None:
            before, usable_before = previous
            p0 = cv2.goodFeaturesToTrack(before, 300, 0.01, 8, mask=usable_before.astype(np.uint8))
            if p0 is not None and len(p0) >= 20:
                flow = {"winSize": (21, 21), "maxLevel": 3}
                p1, found, _ = cv2.calcOpticalFlowPyrLK(before, gray, p0, None, **flow)
                back, found_back, _ = cv2.calcOpticalFlowPyrLK(gray, before, p1, None, **flow)
                good = (found[:, 0] == 1) & (found_back[:, 0] == 1)
                good &= np.linalg.norm((p0 - back)[:, 0], axis=1) < 0.5
                u0, u1 = p0[good, 0].astype(float), p1[good, 0].astype(float)
                inside = (u1[:, 0] > BORDER) & (u1[:, 0] < width - BORDER)
                inside &= (u1[:, 1] > BORDER) & (u1[:, 1] < height - BORDER)
                u0, u1 = u0[inside], u1[inside]
                keep = usable[np.round(u1[:, 1]).astype(int), np.round(u1[:, 0]).astype(int)]
                if keep.sum() >= 20:
                    pairs.append((k - 1, u0[keep], u1[keep]))
        previous = (gray, usable)
    if not pairs:
        return None
    count = min(k + 1, len(times))
    pair_of = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(pairs)])
    first = np.array([p[0] for p in pairs])[pair_of]
    u0, u1 = np.concatenate([p[1] for p in pairs]), np.concatenate([p[2] for p in pairs])
    rays = np.c_[u0, np.ones(len(u0))] @ np.linalg.inv(view.kmat).T
    corners = np.array(station.record["table"]["corners_m"], float)
    side_u, side_v = corners[1] - corners[0], corners[3] - corners[0]
    error = np.full((len(GRID), len(pairs)), np.nan)
    motion = np.full((len(GRID), len(pairs)), np.nan)
    for g, dt in enumerate(GRID):
        poses = station.camera_poses(view.key, log.measured(arm, times[:count] + dt))
        r0, c0 = poses[first, :3, :3], poses[first, :3, 3]
        r1, c1 = poses[first + 1, :3, :3], poses[first + 1, :3, 3]
        direction = np.einsum("nij,nj->ni", r0, rays)
        reach = (z - c0[:, 2]) / direction[:, 2]
        hit = c0 + reach[:, None] * direction
        s = (hit[:, :2] - corners[0]) @ side_u / (side_u @ side_u)
        t = (hit[:, :2] - corners[0]) @ side_v / (side_v @ side_v)
        on_table = (reach > 0) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
        seen = np.einsum("nji,nj->ni", r1, hit - c1) @ view.kmat.T
        seen = seen[:, :2] / seen[:, 2:3]
        for i in range(len(pairs)):
            chosen = (pair_of == i) & on_table
            if chosen.sum() >= 15:
                error[g, i] = np.median(np.linalg.norm(seen[chosen] - u1[chosen], axis=1))
                motion[g, i] = np.median(np.linalg.norm(seen[chosen] - u0[chosen], axis=1))
    zero = int(np.argmin(np.abs(GRID)))
    moving = (
        np.isfinite(motion[zero]) & (motion[zero] > MIN_MOTION) & np.all(np.isfinite(error), axis=0)
    )
    return error[:, moving] if moving.sum() >= MIN_PAIRS else None


def best_offset(cost: np.ndarray) -> float:
    """The grid offset of least cost, refined with a parabola through its neighbours."""
    i = int(np.nanargmin(cost))
    if 0 < i < len(cost) - 1:
        a, b, c = cost[i - 1], cost[i], cost[i + 1]
        if a - 2 * b + c > 0:
            return float(GRID[i] + 0.5 * (a - c) / (a - 2 * b + c) * (GRID[1] - GRID[0]))
    return float(GRID[i])


def pooled_offset(errors: list[np.ndarray]) -> dict:
    """One camera's offset from the pair errors of several episodes, with a bootstrap spread."""
    pooled = np.concatenate(errors, axis=1)
    cost = pooled.mean(axis=1)
    rng = np.random.default_rng(0)
    draws = [
        best_offset(pooled[:, rng.integers(0, pooled.shape[1], pooled.shape[1])].mean(axis=1))
        for _ in range(300)
    ]
    offset = best_offset(cost)
    return {
        "dt_s": offset,
        "dt_bootstrap_std_s": float(np.std(draws)),
        "pairs": int(pooled.shape[1]),
        "error_px_at_dt": float(np.interp(offset, GRID, cost)),
        "error_px_at_0": float(cost[int(np.argmin(np.abs(GRID)))]),
        "per_episode_dt_s": [best_offset(e.mean(axis=1)) for e in errors],
    }
