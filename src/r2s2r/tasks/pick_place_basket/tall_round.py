"""Special rules for tall round objects (upright drink bottles, cans). Depends only on numpy /
scipy; shared by the expert and the in-basket success check.

For objects taller than 75 mm the v13 expert grasps at max(0.54 h, h - 46 mm), which for drink
bottles is the neck or shoulder: heavy bottles slip on lift, and when the neck is too thin the
closed opening is more than 16 mm narrower than the full bottle width, so the grasp is judged as
missed. The success check also requires the CoM to be no higher than the 95 mm basket rim, so an
upright tall bottle fails no matter how well it is placed.

Objects satisfying is_tall_round use three rules instead; all others keep v13 behaviour exactly:
1. Grasp the body: find the body section from the horizontal cross-section widths of the
   collision convex hull, grasp near 0.45 x height, and do not let palm avoidance push the grasp
   above the body section;
2. Steep side approach (58°-82°) so the palm and wrist camera clear the body from the side;
3. Success check: when standing upright on the basket floor (lowest point ≤ 20 mm above the
   floor), the CoM may be above the rim.

Criteria: height ≥ 115 mm (≥ 20 mm above the rim), near-circular top-view outline (ratio of the
two widths ≥ 0.85), and the object upright. Of the 26 captured assets, 18 bottles/cans qualify;
the milk cartons have outline ratios 0.71 / 0.74, and the rest are all below 115 mm.
"""

from __future__ import annotations

import numpy as np

TALL_ROUND_MIN_HEIGHT_M = 0.115
TALL_ROUND_MIN_ASPECT = 0.85
TALL_ROUND_UPRIGHT_COS = 0.95  # object z axis within ~18° of vertical

BODY_WIDTH_FRACTION = 0.92  # cross-section ≥ 92% of the widest counts as body
BODY_GRASP_RATIO = 0.42  # preferred grasp height / object height (near half/full-bottle CoM)
BODY_LOW_RATIO = 0.28  # lower bound of grasp height / object height
BODY_HIGH_RATIO = 0.55  # strict upper bound: never climb onto the bottle shoulder/neck
BODY_EDGE_MARGIN_M = 0.015  # pad stays this far from body-section ends (pad ~26 mm wide)
SLICE_STEP_M = 0.002

STEEP_TILTS_DEG = (62.0, 66.0, 70.0, 74.0, 78.0, 82.0)
STEEP_FALLBACK_TILTS_DEG = (58.0, 62.0, 66.0, 70.0, 74.0, 78.0, 82.0)
STEEP_IDEAL_TILT_DEG = 76.0  # nominal far-reach side grasp; scaled down for close-in objects
# Adaptive insertion-depth candidates past the bottle centre along the horizontal side approach (m).
# Pass 1 requires at least 12 mm past centre; Pass 2 may relax to 8 mm (never 0 mm fingertip pinch).
BODY_INSERT_DEPTHS_M = (0.028, 0.024, 0.020, 0.016, 0.012)
BODY_INSERT_FALLBACK_DEPTHS_M = (0.028, 0.024, 0.020, 0.016, 0.012, 0.008)
BODY_INSERT_PREFERRED_M = 0.020  # tilt search may stop early only at this insertion depth or deeper

FLOOR_TOLERANCE_M = 0.020  # success: lowest point ≤ this above the floor = standing on it


def is_round_upright(bounds_m, pose=None) -> bool:
    """Whether the object has a near-circular horizontal footprint and stands upright (covers tall
    bottles/cans as well as shorter round jars such as gum bottles)."""
    b = np.asarray(bounds_m, dtype=np.float64)
    ext = b[1] - b[0]
    if min(ext[0], ext[1]) / max(ext[0], ext[1], 1e-9) < TALL_ROUND_MIN_ASPECT:
        return False
    return not (
        pose is not None
        and float(np.asarray(pose, dtype=np.float64)[2, 2]) < TALL_ROUND_UPRIGHT_COS
    )


def is_tall_round(bounds_m, pose=None) -> bool:
    """bounds_m is the bounding box in the object frame (z up); if pose is given, the object must
    also be upright."""
    b = np.asarray(bounds_m, dtype=np.float64)
    ext = b[1] - b[0]
    if ext[2] < TALL_ROUND_MIN_HEIGHT_M:
        return False
    return is_round_upright(b, pose)


def _slice_points(hull_m: np.ndarray, simplices: np.ndarray, z: float) -> np.ndarray:
    pts = []
    tri = hull_m[simplices]  # (F, 3, 3)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        za, zb = tri[:, a, 2], tri[:, b, 2]
        cross = (za - z) * (zb - z) < 0.0
        if np.any(cross):
            t = (z - za[cross]) / (zb[cross] - za[cross])
            pts.append(tri[cross, a, :2] + t[:, None] * (tri[cross, b, :2] - tri[cross, a, :2]))
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def hull_slice_widths(hull_m, heights_rel) -> np.ndarray:
    """Narrowest horizontal cross-section width of the hull per height (relative to the hull base):
    the minimum projected width over 18 directions."""
    from scipy.spatial import ConvexHull

    hull = np.asarray(hull_m, dtype=np.float64)
    simplices = ConvexHull(hull).simplices
    z0 = float(hull[:, 2].min())
    dirs = np.stack(
        [np.cos(np.radians(np.arange(0, 180, 10))), np.sin(np.radians(np.arange(0, 180, 10)))],
        axis=1,
    )
    widths = []
    for h in heights_rel:
        p = _slice_points(hull, simplices, z0 + float(h))
        if len(p) < 3:
            widths.append(0.0)
            continue
        proj = p @ dirs.T
        widths.append(float((proj.max(0) - proj.min(0)).min()))
    return np.asarray(widths)


def body_grasp_band(hull_m):
    """Grasp-height band on the body section (relative to the hull base, m): returns
    (lo, hi, target), or None if no body section is found."""
    hull = np.asarray(hull_m, dtype=np.float64)
    height = float(np.ptp(hull[:, 2]))
    zs = np.arange(0.05 * height, 0.95 * height, SLICE_STEP_M)
    widths = hull_slice_widths(hull, zs)
    if not len(widths) or widths.max() <= 0.0:
        return None
    body = widths >= BODY_WIDTH_FRACTION * widths.max()
    runs, start = [], None  # contiguous body sections [z_lo, z_hi]
    for i, flag in enumerate(body):
        if flag and start is None:
            start = i
        if (not flag or i == len(body) - 1) and start is not None:
            end = i if flag else i - 1
            runs.append((float(zs[start]), float(zs[end])))
            start = None
    target = BODY_GRASP_RATIO * height
    candidates = []
    for z_lo, z_hi in runs:
        lo = max(BODY_LOW_RATIO * height, z_lo + BODY_EDGE_MARGIN_M)
        hi = min(BODY_HIGH_RATIO * height, z_hi - BODY_EDGE_MARGIN_M)
        if hi >= lo:
            candidates.append((lo, hi, float(np.clip(target, lo, hi))))
    if not candidates:
        return None
    return min(candidates, key=lambda c: abs(c[2] - target))
