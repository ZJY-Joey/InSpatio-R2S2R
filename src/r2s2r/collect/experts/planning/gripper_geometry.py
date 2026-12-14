"""Measured PiPER gripper and wrist camera geometry in the TCP frame."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RadialProfile:
    """Axisymmetric outer-radius envelope r(z) of an upright round object in its local frame.

    Using r(z) instead of a square axis-aligned bounding box eliminates both the corner-inflation
    false collisions at oblique (e.g. 45 deg) radial approaches and the full-width brick over a
    tapered bottle neck.
    """

    z_min: float
    z_max: float
    step_m: float
    radii_m: np.ndarray  # (K,) conservative concave outer radius at each z_min + k * step_m
    center_xy: np.ndarray  # (2,) horizontal centre in the object frame

    def max_radius_for_z(self, z_vals: np.ndarray, margin_m: float) -> np.ndarray:
        """Maximum envelope radius within [z - margin_m, z + margin_m] for each z in z_vals."""
        k_max = len(self.radii_m) - 1
        pad_bins = max(1, math.ceil(max(0.0, float(margin_m)) / self.step_m))
        if pad_bins <= 3:
            mid = np.clip(np.round((z_vals - self.z_min) / self.step_m).astype(int), 0, k_max)
            out = self.radii_m[mid].copy()
            for d in range(1, pad_bins + 1):
                out = np.maximum(out, self.radii_m[np.clip(mid - d, 0, k_max)])
                out = np.maximum(out, self.radii_m[np.clip(mid + d, 0, k_max)])
            return out
        lo = np.clip(np.floor((z_vals - margin_m - self.z_min) / self.step_m).astype(int), 0, k_max)
        hi = np.clip(np.ceil((z_vals + margin_m - self.z_min) / self.step_m).astype(int), 0, k_max)
        return np.array(
            [float(self.radii_m[a : b + 1].max()) for a, b in zip(lo, hi, strict=False)],
            dtype=np.float64,
        )


def build_radial_profile(hull_m: np.ndarray, *, step_m: float = 0.004) -> RadialProfile:
    """Build a conservative axisymmetric outer-radius profile r(z) from convex hull vertices."""
    hull = np.asarray(hull_m, dtype=np.float64)
    z_min = float(hull[:, 2].min())
    z_max = float(hull[:, 2].max())
    center_xy = 0.5 * (hull[:, :2].min(axis=0) + hull[:, :2].max(axis=0))
    radii = np.hypot(hull[:, 0] - center_xy[0], hull[:, 1] - center_xy[1])

    # Fine 1 mm bucketing keeping the maximum radius at each populated height, then upper concave
    # hull in (z, r) space so even two-ring synthetic cylinders interpolate accurately.
    fine_step = 0.001
    height = max(z_max - z_min, fine_step)
    n_fine = max(2, math.ceil(height / fine_step) + 1)
    bin_ids = np.clip(np.round((hull[:, 2] - z_min) / fine_step).astype(int), 0, n_fine - 1)
    bin_max_r = np.full(n_fine, -1.0, dtype=np.float64)
    np.maximum.at(bin_max_r, bin_ids, radii)
    populated = np.flatnonzero(bin_max_r >= 0.0)
    pts_zr = [(z_min + int(i) * fine_step, float(bin_max_r[i])) for i in populated]
    # Ensure exact endpoints at z_min and z_max
    if pts_zr[0][0] > z_min + 1e-6:
        pts_zr.insert(0, (z_min, pts_zr[0][1]))
    else:
        pts_zr[0] = (z_min, pts_zr[0][1])
    if pts_zr[-1][0] < z_max - 1e-6:
        pts_zr.append((z_max, pts_zr[-1][1]))
    else:
        pts_zr[-1] = (z_max, pts_zr[-1][1])

    # Andrew's monotone chain for the upper concave envelope of (z, r)
    upper: list[tuple[float, float]] = []
    for p in pts_zr:
        while len(upper) >= 2:
            z1, r1 = upper[-2]
            z2, r2 = upper[-1]
            # Cross product (p2 - p1) x (p - p1) >= 0 means left turn (non-concave) -> pop p2
            if (z2 - z1) * (p[1] - r1) - (r2 - r1) * (p[0] - z1) >= 0.0:
                upper.pop()
            else:
                break
        upper.append(p)

    n_grid = max(2, math.ceil(height / step_m) + 1)
    z_grid = np.linspace(z_min, z_max, n_grid)
    actual_step = float(z_grid[1] - z_grid[0]) if n_grid > 1 else step_m
    uz = np.array([p[0] for p in upper], dtype=np.float64)
    ur = np.array([p[1] for p in upper], dtype=np.float64)
    r_grid = np.interp(z_grid, uz, ur)
    return RadialProfile(
        z_min=z_min,
        z_max=z_max,
        step_m=actual_step,
        radii_m=r_grid,
        center_xy=center_xy,
    )


def points_clear_item(
    pts_item: np.ndarray,
    item_bounds_m: np.ndarray,
    *,
    margin_m: float = 0.002,
    radial_profile: RadialProfile | None = None,
) -> bool:
    """Whether object-frame points clear the item (axisymmetric profile if given, else AABB)."""
    if radial_profile is not None:
        z = pts_item[:, 2]
        in_z = (z >= radial_profile.z_min - margin_m) & (z <= radial_profile.z_max + margin_m)
        if not bool(np.any(in_z)):
            return True
        sub = pts_item[in_z]
        r_pt = np.hypot(
            sub[:, 0] - radial_profile.center_xy[0], sub[:, 1] - radial_profile.center_xy[1]
        )
        r_lim = radial_profile.max_radius_for_z(sub[:, 2], margin_m) + margin_m
        return not bool(np.any(r_pt <= r_lim))
    lo = item_bounds_m[0] - margin_m
    hi = item_bounds_m[1] + margin_m
    inside = np.all((pts_item >= lo) & (pts_item <= hi), axis=1)
    return not bool(np.any(inside))


# Dense outline samples of the Piper palm + wrist camera in the TCP frame (measured in robot.usdc:
# gripper_base x in [-42,+33], y in [-82,+82], z in [-138,-73] mm; camera x in [-90.5,-15],
# y in [-74,+34], z in [-138,-90] mm;
# spacing <= 27 mm along X/Y, so a thin 8.5 mm basket wall cannot slip between two corner points!)
def _build_palm_cam_pts() -> np.ndarray:
    pts = []
    # Bottom, middle and top outline of gripper_base (y step ~27 mm, x step 25 mm)
    for z in (-0.073, -0.105, -0.138):
        for y in (-0.083, -0.055, -0.027, 0.0, 0.027, 0.055, 0.083):
            pts.append([-0.042, y, z])
            pts.append([0.033, y, z])
        for x in (-0.017, 0.008):
            pts.append([x, -0.083, z])
            pts.append([x, 0.083, z])
    # camera_link + camera_stand_link (x step ~20 mm, y step ~30 mm)
    for z in (-0.091, -0.115, -0.138):
        for x in (-0.091, -0.072, -0.052):
            for y in (-0.075, -0.045, -0.015, 0.018):
                pts.append([x, y, z])
        pts.append([-0.089, 0.036, z])
    return np.asarray(pts, dtype=np.float64)


PALM_AND_CAM_TCP_PTS = _build_palm_cam_pts()


def _finger_inner_and_outer_tcp_points(opening_m: float) -> np.ndarray:
    """The inner gripping faces of both fingers (y=+-half) and outer outline points (to check exactly
    whether a finger hits an object corner on approach)."""
    half = 0.5 * float(np.clip(opening_m, 0.0, 0.10))
    pts = []
    slices = (
        (0.0005, 0.0115, half, half + 0.008),
        (-0.0220, 0.0160, half, half + 0.013),
        (-0.0460, 0.0210, half, half + 0.020),
        (-0.0720, 0.0270, half, half + 0.026),
    )
    for z, hx, iy, oy in slices:
        for sx in (-1.0, 0.0, 1.0):
            for sy in (-1.0, 1.0):
                pts.append([sx * hx, sy * iy, z])
                if sx != 0.0:
                    pts.append([sx * hx, sy * oy, z])
    return np.asarray(pts, dtype=np.float64)


def ee_clears_item(
    tcp_pose: np.ndarray,
    opening_m: float,
    item_pose: np.ndarray,
    item_bounds_m: np.ndarray,
    *,
    margin_m: float = 0.002,
    check_fingers: bool = True,
    radial_profile: RadialProfile | None = None,
) -> bool:
    """Exact 3D check: at this TCP pose and opening, do the palm, the wrist camera and optionally the
    inner and outer finger faces enter the object (axisymmetric profile if given, else bounding box)."""
    pts_local = (
        np.vstack([PALM_AND_CAM_TCP_PTS, _finger_inner_and_outer_tcp_points(opening_m)])
        if check_fingers
        else PALM_AND_CAM_TCP_PTS
    )
    pts_w = pts_local @ tcp_pose[:3, :3].T + tcp_pose[:3, 3]
    pts_item = (pts_w - item_pose[:3, 3]) @ item_pose[:3, :3]
    return points_clear_item(
        pts_item, item_bounds_m, margin_m=margin_m, radial_profile=radial_profile
    )
