"""Zero-privilege coarse-to-fine RGB-D + CIELAB perception toolkit (NumPy/SciPy only, no OpenCV required)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull


@dataclass
class TablePlane:
    a: float
    b: float
    c: float

    def height_above(self, pts: np.ndarray) -> np.ndarray:
        return pts[:, 2] - (self.a * pts[:, 0] + self.b * pts[:, 1] + self.c)

    def z_at(self, x: float, y: float) -> float:
        return float(self.a * x + self.b * y + self.c)


@dataclass
class ContainerDetection:
    center_xy: np.ndarray  # (2,)
    length_m: float
    width_m: float
    rim_z_m: float
    yaw_rad: float
    n_points: int


@dataclass
class ItemDetection:
    center_xy: np.ndarray  # (2,)
    long_m: float
    short_m: float
    height_m: float
    top_z_m: float
    yaw_long_rad: float
    channel: str  # "depth" | "flat_rgbd"
    n_points: int
    rgb_contrast_frac: float = 0.0


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Vectorized sRGB uint8/float (..., 3) -> CIE L*a*b* (OpenCV-compatible scale: L in [0,100], a/b ~[-128,127])."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.max(initial=0.0) > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    # sRGB to XYZ (D65)
    srgb_to_xyz = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = lin @ srgb_to_xyz.T
    xyz[..., 0] /= 0.95047
    xyz[..., 1] /= 1.00000
    xyz[..., 2] /= 1.08883
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    lum = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([lum, a, b], axis=-1)


def unproject_rgbd_to_world(
    depth_m: np.ndarray,
    rgb: np.ndarray,
    intrinsics: np.ndarray,
    world_from_optical: np.ndarray,
    *,
    z_min: float = 0.08,
    z_max: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject valid OpenCV-optical RGB-D pixels to `(pts_world (N,3), lab (N,3))`."""
    d = np.asarray(depth_m, dtype=np.float64)
    valid = np.isfinite(d) & (d > z_min) & (d < z_max)
    ys, xs = np.nonzero(valid)
    if ys.size == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float32)

    z = d[ys, xs]
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    x_cam = (xs - cx) * z / fx
    y_cam = (ys - cy) * z / fy
    pts_cam = np.stack([x_cam, y_cam, z], axis=-1)
    rot_wo = np.asarray(world_from_optical[:3, :3], dtype=np.float64)
    t = np.asarray(world_from_optical[:3, 3], dtype=np.float64)
    pts_world = pts_cam @ rot_wo.T + t

    lab_full = rgb_to_lab(rgb)
    lab = lab_full[ys, xs]
    return pts_world, lab


def mask_robot_points(
    pts_world: np.ndarray,
    robot_link_positions: np.ndarray | None,
    *,
    radius_m: float = 0.062,
) -> np.ndarray:
    """Return boolean keep-mask removing all points within `radius_m` of known FK robot links."""
    if pts_world.shape[0] == 0 or robot_link_positions is None or len(robot_link_positions) == 0:
        return np.ones(pts_world.shape[0], dtype=bool)
    links = np.asarray(robot_link_positions, dtype=np.float64).reshape(-1, 3)
    keep = np.ones(pts_world.shape[0], dtype=bool)
    r2 = float(radius_m) ** 2
    for lp in links:
        d2 = np.sum((pts_world - lp) ** 2, axis=1)
        keep &= d2 > r2
    return keep


def fit_tilted_table_plane(
    pts_world: np.ndarray,
    *,
    nominal_z: float = 0.0,
    band_low: float = -0.030,
    band_high: float = 0.025,
    inlier_thresh: float = 0.004,
) -> TablePlane:
    """2-pass IRLS plane fit `z = ax + by + c` absorbing camera tilt and table height drift."""
    if pts_world.shape[0] < 20:
        return TablePlane(0.0, 0.0, float(nominal_z))
    mask = (pts_world[:, 2] > nominal_z + band_low) & (pts_world[:, 2] < nominal_z + band_high)
    cand = pts_world[mask]
    if cand.shape[0] < 20:
        return TablePlane(0.0, 0.0, float(nominal_z))

    design = np.column_stack([cand[:, 0], cand[:, 1], np.ones(cand.shape[0])])
    coef, *_ = np.linalg.lstsq(design, cand[:, 2], rcond=None)
    resid = np.abs(cand[:, 2] - design @ coef)
    inliers = cand[resid < inlier_thresh]
    if inliers.shape[0] >= 20:
        design_inliers = np.column_stack([inliers[:, 0], inliers[:, 1], np.ones(inliers.shape[0])])
        coef, *_ = np.linalg.lstsq(design_inliers, inliers[:, 2], rcond=None)
    return TablePlane(float(coef[0]), float(coef[1]), float(coef[2]))


def fit_obb_2d(xy: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Exact minimum-area 2D oriented bounding box -> `(center_xy, long_m, short_m, yaw_long_rad)`."""
    pts = np.asarray(xy, dtype=np.float64)
    if pts.shape[0] < 3:
        ctr = pts.mean(axis=0) if pts.shape[0] else np.zeros(2)
        return ctr, 0.0, 0.0, 0.0
    try:
        hull = ConvexHull(pts)
        hpts = pts[hull.vertices]
    except Exception:
        hpts = pts

    edges = np.roll(hpts, -1, axis=0) - hpts
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    best_area = float("inf")
    best = (hpts.mean(axis=0), 0.0, 0.0, 0.0)
    for ang in angles:
        c, s = math.cos(-ang), math.sin(-ang)
        rot_wo = np.array([[c, -s], [s, c]])
        rot = hpts @ rot_wo.T
        lo = rot.min(axis=0)
        hi = rot.max(axis=0)
        span = hi - lo
        area = float(span[0] * span[1])
        if area < best_area:
            best_area = area
            mid_rot = 0.5 * (lo + hi)
            ctr = mid_rot @ rot_wo  # R^T inverted is R
            if span[0] >= span[1]:
                long_m, short_m, yaw = float(span[0]), float(span[1]), float(ang)
            else:
                long_m, short_m, yaw = float(span[1]), float(span[0]), float(ang + math.pi / 2.0)
            # Normalize yaw into [-pi/2, pi/2)
            yaw = ((yaw + math.pi / 2.0) % math.pi) - math.pi / 2.0
            best = (ctr, long_m, short_m, yaw)
    return best


def _points_in_obb_local(xy: np.ndarray, center_xy: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(-yaw), math.sin(-yaw)
    d = xy - center_xy
    return np.column_stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]])


def bin_rim_present_at_pose(
    pts_world: np.ndarray,
    plane: TablePlane,
    cached_bin: ContainerDetection,
    *,
    wall_band_m: float = 0.015,
    min_pts_per_wall: int = 10,
) -> bool:
    """4-Wall Rim Solidity Lock: returns True iff all 4 perimeter walls still exist at `cached_bin`."""
    if pts_world.shape[0] < 4 * min_pts_per_wall:
        return False
    h = plane.height_above(pts_world)
    rim_pts = pts_world[(h > cached_bin.rim_z_m - 0.045) & (h < cached_bin.rim_z_m + 0.030)]
    if rim_pts.shape[0] < 4 * min_pts_per_wall:
        return False
    loc = _points_in_obb_local(rim_pts[:, :2], cached_bin.center_xy, cached_bin.yaw_rad)
    hx = 0.5 * cached_bin.length_m
    hy = 0.5 * cached_bin.width_m
    w_pos_x = np.sum(
        (np.abs(loc[:, 0] - hx) <= wall_band_m) & (np.abs(loc[:, 1]) <= hy + wall_band_m)
    )
    w_neg_x = np.sum(
        (np.abs(loc[:, 0] + hx) <= wall_band_m) & (np.abs(loc[:, 1]) <= hy + wall_band_m)
    )
    w_pos_y = np.sum(
        (np.abs(loc[:, 1] - hy) <= wall_band_m) & (np.abs(loc[:, 0]) <= hx + wall_band_m)
    )
    w_neg_y = np.sum(
        (np.abs(loc[:, 1] + hy) <= wall_band_m) & (np.abs(loc[:, 0]) <= hx + wall_band_m)
    )
    return all(cnt >= min_pts_per_wall for cnt in (w_pos_x, w_neg_x, w_pos_y, w_neg_y))


def _cluster_xy_grid(
    pts_xy: np.ndarray,
    *,
    cell_m: float = 0.006,
    close_iters: int = 1,
    min_points: int = 20,
) -> list[np.ndarray]:
    """Grid-based connected component clustering returning index arrays per cluster."""
    if pts_xy.shape[0] < min_points:
        return []
    lo = pts_xy.min(axis=0) - cell_m
    ij = np.floor((pts_xy - lo) / cell_m).astype(np.int32)
    nx = int(ij[:, 0].max()) + 3
    ny = int(ij[:, 1].max()) + 3
    if nx * ny > 2_000_000:
        return []
    occ = np.zeros((nx, ny), dtype=bool)
    occ[ij[:, 0], ij[:, 1]] = True
    if close_iters > 0:
        occ = ndimage.binary_closing(occ, iterations=close_iters)
    labels, n_cc = ndimage.label(occ, structure=np.ones((3, 3), dtype=int))
    pt_lbl = labels[ij[:, 0], ij[:, 1]]
    clusters: list[np.ndarray] = []
    for cid in range(1, n_cc + 1):
        idx = np.nonzero(pt_lbl == cid)[0]
        if idx.size >= min_points:
            clusters.append(idx)
    return clusters


def detect_hollow_container(
    pts_world: np.ndarray,
    plane: TablePlane,
    *,
    nominal_length_m: float,
    nominal_width_m: float,
    nominal_height_m: float,
    cached_bin: ContainerDetection | None = None,
) -> ContainerDetection | None:
    """Detect hollow rectangular container with 4-wall solidity lock and rim-band fallback."""
    if cached_bin is not None and bin_rim_present_at_pose(pts_world, plane, cached_bin):
        return cached_bin

    h = plane.height_above(pts_world)
    rim_lo = max(0.030, nominal_height_m - 0.038)
    rim_hi = nominal_height_m + 0.035
    rim_mask = (h >= rim_lo) & (h <= rim_hi)
    rim_pts = pts_world[rim_mask]
    if rim_pts.shape[0] < 40:
        return None

    best_score = float("inf")
    best_det: ContainerDetection | None = None
    # Try tight clustering first (avoids merging tall neighboring items with the bin rim),
    # then fall back to wider morphological closing for containers with wide handle cutouts.
    for close_iters in (1, 2):
        for idx in _cluster_xy_grid(
            rim_pts[:, :2], cell_m=0.006, close_iters=close_iters, min_points=40
        ):
            sub = rim_pts[idx]
            ctr, long_m, short_m, yaw = fit_obb_2d(sub[:, :2])
            if abs(long_m - nominal_length_m) > 0.055 or abs(short_m - nominal_width_m) > 0.055:
                continue
            loc = _points_in_obb_local(sub[:, :2], ctr, yaw)
            core = (np.abs(loc[:, 0]) < 0.28 * long_m) & (np.abs(loc[:, 1]) < 0.28 * short_m)
            core_frac = float(np.mean(core))
            if core_frac > 0.25:
                continue
            score = (
                abs(long_m - nominal_length_m) + abs(short_m - nominal_width_m) + 0.2 * core_frac
            )
            if score < best_score:
                best_score = score
                rim_z = float(np.percentile(plane.height_above(sub), 90))
                best_det = ContainerDetection(
                    center_xy=ctr,
                    length_m=long_m,
                    width_m=short_m,
                    rim_z_m=rim_z,
                    yaw_rad=yaw,
                    n_points=int(sub.shape[0]),
                )
        if best_det is not None:
            break
    return best_det


def detect_tabletop_items(
    pts_world: np.ndarray,
    lab_colors: np.ndarray,
    plane: TablePlane,
    container: ContainerDetection | None,
    *,
    top_slice_min_height_m: float = 0.026,
    container_margin_m: float = 0.018,
    min_cluster_pts: int = 22,
) -> list[ItemDetection]:
    """Dual-channel zero-privilege item segmentation:
    1. Primary depth channel with >26 mm D435 stereo-bleed top-slicing.
    2. Secondary RGB CIELAB + Depth flat/glossy channel rejecting bare-table stereo ripple.
    3. Strict container/rim exclusion preventing empty-table bin grasps.
    """
    if pts_world.shape[0] == 0:
        return []

    h = plane.height_above(pts_world)
    outside = np.ones(pts_world.shape[0], dtype=bool)
    if container is not None:
        loc = _points_in_obb_local(pts_world[:, :2], container.center_xy, container.yaw_rad)
        hx = 0.5 * container.length_m + container_margin_m
        hy = 0.5 * container.width_m + container_margin_m
        in_bin = (np.abs(loc[:, 0]) <= hx) & (np.abs(loc[:, 1]) <= hy)
        outside = ~in_bin

    # Estimate bare tabletop Lab median for flat/glossy RGB channel
    table_mask = outside & (np.abs(h) < 0.008)
    t_lab = (
        np.median(lab_colors[table_mask], axis=0)
        if np.sum(table_mask) >= 30
        else np.array([60.0, 0.0, 0.0])
    )
    d_lum = lab_colors[:, 0] - t_lab[0]
    da = lab_colors[:, 1] - t_lab[1]
    db = lab_colors[:, 2] - t_lab[2]
    d_chroma = np.hypot(da, db)
    d_lab = np.sqrt(0.45 * d_lum * d_lum + da * da + db * db)
    rgb_contrast = (d_chroma > 15.0) | (d_lab > 30.0)

    items: list[ItemDetection] = []

    # Channel 1: Primary depth items (height >= 24 mm)
    pri_mask = outside & (h > 0.015) & (h < 0.280)
    pri_pts = pts_world[pri_mask]
    pri_h = h[pri_mask]
    pri_rgb = rgb_contrast[pri_mask]
    for idx in _cluster_xy_grid(
        pri_pts[:, :2], cell_m=0.006, close_iters=1, min_points=min_cluster_pts
    ):
        sub = pri_pts[idx]
        sh = pri_h[idx]
        height_m = float(np.percentile(sh, 96))
        if height_m < 0.024:
            continue
        # Critical D435 stereo-bleed fix: top-slice all items taller than 26 mm!
        if height_m > top_slice_min_height_m:
            band = min(0.014, max(0.008, 0.32 * height_m))
            top_sel = sh >= (height_m - band)
            fit_xy = sub[top_sel, :2] if np.sum(top_sel) >= 12 else sub[:, :2]
        else:
            fit_xy = sub[:, :2]
        ctr, long_m, short_m, yaw = fit_obb_2d(fit_xy)
        if short_m < 0.014 or long_m > 0.240:
            continue
        # Reject leftover bin-wall / flying-pixel fragments
        if container is not None:
            loc_c = _points_in_obb_local(ctr.reshape(1, 2), container.center_xy, container.yaw_rad)[
                0
            ]
            dx_wall = max(0.0, abs(loc_c[0]) - 0.5 * container.length_m)
            dy_wall = max(0.0, abs(loc_c[1]) - 0.5 * container.width_m)
            d_bin = math.hypot(dx_wall, dy_wall)
            if d_bin < 0.024 and short_m < 0.024 and height_m < 0.115:
                continue
        items.append(
            ItemDetection(
                center_xy=ctr,
                long_m=long_m,
                short_m=short_m,
                height_m=height_m,
                top_z_m=plane.z_at(float(ctr[0]), float(ctr[1])) + height_m,
                yaw_long_rad=yaw,
                channel="depth",
                n_points=int(sub.shape[0]),
                rgb_contrast_frac=float(np.mean(pri_rgb[idx])),
            )
        )

    # Channel 2: Secondary RGB CIELAB + Depth flat/glossy items (10..45 mm)
    flat_mask = outside & (((h > 0.010) & (h < 0.045)) | ((h > 0.005) & (h < 0.045) & rgb_contrast))
    flat_pts = pts_world[flat_mask]
    flat_h = h[flat_mask]
    flat_rgb = rgb_contrast[flat_mask]
    for idx in _cluster_xy_grid(flat_pts[:, :2], cell_m=0.005, close_iters=2, min_points=18):
        rgb_frac = float(np.mean(flat_rgb[idx]))
        if rgb_frac < 0.25:
            continue
        sub = flat_pts[idx]
        sh = flat_h[idx]
        height_m = float(np.percentile(sh, 95))
        if height_m < 0.009 or height_m > 0.048:
            continue
        ctr, long_m, short_m, yaw = fit_obb_2d(sub[:, :2])
        if short_m < 0.012 or long_m > 0.220:
            continue
        if any(float(np.linalg.norm(ctr - it.center_xy)) < 0.045 for it in items):
            continue
        items.append(
            ItemDetection(
                center_xy=ctr,
                long_m=long_m,
                short_m=short_m,
                height_m=height_m,
                top_z_m=plane.z_at(float(ctr[0]), float(ctr[1])) + height_m,
                yaw_long_rad=yaw,
                channel="flat_rgbd",
                n_points=int(sub.shape[0]),
                rgb_contrast_frac=rgb_frac,
            )
        )

    return items
