"""Live 2D crowded-container interior occupancy & height-aware slot placement."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from r2s2r.policies.code_policy.classical.perception import (
    ContainerDetection,
    TablePlane,
    _points_in_obb_local,
)


@dataclass
class SlotPlan:
    world_xy: np.ndarray
    local_xy: np.ndarray
    transit_z_m: float
    release_z_m: float
    min_obstacle_dist_m: float
    score: float


def find_emptiest_bin_slot_xy(
    pts_world: np.ndarray,
    plane: TablePlane,
    container: ContainerDetection,
    *,
    item_long_m: float,
    item_short_m: float,
    item_height_m: float,
    arm_side_sign: float = 1.0,
    remaining_items: int = 1,
    placed_world_xys: list[np.ndarray] | None = None,
    grid_nx: int = 9,
    grid_ny: int = 5,
    floor_thickness_m: float = 0.004,
) -> SlotPlan:
    """Scan live 3D interior depth across a 2D grid to avoid stacking, rim-straddling, and tall obstacles."""
    inner_hx = max(0.025, 0.5 * container.length_m - 0.012)
    inner_hy = max(0.020, 0.5 * container.width_m - 0.012)

    is_tall = item_height_m >= 0.165
    is_long_flat = (item_long_m >= 0.115) and (item_height_m <= 0.055)
    r_eff = min(0.046, 0.5 * max(item_short_m, min(item_long_m, 0.090)))

    if is_tall:
        max_lx = max(0.0, min(0.054, inner_hx - r_eff - 0.024))
        max_ly = max(0.0, min(0.018, inner_hy - r_eff - 0.024))
    elif is_long_flat:
        max_lx = max(0.0, min(0.024, inner_hx - 0.5 * item_long_m - 0.008))
        max_ly = max(0.0, min(0.038, inner_hy - 0.5 * item_short_m - 0.012))
    else:
        max_lx = max(0.0, min(0.064, inner_hx - r_eff - 0.018))
        max_ly = max(0.0, min(0.026, inner_hy - r_eff - 0.018))

    # Extract interior points above bin floor
    h = plane.height_above(pts_world) if pts_world.shape[0] else np.zeros(0)
    loc = (
        _points_in_obb_local(pts_world[:, :2], container.center_xy, container.yaw_rad)
        if pts_world.shape[0]
        else np.zeros((0, 2))
    )
    in_mask = (
        (np.abs(loc[:, 0]) < inner_hx - 0.006)
        & (np.abs(loc[:, 1]) < inner_hy - 0.006)
        & (h > floor_thickness_m + 0.006)
        & (h < 0.300)
    )
    in_loc = loc[in_mask]
    in_h = h[in_mask]
    high_pts = in_loc[in_h > 0.022]
    max_interior_h = float(np.percentile(in_h, 98)) if in_h.size >= 10 else 0.0
    bin_is_empty = high_pts.shape[0] < 15

    # Convert recent drops into bin local coordinates
    placed_loc: list[np.ndarray] = []
    if placed_world_xys:
        arr = np.asarray(placed_world_xys, dtype=np.float64).reshape(-1, 2)
        placed_loc = list(_points_in_obb_local(arr, container.center_xy, container.yaw_rad))

    xs = np.linspace(-max_lx, max_lx, grid_nx) if max_lx > 1e-4 else np.array([0.0])
    ys = np.linspace(-max_ly, max_ly, grid_ny) if max_ly > 1e-4 else np.array([0.0])

    fp_r = r_eff + 0.014
    prefer_lx = (
        arm_side_sign * min(0.052, 0.85 * max_lx)
        if (bin_is_empty and remaining_items >= 2)
        else 0.0
    )

    best_cost = float("inf")
    best_local = np.zeros(2, dtype=np.float64)
    best_local_h = floor_thickness_m
    best_min_obs = 0.25

    for cx in xs:
        for cy in ys:
            cand = np.array([cx, cy], dtype=np.float64)
            # Local footprint occupancy
            if in_loc.shape[0] > 0:
                dists = np.linalg.norm(in_loc - cand, axis=1)
                fp_h = in_h[dists <= fp_r]
                occ_h = max(0.0, float(np.percentile(fp_h, 90)) - 0.014) if fp_h.size >= 5 else 0.0
                occ_frac = float(np.mean(fp_h > 0.016)) if fp_h.size >= 5 else 0.0
                local_support_h = (
                    float(np.percentile(fp_h, 85)) if fp_h.size >= 5 else floor_thickness_m
                )
            else:
                occ_h = 0.0
                occ_frac = 0.0
                local_support_h = floor_thickness_m

            # Standing-obstacle repulsion (>= 105 mm)
            if high_pts.shape[0] > 0:
                min_obs_d = float(np.min(np.linalg.norm(high_pts - cand, axis=1)))
            else:
                min_obs_d = 0.25
            prox_pen = 0.22 * max(0.0, 0.105 - min_obs_d)

            # Recent-drop soft repulsion (helps ultra-flat items)
            mem_pen = 0.0
            for pl in placed_loc:
                d_pl = float(np.linalg.norm(cand - pl))
                mem_pen += 0.045 * max(0.0, 0.095 - d_pl)
                min_obs_d = min(min_obs_d, d_pl)

            # Empty-bin multi-item half preference + gentle centering
            pref_pen = 0.015 * abs(cx - prefer_lx) + 0.008 * abs(cy)
            cost = 1.4 * occ_h + 0.12 * occ_frac + prox_pen + mem_pen + pref_pen

            if cost < best_cost:
                best_cost = cost
                best_local = cand
                best_local_h = max(floor_thickness_m, local_support_h)
                best_min_obs = min_obs_d

    c, s = math.cos(container.yaw_rad), math.sin(container.yaw_rad)
    world_xy = container.center_xy + np.array(
        [c * best_local[0] - s * best_local[1], s * best_local[0] + c * best_local[1]],
        dtype=np.float64,
    )
    table_z = plane.z_at(float(world_xy[0]), float(world_xy[1]))
    # Transit strictly above both container rim and tallest item inside container!
    transit_z = table_z + max(container.rim_z_m, max_interior_h) + item_height_m * 0.6 + 0.055
    release_z = table_z + max(best_local_h, floor_thickness_m) + 0.025

    return SlotPlan(
        world_xy=world_xy,
        local_xy=best_local,
        transit_z_m=transit_z,
        release_z_m=release_z,
        min_obstacle_dist_m=best_min_obs,
        score=best_cost,
    )


def sample_diverse_bin_slots(
    pts_world: np.ndarray,
    plane: TablePlane,
    container: ContainerDetection,
    *,
    item_long_m: float,
    item_short_m: float,
    item_height_m: float,
    arm_side_sign: float = 1.0,
    remaining_items: int = 1,
    placed_world_xys: list[np.ndarray] | None = None,
    grid_nx: int = 11,
    grid_ny: int = 5,
    floor_thickness_m: float = 0.004,
    wall_thickness_m: float = 0.004,
    oblique_bleed_trim_m: float = 0.022,
    min_slot_sep_m: float = 0.008,
    max_candidates: int = 16,
) -> list[SlotPlan]:
    """Return up to `max_candidates` spatially diverse interior slots resilient to oblique camera wall bleed.

    Two-pass interior filtering trims sparse front (`-Y`) AND back (`+Y`) inner-wall depth bleed strips
    when dense occupancy leaves zero clean slots, then greedily thins ranked candidates by `min_slot_sep_m`
    so candidates span left, center, and right of the container (preventing all candidates from clustering
    against one wall and falsely failing 3D clearance).
    """
    inner_hx = max(0.025, 0.5 * container.length_m - wall_thickness_m - 0.008)
    inner_hy = max(0.020, 0.5 * container.width_m - wall_thickness_m - 0.008)

    r_eff = min(0.046, 0.5 * max(item_short_m, min(item_long_m, 0.090)))
    is_tall = item_height_m >= 0.165
    is_long_flat = (item_long_m >= 0.115) and (item_height_m <= 0.055)
    if is_tall:
        max_lx = max(0.0, inner_hx - r_eff - 0.020)
        max_ly = max(0.0, inner_hy - r_eff - 0.018)
    elif is_long_flat:
        max_lx = max(0.0, inner_hx - 0.5 * item_long_m - 0.006)
        max_ly = max(0.0, inner_hy - 0.5 * item_short_m - 0.010)
    else:
        max_lx = max(0.0, inner_hx - r_eff - 0.014)
        max_ly = max(0.0, inner_hy - r_eff - 0.014)

    h = plane.height_above(pts_world) if pts_world.shape[0] else np.zeros(0)
    loc = (
        _points_in_obb_local(pts_world[:, :2], container.center_xy, container.yaw_rad)
        if pts_world.shape[0]
        else np.zeros((0, 2))
    )

    # Pass 1: standard interior cavity; Pass 2: trim BOTH front (-Y) and back (+Y) oblique wall bleed strips.
    def _extract_interior(trim_y: float) -> tuple[np.ndarray, np.ndarray]:
        lim_y = max(0.015, inner_hy - trim_y)
        mask = (
            (np.abs(loc[:, 0]) < inner_hx - 0.006)
            & (np.abs(loc[:, 1]) < lim_y)
            & (h > floor_thickness_m + 0.008)
            & (h < 0.300)
        )
        return loc[mask], h[mask]

    in_loc, in_h = _extract_interior(0.006)
    if in_loc.shape[0] < 18:
        in_loc = np.zeros((0, 2), dtype=np.float64)
        in_h = np.zeros(0, dtype=np.float64)
    else:
        # Check if points are mostly sparse front/back wall bleed; trim both strips if trimmed count drops sharply.
        trim_loc, trim_h = _extract_interior(min(oblique_bleed_trim_m, 0.35 * inner_hy))
        if trim_loc.shape[0] < 18:
            in_loc = np.zeros((0, 2), dtype=np.float64)
            in_h = np.zeros(0, dtype=np.float64)
        else:
            in_loc, in_h = trim_loc, trim_h

    high_pts = in_loc[in_h > 0.022]
    max_interior_h = float(np.percentile(in_h, 98)) if in_h.size >= 10 else 0.0
    bin_is_empty = high_pts.shape[0] < 18

    placed_loc: list[np.ndarray] = []
    if placed_world_xys:
        arr = np.asarray(placed_world_xys, dtype=np.float64).reshape(-1, 2)
        placed_loc = list(_points_in_obb_local(arr, container.center_xy, container.yaw_rad))

    xs = np.linspace(-max_lx, max_lx, grid_nx) if max_lx > 1e-4 else np.array([0.0])
    ys = np.linspace(-max_ly, max_ly, grid_ny) if max_ly > 1e-4 else np.array([0.0])
    fp_r = r_eff + 0.014
    prefer_lx = (
        arm_side_sign * min(0.052, 0.85 * max_lx)
        if (bin_is_empty and remaining_items >= 2)
        else 0.0
    )

    c, s = math.cos(container.yaw_rad), math.sin(container.yaw_rad)
    scored: list[SlotPlan] = []
    for cx in xs:
        for cy in ys:
            cand = np.array([cx, cy], dtype=np.float64)
            if in_loc.shape[0] > 0:
                dists = np.linalg.norm(in_loc - cand, axis=1)
                fp_h = in_h[dists <= fp_r]
                occ_h = max(0.0, float(np.percentile(fp_h, 90)) - 0.014) if fp_h.size >= 5 else 0.0
                occ_frac = float(np.mean(fp_h > 0.016)) if fp_h.size >= 5 else 0.0
                local_support_h = (
                    float(np.percentile(fp_h, 85)) if fp_h.size >= 5 else floor_thickness_m
                )
            else:
                occ_h = 0.0
                occ_frac = 0.0
                local_support_h = floor_thickness_m
            min_obs_d = (
                float(np.min(np.linalg.norm(high_pts - cand, axis=1)))
                if high_pts.shape[0] > 0
                else 0.25
            )
            prox_pen = 0.22 * max(0.0, 0.105 - min_obs_d)
            mem_pen = 0.0
            for pl in placed_loc:
                d_pl = float(np.linalg.norm(cand - pl))
                mem_pen += 0.045 * max(0.0, 0.095 - d_pl)
                min_obs_d = min(min_obs_d, d_pl)
            pref_pen = 0.015 * abs(cx - prefer_lx) + 0.008 * abs(cy)
            cost = 1.4 * occ_h + 0.12 * occ_frac + prox_pen + mem_pen + pref_pen

            world_xy = container.center_xy + np.array(
                [c * cx - s * cy, s * cx + c * cy], dtype=np.float64
            )
            table_z = plane.z_at(float(world_xy[0]), float(world_xy[1]))
            transit_z = (
                table_z + max(container.rim_z_m, max_interior_h) + item_height_m * 0.6 + 0.055
            )
            release_z = table_z + max(local_support_h, floor_thickness_m) + 0.025
            scored.append(
                SlotPlan(
                    world_xy=world_xy,
                    local_xy=cand,
                    transit_z_m=transit_z,
                    release_z_m=release_z,
                    min_obstacle_dist_m=min_obs_d,
                    score=cost,
                )
            )

    scored.sort(key=lambda sp: sp.score)
    diverse: list[SlotPlan] = []
    for sp in scored:
        if all(
            float(np.linalg.norm(sp.local_xy - prev.local_xy)) >= min_slot_sep_m for prev in diverse
        ):
            diverse.append(sp)
            if len(diverse) >= max_candidates:
                break
    return diverse or scored[:1]


def verify_release_clears_container(
    container: ContainerDetection,
    *,
    release_world_xyz: np.ndarray,
    grasp_yaw_rad: float,
    open_gap_m: float,
    item_long_m: float,
    item_short_m: float,
    palm_z_above_pinch_m: float = 0.065,
    palm_half_width_m: float = 0.036,
    finger_half_thickness_m: float = 0.011,
    wall_thickness_m: float = 0.004,
    safety_margin_m: float = 0.004,
) -> tuple[bool, str]:
    """3D geometric clearance check ensuring palm shell, opened jaws, and parcel corners clear container walls."""
    inner_hx = max(0.015, 0.5 * container.length_m - wall_thickness_m - safety_margin_m)
    inner_hy = max(0.015, 0.5 * container.width_m - wall_thickness_m - safety_margin_m)
    rim_z = container.rim_z_m

    c_b, s_b = math.cos(-container.yaw_rad), math.sin(-container.yaw_rad)

    def _to_bin_local(xy: np.ndarray) -> np.ndarray:
        d = xy - container.center_xy
        return np.array([c_b * d[0] - s_b * d[1], s_b * d[0] + c_b * d[1]], dtype=np.float64)

    rel_xyz = np.asarray(release_world_xyz, dtype=np.float64).reshape(3)
    rel_loc = _to_bin_local(rel_xyz[:2])

    # 1. Check all 4 parcel bottom corners stay strictly inside inner cavity.
    c_i, s_i = math.cos(grasp_yaw_rad), math.sin(grasp_yaw_rad)
    hl, hs = 0.5 * item_long_m, 0.5 * item_short_m
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            corner_w = rel_xyz[:2] + np.array(
                [c_i * sx * hl - s_i * sy * hs, s_i * sx * hl + c_i * sy * hs]
            )
            cl = _to_bin_local(corner_w)
            if abs(cl[0]) > inner_hx or abs(cl[1]) > inner_hy:
                return False, f"parcel_corner_hits_wall(local={np.round(cl * 1000, 1).tolist()}mm)"

    # 2. Check opened finger pads if pinch sits below rim_z + 4 mm.
    if rel_xyz[2] < rim_z + 0.004:
        jaw_half = 0.5 * open_gap_m + finger_half_thickness_m
        # Jaw closing axis is perpendicular to item long axis (normal = [-sin(yaw), cos(yaw)]).
        jaw_dir = np.array([-s_i, c_i], dtype=np.float64)
        for sign in (-1.0, 1.0):
            pad_w = rel_xyz[:2] + sign * jaw_half * jaw_dir
            pl = _to_bin_local(pad_w)
            if abs(pl[0]) > inner_hx or abs(pl[1]) > inner_hy:
                return False, f"opened_jaw_hits_wall(local={np.round(pl * 1000, 1).tolist()}mm)"

    # 3. Check palm/gripper housing if palm drops below rim_z - 2 mm.
    palm_z = rel_xyz[2] + palm_z_above_pinch_m
    if palm_z < rim_z - 0.002 and (
        abs(rel_loc[0]) + palm_half_width_m > inner_hx
        or abs(rel_loc[1]) + palm_half_width_m > inner_hy
    ):
        return (
            False,
            f"palm_housing_hits_wall(palm_z={palm_z * 1000:.1f}mm,rim={rim_z * 1000:.1f}mm)",
        )

    return True, "clear"
