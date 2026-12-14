"""High-performance dual-/single-arm basket expert for the three single-object basket tasks
(including tall round bottles/cans and boxes in multiple rest poses).

Core capabilities (no simulator dependency; pure Pinocchio kinematics + explicit 3D geometric
collision checks + PCHIP/S-curve smooth trajectories):
- explicit arm selection (left/right) or on-demand automatic selection (arm == "auto");
- any stable 3D rest pose and full ±180° yaw; automatically extracts horizontal graspable axes
  and safe grasp-point offsets along the long axis;
- joint search over several tilt families (bidirectional horizontal gripper, 45° horizontal-radial
  blend, Piper radial, obstacle-avoiding outward tilt); of the two 180° wrist flips only the
  one with the wrist camera above the gripper is used;
- per-grasp adaptive tcp_z: keeps fingertip clearance above the table while the palm/wrist camera
  clears the object top (prevents pushing the object away at large tilts);
- two-stage lift (vertical lift-off first, then an optional slight pull-back or natural relaxation
  of the wrist tilt), eliminating the high-pose J5 limit at small tilts and over-reach for
  back-row objects;
- explicit checks against the table, left baffle, rear black curtain, idle arm and the hollow
  5-face movable basket (including Piper's 164 mm wide palm and the upper-finger bracket at
  z=-56 mm);
- multi-slot + multi-yaw collision-free placement planning inside the basket, re-planned after
  lift from the measured in-hand pose and the latest basket pose;
- smooth PCHIP + C2 S-curve trajectories (no redundant hold pauses; gripper adjusted during free
  motion), with real-time early exit on slip / basket push throughout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from r2s2r.collect.experts.context import (
    ARMS,
    ContainerState,
    ExpertContext,
    ExpertFailure,
    LayoutInfeasible,
    ObjectState,
)
from r2s2r.collect.experts.planning.collision import (
    LEFT_WALL_X_M,
    WorkcellCollisionChecker,
    ee_clears_item,
    finger_tcp_points,
    palm_clears_item,
)
from r2s2r.collect.experts.planning.gripper_geometry import RadialProfile, build_radial_profile
from r2s2r.collect.experts.planning.kinematics import ArmKinematics, IKError, grasp_frame, make_pose
from r2s2r.collect.experts.planning.trajectory import (
    PathSegment,
    blend_two_segments,
    sample_cartesian_segment,
    sample_joint_segment,
    smooth_joint_trajectory,
    time_parameterize_polyline,
)
from r2s2r.collect.experts.skills import Skills
from r2s2r.tasks.pick_place_basket.tall_round import (
    BODY_INSERT_DEPTHS_M,
    BODY_INSERT_FALLBACK_DEPTHS_M,
    BODY_INSERT_PREFERRED_M,
    STEEP_FALLBACK_TILTS_DEG,
    STEEP_IDEAL_TILT_DEG,
    STEEP_TILTS_DEG,
    body_grasp_band,
    is_round_upright,
    is_tall_round,
)

# Typical arm configuration seeds and geometric constants
READY_SEED = np.array([0.0, 1.35, -1.10, 0.0, 0.85, 0.0], dtype=np.float64)
MAX_GRASP_WIDTH_M = 0.088  # max gripper opening 0.100 m; keep ≥12 mm total margin
STRICT_PRE_OPEN_M = 0.100  # stay strictly full-open (100 mm) throughout pregrasp and approach
PRE_GRASP_BACKOFF_M = 0.068
PRE_GRASP_MIN_BACKOFF_M = 0.045
CARRY_CLEARANCE_M = 0.075  # preferred object-bottom height above basket rim while carrying
CARRY_CLEARANCE_FALLBACK_M = 0.055  # fallback carry clearance for extreme reach layouts
LIFT_CLEAR_DZ_M = 0.050  # preferred initial vertical lift-off height for two-stage lifts
TRANSFER_RIM_MARGIN_M = 0.015  # rim margin kept during transfer and transfer->lower corner blend
FIT_MARGIN_M = 0.005  # object outline at least 5 mm from the basket inner walls
RELEASE_EXTRA_OPENING_M = 0.028  # release opening: object width + 28 mm (fingers clear walls)
APPROACH_SETTLE_TOL_RAD = 0.015  # wait for measured arm joints to catch up before closing
APPROACH_SETTLE_TIMEOUT_S = 0.30
HEAVY_MASS_KG = 0.14  # matches weighed half-full bottles in photo-agent-27-v4

# Fine tilt grid (incl. 0°/6° near-vertical to decouple from basket yaw, the optimal mid-tilt range
# and 58° for extreme back-row placements)
TILTS_DEG = (0.0, 6.0, 12.0, 20.0, 28.0, 36.0, 44.0, 52.0, 58.0)
# Max grasp directions tried per search round (one direction = one offset x one tilt x one
# approach direction). Bounded by count rather than time so the same layout yields the same plan on
# any machine under any load. 2026-12-05: an unbounded search over 208 layouts found every plan
# within at most 97 directions, so 120 loses no plans; a cap of 60 loses ~5% of plans and cuts
# total planning time by 17%.
MAX_DIRECTIONS_PER_PASS = 120
# The wrist camera sits on the -x side of the TCP. A grasp whose TCP x axis points up has the camera
# under the gripper and the wrist image upside down; such grasps are never planned. This is the
# largest allowed z component of the TCP x axis (0 for a vertical grasp, where both flips are level).
MAX_TCP_X_UP = 1e-6

# Runtime safety early-exit thresholds
MAX_LIVE_BASKET_SHIFT_M = 0.023  # exit at once if basket moves > 23 mm (25 mm gate)
MAX_LIVE_BASKET_TILT_DEG = 8.0
MAX_IN_HAND_DRIFT_M = 0.048  # drift > 48 mm from expected pose while carrying = slip, exit

# Smooth-speed parameters (matched to the measured Piper 100 Hz response; per-step change
# < 0.09 rad, below the 0.12 offline unit-test limit)
FAST_JOINT_VEL = 1.65
FAST_JOINT_ACC = 4.6
CARRY_JOINT_VEL = 1.35
CARRY_JOINT_ACC = 3.6
APPROACH_SPEED_M_S = 0.11
LIFT_SPEED_M_S = 0.18
TRANSFER_SPEED_M_S = 0.24
LOWER_SPEED_M_S = 0.11
RETREAT_SPEED_M_S = 0.22
RELEASE_GRIPPER_SPEED_M_S = 0.16


@dataclass
class Plan:
    side: str
    tilt_deg: float
    closing_width_m: float
    pre_open_m: float
    item_height_m: float
    q_pre: np.ndarray
    q_grasp: np.ndarray
    q_lift_clear: np.ndarray | None
    q_lift: np.ndarray
    q_above: np.ndarray
    q_release: np.ndarray
    grasp: np.ndarray
    pre: np.ndarray
    lift_clear: np.ndarray | None
    lift: np.ndarray
    above: np.ndarray
    release: np.ndarray
    place_yaw_deg: float
    place_slot_local_xy: np.ndarray
    score: float
    pick_margin: float = 0.0
    reach_dist_m: float = 0.0
    insert_m: float = 0.0
    cross_bin: bool = False
    carry_clearance_m: float = CARRY_CLEARANCE_M


def rotation_z(degrees: float) -> np.ndarray:
    return Rotation.from_euler("z", degrees, degrees=True).as_matrix()


def _uprighted(pose: np.ndarray) -> np.ndarray:
    """Minimal rotation about a horizontal axis that makes the object z axis vertical; position
    unchanged. Used as the orientation reference before placing tall round objects."""
    z_axis = pose[:3, 2]
    axis = np.cross(z_axis, np.array([0.0, 0.0, 1.0]))
    s = float(np.linalg.norm(axis))
    if s < 1e-9:
        return pose.copy()
    angle = math.atan2(s, float(z_axis[2]))
    out = pose.copy()
    out[:3, :3] = Rotation.from_rotvec(axis / s * angle).as_matrix() @ pose[:3, :3]
    return out


def placed_item_pose(
    item_pose: np.ndarray,
    hull: np.ndarray,
    basket: ContainerState,
    yaw_deg: float,
    bottom_z: float,
    slot_local_xy: tuple[float, float] = (0.0, 0.0),
    tilt_rot: np.ndarray | None = None,
) -> np.ndarray:
    """Object pose after yawing by yaw_deg about vertical (plus optional slight tilt tilt_rot),
    centred on basket slot slot_local_xy with its lowest point at bottom_z."""
    rotation = rotation_z(yaw_deg) @ item_pose[:3, :3]
    if tilt_rot is not None:
        rotation = tilt_rot @ rotation
    points = hull @ rotation.T
    low, high = points.min(0), points.max(0)
    slot_world = basket.pose[:3, 3] + basket.pose[:3, :3] @ np.array(
        [slot_local_xy[0], slot_local_xy[1], 0.0]
    )
    position = np.r_[slot_world[:2] - (low[:2] + high[:2]) / 2.0, bottom_z - low[2]]
    return make_pose(position, rotation)


def fits_in_basket(
    item_pose: np.ndarray, hull: np.ndarray, basket: ContainerState, margin_m: float = FIT_MARGIN_M
) -> bool:
    local = (hull @ item_pose[:3, :3].T + item_pose[:3, 3] - basket.pose[:3, 3]) @ basket.pose[
        :3, :3
    ]
    return bool(np.all(np.abs(local[:, :2]) <= basket.inner_half_extent_m - margin_m))


def _horizontal_grasp_axes(item: ObjectState) -> list[tuple[float, float, np.ndarray, np.ndarray]]:
    """Extract all graspable closing axes of the object in the world horizontal plane (upright, on
    its side, lying flat, or any 3D pose)."""
    hull_w = item.hull_world()
    hull_xy = hull_w[:, :2]
    r_mat = item.pose[:3, :3]
    candidates: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    seen_dirs: list[np.ndarray] = []

    for axis in (0, 1, 2):
        v = r_mat[:, axis]
        if abs(float(v[2])) > 0.45:
            continue
        xy = v[:2].astype(np.float64)
        n = float(np.linalg.norm(xy))
        if n < 1e-4:
            continue
        u = xy / n
        if any(abs(float(np.dot(u, prev))) > 0.96 for prev in seen_dirs):
            continue
        seen_dirs.append(u)
        u_perp = np.array([-u[1], u[0]], dtype=np.float64)
        width = float(np.ptp(hull_xy @ u))
        length = float(np.ptp(hull_xy @ u_perp))
        if width <= MAX_GRASP_WIDTH_M:
            candidates.append(
                (width, length, np.array([u[0], u[1], 0.0]), np.array([u_perp[0], u_perp[1], 0.0]))
            )

    if not candidates:
        centered = hull_xy - hull_xy.mean(axis=0)
        _, eigvecs = np.linalg.eigh(centered.T @ centered)
        for idx in (0, 1):
            u = eigvecs[:, idx]
            u = u / max(float(np.linalg.norm(u)), 1e-9)
            u_perp = np.array([-u[1], u[0]], dtype=np.float64)
            width = float(np.ptp(hull_xy @ u))
            length = float(np.ptp(hull_xy @ u_perp))
            if width <= MAX_GRASP_WIDTH_M:
                candidates.append(
                    (
                        width,
                        length,
                        np.array([u[0], u[1], 0.0]),
                        np.array([u_perp[0], u_perp[1], 0.0]),
                    )
                )

    candidates.sort(key=lambda c: c[0])
    return candidates


def _candidate_place_yaws(
    item_pose: np.ndarray,
    hull: np.ndarray,
    basket: ContainerState,
    preferred_yaws: list[float] | None = None,
) -> list[float]:
    """Align the object's true longest horizontal axis with the basket long/short axis (including
    ±3° fine steps to fit the 215 mm Oreo box)."""
    if preferred_yaws is not None:
        return [float(y) for y in preferred_yaws]
    basket_yaw = math.degrees(math.atan2(float(basket.pose[1, 0]), float(basket.pose[0, 0])))
    hull_xy = (hull @ item_pose[:3, :3].T)[:, :2]
    centered = hull_xy - hull_xy.mean(axis=0)
    _, eigvecs = np.linalg.eigh(centered.T @ centered)
    long_dir = eigvecs[:, 1]
    item_yaw = math.degrees(math.atan2(float(long_dir[1]), float(long_dir[0])))

    aligned = []
    for target_deg in (0.0, 180.0, 90.0, -90.0):
        base = ((basket_yaw + target_deg - item_yaw + 180.0) % 360.0) - 180.0
        for d in (0.0, -3.0, 3.0):
            aligned.append(round(((base + d + 180.0) % 360.0) - 180.0, 1))
    grid = sorted(range(-180, 180, 10), key=abs)
    merged: list[float] = []
    for y in [*sorted(aligned, key=abs), *grid]:
        if all(abs(((y - ex + 180.0) % 360.0) - 180.0) > 2.2 for ex in merged):
            merged.append(float(y))
    return merged


def _candidate_slots(basket: ContainerState) -> list[tuple[float, float]]:
    hx, hy = float(basket.inner_half_extent_m[0]), float(basket.inner_half_extent_m[1])
    dx1 = min(0.035, 0.35 * hx)
    dx2 = min(0.060, 0.55 * hx)
    dy1 = min(0.022, 0.32 * hy)
    return [
        (0.0, 0.0),
        (dx1, 0.0),
        (-dx1, 0.0),
        (0.0, dy1),
        (0.0, -dy1),
        (dx2, 0.0),
        (-dx2, 0.0),
        (dx1, dy1),
        (-dx1, dy1),
        (dx1, -dy1),
        (-dx1, -dy1),
    ]


def place_poses(
    kinematics: ArmKinematics,
    collision: WorkcellCollisionChecker,
    side: str,
    tcp_in_item: np.ndarray,
    item_pose: np.ndarray,
    hull: np.ndarray,
    basket: ContainerState,
    closing_width: float,
    item_height: float,
    seed: np.ndarray,
    *,
    yaw_candidates: list[float] | None = None,
    slot_candidates: list[tuple[float, float]] | None = None,
    strict_wall_margin_m: float = 0.005,
    fit_margin_m: float = FIT_MARGIN_M,
    allow_mild_tilt: bool = False,
    carry_clearance_m: float = CARRY_CLEARANCE_M,
):
    """Find the collision-free (yaw, slot_xy, above, release, q_above, q_release, score) with the
    best joint margin."""
    rim_z = float(basket.pose[2, 3]) + basket.rim_height_m
    floor_z = float(basket.pose[2, 3]) + basket.floor_top_m
    yaws = _candidate_place_yaws(item_pose, hull, basket, yaw_candidates)
    slots = slot_candidates if slot_candidates is not None else _candidate_slots(basket)
    release_opening = min(0.10, closing_width + RELEASE_EXTRA_OPENING_M)

    # Tall upright objects are released low to avoid tipping; medium/short/flat objects may be
    # released 48-66 mm above the floor (still deep inside the 95 mm walls) so the 164 mm wide
    # palm clears the rim
    release_heights = (0.012, 0.02, 0.028) if item_height > 0.085 else (0.016, 0.032, 0.048, 0.064)

    # 1) Fast geometric + spherical-wrist reach prefilter + Piper radial-alignment scoring (keeps
    #    IK-solvable yaws at the front)
    item_long_span = float(np.ptp(hull, axis=0).max())
    base_xy = kinematics.base[:2, 3]
    b_rad = basket.pose[:2, 3] - base_xy
    bn_rad = float(np.linalg.norm(b_rad))
    u_bin = (b_rad / bn_rad) if bn_rad > 1e-5 else np.array([0.0, 1.0], dtype=np.float64)
    app_ideal = np.array(
        [
            math.sin(math.radians(24.0)) * u_bin[0],
            math.sin(math.radians(24.0)) * u_bin[1],
            -math.cos(math.radians(24.0)),
        ],
        dtype=np.float64,
    )

    def _radial_align(pose4: np.ndarray) -> float:
        app_xy = pose4[:2, 2]
        an = float(np.linalg.norm(app_xy))
        if an < 0.08:
            return 1.0  # near-vertical poses solve easily at any yaw
        u_pt = pose4[:2, 3] - base_xy
        un = float(np.linalg.norm(u_pt))
        u_pt = (u_pt / un) if un > 1e-5 else u_bin
        return float(np.dot(app_xy / an, u_pt))

    def _eval_place_cand(resting, t_pen, rel_h, slot, yaw, t_rot):
        eff_fit = (
            max(fit_margin_m, 0.007) if (t_pen > 0.0 and item_long_span >= 0.16) else fit_margin_m
        )
        if not fits_in_basket(resting, hull, basket, margin_m=eff_fit):
            return None
        if t_pen > 0.0 and item_long_span >= 0.16:
            rest_top_z = float((hull @ resting[:3, :3].T + resting[:3, 3])[:, 2].max())
            if rest_top_z > rim_z + 0.006:
                return None
        release = resting @ tcp_in_item
        if not kinematics.within_reach_sphere(release):
            return None
        c_rel_q = collision.check_tcp_quick(
            release,
            release_opening,
            basket_wall_margin_m=strict_wall_margin_m,
            basket_rim_margin_m=0.004,
            min_finger_table_m=0.002,
            min_palm_table_m=0.008,
        )
        if not c_rel_q.ok:
            return None
        above_item = placed_item_pose(
            item_pose,
            hull,
            basket,
            yaw,
            rim_z + carry_clearance_m,
            slot_local_xy=slot,
            tilt_rot=t_rot,
        )
        above = above_item @ tcp_in_item
        if not kinematics.within_reach_sphere(above):
            return None
        c_abv_q = collision.check_tcp_quick(
            above,
            release_opening,
            basket_wall_margin_m=0.004,
            basket_rim_margin_m=0.004,
            min_finger_table_m=0.005,
            min_palm_table_m=0.012,
        )
        if not c_abv_q.ok:
            return None
        align = _radial_align(release)
        slot_pen = float(math.hypot(slot[0], slot[1])) * 1.5
        h_pen = (rel_h - release_heights[0]) * 4.5
        prior = (
            1.8 * align
            + min(c_rel_q.clearance_m, c_abv_q.clearance_m, 0.04) * 16.0
            - slot_pen
            - h_pen
            - abs(yaw) * 0.0008
            - 0.05 * t_pen
        )
        return (prior, rel_h, slot, yaw, above, release)

    def _solve_diverse(cands_list: list):
        if not cands_list:
            return None
        cands_list.sort(key=lambda x: x[0], reverse=True)
        diverse = []
        for cand in cands_list:
            _, rh, sl, yw, _, _ = cand
            if all(
                abs(((yw - dyw + 180.0) % 360.0) - 180.0) >= 16.0
                or math.hypot(sl[0] - dsl[0], sl[1] - dsl[1]) >= 0.028
                or abs(rh - drh) >= 0.014
                for _, drh, dsl, dyw, _, _ in diverse
            ):
                diverse.append(cand)
                if len(diverse) >= 12:
                    break
        if not diverse:
            diverse = cands_list[:10]

        best = None
        best_score = -1e9
        ik_evals = 0
        ik_hits = 0
        warm_q = seed
        for _prior, rel_h, slot, yaw, above, release in diverse:
            ik_evals += 1
            try:
                q_above = kinematics.solve(above, warm_q, iterations=45, max_restarts=5)
                q_release = kinematics.solve(release, q_above, global_search=False, iterations=45)
            except IKError:
                if (ik_evals >= 6 and ik_hits == 0) or (ik_evals >= 7 and best is not None):
                    return best
                continue
            ik_hits += 1
            warm_q = q_above

            if float(np.abs(q_release - q_above).max()) > 0.95:
                continue

            c_abv = collision.check_pose(
                side,
                q_above,
                closing_width,
                held_hull_m=hull,
                tcp_in_item=tcp_in_item,
                basket_wall_margin_m=0.004,
                basket_rim_margin_m=0.004,
            )
            if not c_abv.ok:
                continue
            c_rel = collision.check_pose(
                side,
                q_release,
                release_opening,
                held_hull_m=hull,
                tcp_in_item=tcp_in_item,
                basket_wall_margin_m=strict_wall_margin_m,
                basket_rim_margin_m=0.004,
                ignore_basket_floor_for_item=True,
            )
            if not c_rel.ok:
                continue
            q_mid = 0.5 * (q_above + q_release)
            c_mid = collision.check_pose(
                side,
                q_mid,
                closing_width,
                held_hull_m=hull,
                tcp_in_item=tcp_in_item,
                basket_wall_margin_m=0.003,
                basket_rim_margin_m=0.003,
                ignore_basket_floor_for_item=True,
            )
            if not c_mid.ok:
                continue

            margin = min(kinematics.limit_margin(q_above), kinematics.limit_margin(q_release))
            clear = min(c_abv.clearance_m, c_rel.clearance_m, c_mid.clearance_m)
            slot_pen = float(math.hypot(slot[0], slot[1])) * 1.5
            yaw_pen = abs(yaw) * 0.0012
            h_pen = (rel_h - release_heights[0]) * 5.0
            score = min(clear, 0.04) * 18.0 + min(margin, 0.25) * 2.5 - slot_pen - yaw_pen - h_pen
            if score > best_score:
                best_score = score
                best = (
                    float(yaw),
                    np.array(slot, dtype=np.float64),
                    above,
                    release,
                    q_above,
                    q_release,
                    score,
                )
            if clear >= 0.010 and margin >= 0.06:
                return best
            if ik_evals >= 5 and best is not None:
                return best
        return best

    # 1a) First sweep and solve level placement (t_rot = None)
    flat_cands = []
    for rel_h in release_heights:
        for slot in slots:
            for yaw in yaws:
                resting = placed_item_pose(
                    item_pose, hull, basket, yaw, floor_z + rel_h, slot_local_xy=slot
                )
                item_cand = _eval_place_cand(resting, 0.0, rel_h, slot, yaw, None)
                if item_cand is not None:
                    flat_cands.append(item_cand)
    res_flat = _solve_diverse(flat_cands)
    if res_flat is not None or not allow_mild_tilt or item_height > 0.070:
        return res_flat

    # 1b) Only if level placement truly has no IK/collision-free solution and slight tilt is
    #     enabled: build the optimal slight-tilt rotation facing Piper's natural radial plane
    tilt_cands = []
    mild_heights = tuple(h for h in release_heights if (item_long_span < 0.16 or h <= 0.032))
    for rel_h in mild_heights:
        for slot in slots[:5]:
            for yaw in yaws[:14]:
                rest_flat = placed_item_pose(
                    item_pose, hull, basket, yaw, floor_z + rel_h, slot_local_xy=slot
                )
                if not fits_in_basket(rest_flat, hull, basket, margin_m=0.003):
                    continue
                app_cur = (rest_flat @ tcp_in_item)[:3, 2]
                axis = np.cross(app_cur, app_ideal)
                an = float(np.linalg.norm(axis))
                if an > 1e-4:
                    axis /= an
                    ang_full = math.degrees(
                        math.acos(float(np.clip(np.dot(app_cur, app_ideal), -1.0, 1.0)))
                    )
                    for deg in (min(14.0, ang_full), min(20.0, ang_full)):
                        if deg < 3.0:
                            continue
                        t_rot = Rotation.from_rotvec(math.radians(deg) * axis).as_matrix()
                        resting = placed_item_pose(
                            item_pose,
                            hull,
                            basket,
                            yaw,
                            floor_z + rel_h,
                            slot_local_xy=slot,
                            tilt_rot=t_rot,
                        )
                        item_cand = _eval_place_cand(resting, deg, rel_h, slot, yaw, t_rot)
                        if item_cand is not None:
                            tilt_cands.append(item_cand)
    return _solve_diverse(tilt_cands)


def _grasp_tilt_directions(
    grasp_xy: np.ndarray,
    base_xy: np.ndarray,
    closing_xy: np.ndarray,
    basket: ContainerState,
    long_span: float = 0.10,
) -> list[tuple[str, np.ndarray]]:
    """Build the full family of tilt directions: horizontal gripper, diagonal, radial, basket-yaw
    pre-alignment (decouples basket rotation) and obstacle-avoiding outward tilt."""
    rad = grasp_xy - base_xy
    rn = float(np.linalg.norm(rad))
    rad_u = (rad / rn) if rn > 1e-6 else np.array([0.0, 1.0], dtype=np.float64)

    along = np.array([-closing_xy[1], closing_xy[0]], dtype=np.float64)
    if float(np.dot(along, rad_u)) < 0.0:
        along = -along

    dirs: list[tuple[str, np.ndarray]] = []

    def _add(name: str, vec: np.ndarray) -> None:
        n = float(np.linalg.norm(vec))
        if n < 1e-5:
            return
        u = vec / n
        if all(float(np.dot(u, prev)) < 0.95 for _, prev in dirs):
            dirs.append((name, u))

    _add("level", along)
    _add("diag", 0.72 * along + 0.69 * rad_u)
    _add("radial", rad_u)

    # Basket-yaw pre-alignment: rotate the arm radial vector at the basket back into the grasp frame
    # so that after turning into a strongly yawed basket the gripper still faces Piper's natural
    # radial plane
    b_rad = basket.pose[:2, 3] - base_xy
    bn = float(np.linalg.norm(b_rad))
    if bn > 1e-5:
        u_bin = b_rad / bn
        item_ang = math.atan2(float(along[1]), float(along[0]))
        bin_ang = math.atan2(float(basket.pose[1, 0]), float(basket.pose[0, 0]))
        target_offsets = (
            (0.0, math.pi) if long_span > 0.145 else (0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi)
        )
        best_pa = None
        best_pa_dot = -2.0
        for off_ang in target_offsets:
            dpsi = (bin_ang + off_ang) - item_ang
            c, s = math.cos(-dpsi), math.sin(-dpsi)
            pa = np.array(
                [c * u_bin[0] - s * u_bin[1], s * u_bin[0] + c * u_bin[1]], dtype=np.float64
            )
            dot_r = float(np.dot(pa, rad_u))
            if dot_r > best_pa_dot:
                best_pa_dot = dot_r
                best_pa = pa
        if best_pa is not None:
            _add("place_blend", 0.55 * rad_u + 0.45 * best_pa)
            _add("place_align", best_pa)

    _add("level_rev", -along)
    _add("diag_rev", -0.72 * along + 0.69 * rad_u)

    away_vec = np.zeros(2, dtype=np.float64)
    b_delta = grasp_xy - basket.pose[:2, 3]
    bd = float(np.linalg.norm(b_delta))
    if 1e-4 < bd < 0.26:
        away_vec += -(b_delta / bd)
    if grasp_xy[0] < LEFT_WALL_X_M + 0.16:
        away_vec += np.array([-1.0, 0.0])
    if float(np.linalg.norm(away_vec)) > 1e-4:
        _add("avoid", 0.65 * (away_vec / np.linalg.norm(away_vec)) + 0.35 * rad_u)
    return dirs


def _round_approach_directions(
    grasp_xy: np.ndarray,
    base_xy: np.ndarray,
    basket: ContainerState,
    *,
    fan_mode: str = "narrow",
) -> list[tuple[str, np.ndarray]]:
    """Build frontal radial-centred approach directions for upright round objects (bottles, cans,
    gum jars). Dead-frontal along the arm radial vector is always tried first; the closing axis is
    coupled orthogonally to each candidate direction so the wrist never rolls sideways."""
    rad = grasp_xy - base_xy
    rn = float(np.linalg.norm(rad))
    rad_u = (rad / rn) if rn > 1e-6 else np.array([0.0, 1.0], dtype=np.float64)

    if fan_mode == "narrow":
        angles_deg: tuple[float, ...] = (0.0, 15.0, -15.0, 30.0, -30.0)
    elif fan_mode == "medium":
        angles_deg = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0)
    else:
        angles_deg = (0.0, 20.0, -20.0, 40.0, -40.0, 60.0, -60.0, 75.0, -75.0)

    dirs: list[tuple[str, np.ndarray]] = []
    for deg in angles_deg:
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        u = np.array([c * rad_u[0] - s * rad_u[1], s * rad_u[0] + c * rad_u[1]], dtype=np.float64)
        name = "radial" if abs(deg) < 1e-6 else f"radial_{deg:+.0f}"
        dirs.append((name, u))

    away_vec = np.zeros(2, dtype=np.float64)
    b_delta = grasp_xy - basket.pose[:2, 3]
    bd = float(np.linalg.norm(b_delta))
    if 1e-4 < bd < 0.24:
        away_vec += -(b_delta / bd)
    if grasp_xy[0] < LEFT_WALL_X_M + 0.16:
        away_vec += np.array([-1.0, 0.0])
    an = float(np.linalg.norm(away_vec))
    if an > 1e-4:
        u_avoid = 0.55 * (away_vec / an) + 0.45 * rad_u
        u_avoid /= max(float(np.linalg.norm(u_avoid)), 1e-9)
        if all(float(np.dot(u_avoid, prev)) < 0.96 for _, prev in dirs):
            dirs.append(("avoid", u_avoid))
    return dirs


def _solve_lift_stage(
    kinematics: ArmKinematics,
    collision: WorkcellCollisionChecker,
    side: str,
    grasp_point: np.ndarray,
    rot_grasp: np.ndarray,
    q_grasp: np.ndarray,
    closing3: np.ndarray,
    rad_u: np.ndarray,
    lift_dz: float,
    width: float,
    item: ObjectState,
    tcp_in_item: np.ndarray,
    keep_orientation: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray] | None:
    """Solve the lift stage: prefer a pure vertical lift; if the high pose hits the J5 or reach
    limit, use a two-stage lift (vertical lift-off + pull-back / wrist-tilt relaxation).

    keep_orientation (tall round objects): the second stage only pulls back without relaxing the
    wrist tilt, so the gripper orientation stays fixed and the bottle stays upright in hand.
    """
    # 1) Pure vertical single-stage lift
    lift_straight = make_pose(grasp_point + np.array([0.0, 0.0, lift_dz]), rot_grasp)
    if kinematics.within_reach_sphere(lift_straight):
        try:
            q_lift = kinematics.solve(lift_straight, q_grasp, global_search=False, iterations=65)
            if (
                float(np.abs(q_lift - q_grasp).max()) <= 1.2
                and collision.check_pose(
                    side, q_lift, width, held_hull_m=item.hull_m, tcp_in_item=tcp_in_item
                ).ok
            ):
                return None, None, lift_straight, q_lift
        except IKError:
            pass

    # 2) Two-stage lift: first rise vertically so the object fully clears the table
    lc_pose = None
    q_lc = None
    for clear_dz in (LIFT_CLEAR_DZ_M, 0.036):
        cand_lc = make_pose(grasp_point + np.array([0.0, 0.0, clear_dz]), rot_grasp)
        if not kinematics.within_reach_sphere(cand_lc):
            continue
        try:
            cand_q_lc = kinematics.solve(cand_lc, q_grasp, global_search=False, iterations=65)
        except IKError:
            continue
        if float(np.abs(cand_q_lc - q_grasp).max()) > 0.75:
            continue
        if collision.check_pose(side, cand_q_lc, width, basket_wall_margin_m=0.003).ok:
            lc_pose, q_lc = cand_lc, cand_q_lc
            break
    if lc_pose is None or q_lc is None:
        return None

    # Second-stage candidates: pull back in the original pose + relax the wrist tilt (avoids the
    # high-pose J5 limit at small tilts)
    rot_candidates = [rot_grasp]
    for relax_deg in () if keep_orientation else (30.0, 40.0):
        t_r = math.radians(relax_deg)
        app_r = np.array(
            [math.sin(t_r) * rad_u[0], math.sin(t_r) * rad_u[1], -math.cos(t_r)], dtype=np.float64
        )
        # pick the flip closer to rot_grasp for a smooth transition without wrist flipping
        best_rot_r = None
        best_dot = -2.0
        for fl in (1.0, -1.0):
            try:
                cand_r = grasp_frame(app_r, closing3 * fl)
            except ValueError:
                continue
            d = float(np.trace(rot_grasp.T @ cand_r))
            if d > best_dot:
                best_dot = d
                best_rot_r = cand_r
        if best_rot_r is not None:
            rot_candidates.append(best_rot_r)

    for cand_rot in rot_candidates:
        for pull_m in (0.0, 0.055, 0.090, 0.125):
            if cand_rot is rot_grasp and pull_m == 0.0:
                continue
            arc_pt = grasp_point + np.array([-pull_m * rad_u[0], -pull_m * rad_u[1], lift_dz])
            cand_lift = make_pose(arc_pt, cand_rot)
            if not kinematics.within_reach_sphere(cand_lift):
                continue
            try:
                q_cand = kinematics.solve(cand_lift, q_lc, global_search=False, iterations=65)
            except IKError:
                continue
            if float(np.abs(q_cand - q_lc).max()) > 1.2:
                continue
            if collision.check_pose(
                side, q_cand, width, held_hull_m=item.hull_m, tcp_in_item=tcp_in_item
            ).ok:
                return lc_pose, q_lc, cand_lift, q_cand
    return None


def plan_pick_place(
    kinematics: ArmKinematics,
    item: ObjectState,
    basket: ContainerState,
    *,
    collision: WorkcellCollisionChecker | None = None,
    side: str = "left",
    table_top_z_m: float = -0.00015,
    start_q: np.ndarray | None = None,
) -> Plan:
    """Jointly search a collision-free, high-margin full grasp-and-place plan; raises
    ExpertFailure if none exists."""
    if collision is None:
        collision = WorkcellCollisionChecker({side: kinematics}, table_top_z_m, basket, {})

    hull_w = item.hull_world()
    bottom_z = float(hull_w[:, 2].min())
    top_z = float(hull_w[:, 2].max())
    height = top_z - bottom_z
    centre_xy = 0.5 * (hull_w[:, :2].min(0) + hull_w[:, :2].max(0))
    rim_z = float(basket.pose[2, 3]) + basket.rim_height_m
    lift_dz_pref = max(0.065, rim_z + CARRY_CLEARANCE_M - bottom_z)
    lift_dz_fallback = max(0.055, rim_z + CARRY_CLEARANCE_FALLBACK_M - bottom_z)
    base_xy = kinematics.base[:2, 3]
    is_ultra_flat = height <= 0.032
    is_thin_cylinder = height <= 0.025

    if is_thin_cylinder:
        # Round ham sausage (h~18-22 mm): tilted lower fingertip edge clears the table while
        # the lower pad still wraps below the equator
        base_tcp_z = max(table_top_z_m + 0.0068, bottom_z + 0.34 * height)
        min_grip_depth = 0.0065
    elif is_ultra_flat:
        base_tcp_z = max(table_top_z_m + 0.0065, bottom_z + 0.34 * height)
        min_grip_depth = 0.0065
    elif height <= 0.075:
        base_tcp_z = bottom_z + max(0.42 * height, height - 0.044)
        min_grip_depth = 0.015
    else:
        # Taller boxes and short upright jars: grasp lower near the centre of mass
        base_tcp_z = bottom_z + max(0.42 * height, height - 0.058)
        min_grip_depth = 0.020

    # Upright round objects (all bottles, cans, gum jars): axisymmetric radial profile eliminates
    # square-AABB corner false collisions and enables dead-frontal radial approaches.
    round_upright = is_round_upright(item.bounds_m, item.pose)
    radial_profile: RadialProfile | None = (
        build_radial_profile(item.hull_m) if round_upright else None
    )

    # Tall round objects (upright drink bottles, cans; see tall_round.py): grasp the body lower
    # (0.42h, capped at 0.55h) with steep frontal side approach and deep insertion past centre.
    tall_round = is_tall_round(item.bounds_m, item.pose)
    body_tcp_max_z = None
    if tall_round:
        band = body_grasp_band(item.hull_m)
        if band is None:
            tall_round = False
        else:
            base_tcp_z = bottom_z + band[2]
            body_tcp_max_z = bottom_z + band[1]

    if round_upright and radial_profile is not None:
        diam = 2.0 * float(radial_profile.radii_m.max())
        if diam > MAX_GRASP_WIDTH_M:
            raise ExpertFailure(
                "All horizontal axis widths exceed the max effective gripper opening"
            )
        # Single axisymmetric entry; the actual closing axis is coupled orthogonally to each d_xy
        axes = [
            (
                diam,
                diam,
                np.array([1.0, 0.0, 0.0], dtype=np.float64),
                np.array([0.0, 1.0, 0.0], dtype=np.float64),
            )
        ]
    else:
        axes = _horizontal_grasp_axes(item)
        if not axes:
            raise ExpertFailure(
                "All horizontal axis widths exceed the max effective gripper opening"
            )

    best_plan: Plan | None = None
    best_insert_m: float = 0.0
    best_frontal_dot: float = -1.0
    reasons: list[str] = []
    seed0 = READY_SEED if start_q is None else np.asarray(start_q, dtype=np.float64)

    def _search_pass(
        *,
        yaw_tweaks_deg: tuple[float, ...],
        tilts_deg: tuple[float, ...],
        allow_mild_place_tilt: bool,
        allow_away_offset: bool = True,
        round_fan_mode: str = "narrow",
        insert_depths_m: tuple[float, ...] = BODY_INSERT_DEPTHS_M,
        max_directions: int = MAX_DIRECTIONS_PER_PASS,
        palm_margin_m: float = 0.004,
        depth_relax_m: float = 0.0,
        pass_penalty: float = 0.0,
        fast_accept: bool = False,
    ) -> Plan | None:
        nonlocal best_plan, best_insert_m, best_frontal_dot
        directions_tried = 0
        if tall_round:
            # Steep side approaches only (62-82° in Pass 1, 58-82° in Pass 2/3; never 44/52)
            tilts_deg = STEEP_FALLBACK_TILTS_DEG if allow_mild_place_tilt else STEEP_TILTS_DEG
        eff_yaw_tweaks = (0.0,) if round_upright else yaw_tweaks_deg
        eff_min_depth = (
            max(0.008, min_grip_depth - depth_relax_m) if not is_thin_cylinder else min_grip_depth
        )
        max_jaw_tilt = 0.15 if is_thin_cylinder else (0.28 if is_ultra_flat else 0.34)
        for axis_idx, (width, long_span, closing3_base, long3_base) in enumerate(axes):
            for yt_deg in eff_yaw_tweaks:
                if yt_deg != 0.0:
                    if width > 0.052 or (abs(yt_deg) > 18.0 and not is_thin_cylinder):
                        continue
                    rz = rotation_z(yt_deg)
                    closing3_axis = rz @ closing3_base
                    yt_rad = math.radians(abs(yt_deg))
                    # True oblique jaw width from the 26 mm local finger-pad width
                    # (not the full 145 mm object projection)
                    eff_width = width / max(math.cos(yt_rad), 0.5) + 0.016 * math.sin(yt_rad)
                    if eff_width > MAX_GRASP_WIDTH_M:
                        continue
                else:
                    closing3_axis, eff_width = closing3_base, width

                # Strict 100 mm full-open throughout pregrasp and approach (no premature closing)
                pre_open = STRICT_PRE_OPEN_M
                offsets = [0.0]
                if (not round_upright) and long_span >= 0.095:
                    rad_to_base = base_xy - centre_xy
                    sign_toward_base = (
                        1.0 if float(np.dot(long3_base[:2], rad_to_base)) >= 0.0 else -1.0
                    )
                    # Heavy items (>= 140 g): strictly limit off-centre grasps to avoid slipping on
                    # lift; light boxes (217 mm Oreo) may be off-centre by up to 68 mm
                    if item.mass_kg >= HEAVY_MASS_KG:
                        max_off = 0.016 if not allow_mild_place_tilt else 0.026
                    elif long_span >= 0.18:
                        max_off = min(0.068, 0.32 * long_span)
                    else:
                        max_off = min(0.045, 0.28 * long_span)
                    offsets.append(sign_toward_base * 0.55 * max_off)
                    offsets.append(sign_toward_base * max_off)
                    if allow_away_offset:
                        offsets.append(-sign_toward_base * 0.70 * max_off)

                for off in offsets:
                    if directions_tried >= max_directions:
                        return best_plan
                    g_xy = centre_xy + off * long3_base[:2]
                    rad_vec = g_xy - base_xy
                    rn = float(np.linalg.norm(rad_vec))
                    rad_u = (rad_vec / rn) if rn > 1e-6 else np.array([0.0, 1.0], dtype=np.float64)
                    if round_upright:
                        tilt_dirs = _round_approach_directions(
                            g_xy, base_xy, basket, fan_mode=round_fan_mode
                        )
                    else:
                        tilt_dirs = _grasp_tilt_directions(
                            g_xy, base_xy, closing3_axis[:2], basket, long_span=long_span
                        )

                    # Order tilts by distance rn to the base (tilts best suited to Piper's spherical
                    # wrist are tried first; close-in bottles prefer 62-68° so J5 stays well off
                    # its lower limit, whereas far bottles prefer 74-78°).
                    ideal_t = (
                        float(
                            np.clip(
                                64.0 + (rn - 0.35) * 65.0,
                                STEEP_TILTS_DEG[0],
                                STEEP_IDEAL_TILT_DEG + 2.0,
                            )
                        )
                        if tall_round
                        else float(np.clip((rn - 0.36) * 145.0, 12.0, 50.0))
                    )
                    base_tilts = (
                        tilts_deg
                        if off == 0.0
                        else tuple(t for i, t in enumerate(tilts_deg) if i % 2 == 0 or t >= 42.0)
                    )
                    off_tilts = tuple(sorted(base_tilts, key=lambda t: abs(t - ideal_t)))

                    # Penalise cross-basket grasps (basket circumradius 155 mm + arm radius 55 mm =
                    # 210 mm); prefer the arm that does not reach across the basket
                    seg_t = float(
                        np.clip(
                            np.dot(basket.pose[:2, 3] - base_xy, rad_u) / max(rn, 1e-5), 0.0, 1.0
                        )
                    )
                    seg_pt = base_xy + seg_t * rad_vec
                    cross_bin_dist = float(np.linalg.norm(basket.pose[:2, 3] - seg_pt))
                    cross_bin = bool(0.12 < seg_t < 0.94 and cross_bin_dist < 0.21)
                    cross_bin_pen = 1.10 if cross_bin else 0.0
                    bin_dist = float(np.linalg.norm(basket.pose[:2, 3] - base_xy))
                    reach_pen = max(0.0, rn - 0.48) * 6.0 + max(0.0, bin_dist - 0.54) * 4.0

                    for tilt in off_tilts:
                        t_rad = math.radians(tilt)
                        cur_dirs = tilt_dirs[:1] if tilt < 1e-3 else tilt_dirs
                        for dir_name, d_xy in cur_dirs:
                            if directions_tried >= max_directions:
                                return best_plan
                            directions_tried += 1
                            approach = np.array(
                                [
                                    math.sin(t_rad) * d_xy[0],
                                    math.sin(t_rad) * d_xy[1],
                                    -math.cos(t_rad),
                                ],
                                dtype=np.float64,
                            )
                            # For upright round objects, keep fingers strictly perpendicular to the
                            # approach direction (zero side-roll, dead-frontal closing)
                            closing3 = (
                                np.array([-d_xy[1], d_xy[0], 0.0], dtype=np.float64)
                                if round_upright
                                else closing3_axis
                            )
                            frontal_dot = float(np.dot(d_xy, rad_u))

                            flips = []
                            for flip in (1.0, -1.0):
                                try:
                                    rot_g = grasp_frame(approach, closing3 * flip)
                                except ValueError:
                                    continue
                                if float(rot_g[2, 0]) > MAX_TCP_X_UP:
                                    continue  # wrist camera under the gripper
                                flips.append((float(rot_g[2, 0]), flip, rot_g))
                            flips.sort(key=lambda x: x[0])

                            for _, flip, rot_grasp in flips:
                                # Thin cylinders: strictly level two-finger grasp (<= 8.6 deg);
                                # other objects: no scissor-like large roll (<= 20 deg)
                                jaw_tilt_z = abs(float(rot_grasp[2, 1]))
                                if jaw_tilt_z > max_jaw_tilt:
                                    continue

                                # Adaptive tcp_z: real fingertip (z=0.0005) keeps enough table
                                # clearance at full 100 mm opening
                                finger_min_rel_z = float(
                                    (finger_tcp_points(pre_open) @ rot_grasp.T)[:, 2].min()
                                )
                                table_pad = (
                                    0.0030
                                    if is_thin_cylinder
                                    else (0.0022 if is_ultra_flat else 0.0032)
                                )
                                need_z_table = table_top_z_m - finger_min_rel_z + table_pad
                                tcp_z = max(base_tcp_z, need_z_table)
                                max_tcp_z = top_z - eff_min_depth
                                if tall_round:
                                    max_tcp_z = min(
                                        max_tcp_z, body_tcp_max_z
                                    )  # strict cap <= 0.55h: never climb to neck/shoulder
                                if tcp_z > max_tcp_z:
                                    reasons.append(
                                        f"{dir_name} {tilt:.0f}°: fingertip too close to table"
                                    )
                                    continue
                                cand_grasps: list[tuple[float, np.ndarray, np.ndarray]] = []
                                if tall_round:
                                    # Tall round bottles/cans: insert deeply past bottle centre
                                    # along the frontal approach (28 down to 12/8 mm, never 0 mm)
                                    # while keeping tcp_z strictly inside the lower body band
                                    # (<= 0.55h). Try slightly higher body heights (up to max_tcp_z)
                                    # only if the lower height hits the basket rim or palm.
                                    z_tries_list = [tcp_z]
                                    if tcp_z + 0.015 < max_tcp_z - 0.003:
                                        z_tries_list.append(tcp_z + 0.015)
                                    if max_tcp_z > tcp_z + 0.004:
                                        z_tries_list.append(max_tcp_z)
                                    for tz_cand in z_tries_list:
                                        for cand_ins in insert_depths_m:
                                            c_pt = np.array(
                                                [
                                                    g_xy[0] + cand_ins * d_xy[0],
                                                    g_xy[1] + cand_ins * d_xy[1],
                                                    tz_cand,
                                                ],
                                                dtype=np.float64,
                                            )
                                            c_g = make_pose(c_pt, rot_grasp)
                                            if not palm_clears_item(
                                                c_g,
                                                item.pose,
                                                item.bounds_m,
                                                margin_m=palm_margin_m,
                                                radial_profile=radial_profile,
                                            ):
                                                continue
                                            if not kinematics.within_reach_sphere(c_g):
                                                continue
                                            if not collision.check_tcp_quick(
                                                c_g,
                                                pre_open,
                                                basket_wall_margin_m=0.004,
                                                basket_rim_margin_m=0.004,
                                                min_finger_table_m=0.0025,
                                                min_palm_table_m=0.007,
                                            ).ok:
                                                continue
                                            cand_grasps.append((cand_ins, c_pt, c_g))
                                            if len(cand_grasps) >= 2:
                                                break
                                        if cand_grasps:
                                            break
                                    if not cand_grasps:
                                        reasons.append(
                                            f"{dir_name} {tilt:.0f}°: palm/cam hits bottle or basket, or out of reach"
                                        )
                                        continue
                                else:
                                    base_pt = np.array([g_xy[0], g_xy[1], tcp_z], dtype=np.float64)
                                    base_g = make_pose(base_pt, rot_grasp)
                                    tz_try = tcp_z
                                    while not palm_clears_item(
                                        base_g,
                                        item.pose,
                                        item.bounds_m,
                                        margin_m=palm_margin_m,
                                        radial_profile=radial_profile,
                                    ):
                                        tz_try += 0.004
                                        if tz_try > max_tcp_z:
                                            break
                                        base_pt = np.array(
                                            [g_xy[0], g_xy[1], tz_try], dtype=np.float64
                                        )
                                        base_g = make_pose(base_pt, rot_grasp)
                                    if tz_try > max_tcp_z:
                                        reasons.append(
                                            f"{dir_name} {tilt:.0f}°: palm/cam hits object top"
                                        )
                                        continue
                                    if not kinematics.within_reach_sphere(base_g):
                                        reasons.append(
                                            f"{dir_name} {tilt:.0f}°: beyond wrist-sphere reach"
                                        )
                                        continue
                                    cand_grasps.append((0.0, base_pt, base_g))

                                min_fg_q = (
                                    0.0025
                                    if is_thin_cylinder
                                    else (0.0018 if is_ultra_flat else 0.0025)
                                )
                                check_app_item = (not is_ultra_flat) and (
                                    tilt >= 28.0 or jaw_tilt_z >= 0.14 or tall_round
                                )
                                app_item_margin = 0.0040 if height >= 0.075 else 0.0025
                                # Strict 100 mm opening throughout pregrasp and approach.
                                # For close-in objects (rn < 0.42 m), try 68 mm backoff before
                                # 88 mm so pre-grasp does not tuck the wrist into J5/J3 limits.
                                cand_opens = (pre_open,)
                                if height >= 0.055 and tilt >= 38.0:
                                    backoffs = (
                                        (PRE_GRASP_BACKOFF_M, PRE_GRASP_MIN_BACKOFF_M, 0.088)
                                        if rn < 0.42
                                        else (0.088, PRE_GRASP_BACKOFF_M, PRE_GRASP_MIN_BACKOFF_M)
                                    )
                                else:
                                    backoffs = (PRE_GRASP_BACKOFF_M, PRE_GRASP_MIN_BACKOFF_M)
                                for insert_m, grasp_point, grasp in cand_grasps:
                                    pre = None
                                    chosen_open = pre_open
                                    c_gq = None
                                    for try_open in cand_opens:
                                        cg_try = collision.check_tcp_quick(
                                            grasp,
                                            try_open,
                                            basket_wall_margin_m=0.004,
                                            basket_rim_margin_m=0.004,
                                            min_finger_table_m=min_fg_q,
                                            min_palm_table_m=0.007,
                                        )
                                        if not cg_try.ok:
                                            c_gq = cg_try
                                            continue
                                        if check_app_item and not ee_clears_item(
                                            grasp,
                                            try_open,
                                            item.pose,
                                            item.bounds_m,
                                            margin_m=app_item_margin,
                                            radial_profile=radial_profile,
                                        ):
                                            continue
                                        for backoff in backoffs:
                                            cand_pre = make_pose(
                                                grasp_point - backoff * approach, rot_grasp
                                            )
                                            if not (
                                                kinematics.within_reach_sphere(cand_pre)
                                                and collision.check_tcp_quick(
                                                    cand_pre, try_open, basket_wall_margin_m=0.004
                                                ).ok
                                            ):
                                                continue
                                            if check_app_item:
                                                clear_app = True
                                                for frac in (0.20, 0.40, 0.60, 0.80, 1.0):
                                                    mp = make_pose(
                                                        grasp_point - frac * backoff * approach,
                                                        rot_grasp,
                                                    )
                                                    if not ee_clears_item(
                                                        mp,
                                                        try_open,
                                                        item.pose,
                                                        item.bounds_m,
                                                        margin_m=app_item_margin,
                                                        radial_profile=radial_profile,
                                                    ):
                                                        clear_app = False
                                                        break
                                                if not clear_app:
                                                    continue
                                            pre = cand_pre
                                            chosen_open = try_open
                                            c_gq = cg_try
                                            break
                                        if pre is not None:
                                            break
                                    if pre is None:
                                        if c_gq is not None and not c_gq.ok:
                                            reasons.append(
                                                f"{dir_name} {tilt:.0f}° flip {flip:+.0f}: {c_gq.reason}"
                                            )
                                        else:
                                            reasons.append(
                                                f"{dir_name} {tilt:.0f}°: "
                                                "pre-grasp collision or approach hits object"
                                            )
                                        continue

                                    try:
                                        q_grasp = kinematics.solve_best(
                                            grasp, seed0, iterations=55, max_restarts=7
                                        )
                                        q_pre = kinematics.solve(
                                            pre, q_grasp, global_search=False, iterations=55
                                        )
                                    except IKError:
                                        reasons.append(
                                            f"{dir_name} {tilt:.0f}° flip {flip:+.0f}: "
                                            "no IK solution for grasp or pre-grasp"
                                        )
                                        continue
                                    if float(np.abs(q_pre - q_grasp).max()) > 0.85:
                                        continue

                                    c_g = collision.check_pose(
                                        side,
                                        q_grasp,
                                        chosen_open,
                                        min_finger_table_m=min_fg_q,
                                        min_non_finger_table_m=0.007,
                                        basket_wall_margin_m=0.004,
                                    )
                                    if not c_g.ok:
                                        reasons.append(
                                            f"{dir_name} {tilt:.0f}° grasp: "
                                            f"full-arm collision ({c_g.reason})"
                                        )
                                        continue
                                    c_p = collision.check_pose(
                                        side, q_pre, chosen_open, basket_wall_margin_m=0.004
                                    )
                                    if not c_p.ok:
                                        reasons.append(
                                            f"{dir_name} {tilt:.0f}° pre-grasp: "
                                            f"full-arm collision ({c_p.reason})"
                                        )
                                        continue
                                    c_app_mid = collision.check_pose(
                                        side,
                                        0.5 * (q_pre + q_grasp),
                                        chosen_open,
                                        min_finger_table_m=min_fg_q,
                                        min_non_finger_table_m=0.007,
                                        basket_wall_margin_m=0.004,
                                    )
                                    if not c_app_mid.ok:
                                        reasons.append(
                                            f"{dir_name} {tilt:.0f}° mid-approach: "
                                            f"full-arm collision ({c_app_mid.reason})"
                                        )
                                        continue

                                    tcp_in_item = np.linalg.inv(item.pose) @ grasp
                                    lift_res = None
                                    used_carry_clearance = CARRY_CLEARANCE_M
                                    for c_clear, c_dz in (
                                        (CARRY_CLEARANCE_M, lift_dz_pref),
                                        (CARRY_CLEARANCE_FALLBACK_M, lift_dz_fallback),
                                    ):
                                        lift_res = _solve_lift_stage(
                                            kinematics,
                                            collision,
                                            side,
                                            grasp_point,
                                            rot_grasp,
                                            q_grasp,
                                            closing3,
                                            rad_u,
                                            c_dz,
                                            eff_width,
                                            item,
                                            tcp_in_item,
                                            keep_orientation=tall_round,
                                        )
                                        if lift_res is not None:
                                            used_carry_clearance = c_clear
                                            break
                                    if lift_res is None:
                                        reasons.append(
                                            f"{dir_name} {tilt:.0f}°: lift infeasible or collides"
                                        )
                                        continue
                                    lift_clear, q_lift_clear, lift_pose, q_lift = lift_res

                                    place = place_poses(
                                        kinematics,
                                        collision,
                                        side,
                                        tcp_in_item,
                                        item.pose,
                                        item.hull_m,
                                        basket,
                                        eff_width,
                                        height,
                                        q_lift,
                                        allow_mild_tilt=allow_mild_place_tilt,
                                        carry_clearance_m=used_carry_clearance,
                                    )
                                    if (
                                        place is None
                                        and allow_mild_place_tilt
                                        and used_carry_clearance > CARRY_CLEARANCE_FALLBACK_M + 1e-6
                                    ):
                                        place = place_poses(
                                            kinematics,
                                            collision,
                                            side,
                                            tcp_in_item,
                                            item.pose,
                                            item.hull_m,
                                            basket,
                                            eff_width,
                                            height,
                                            q_lift,
                                            allow_mild_tilt=True,
                                            carry_clearance_m=CARRY_CLEARANCE_FALLBACK_M,
                                        )
                                        if place is not None:
                                            used_carry_clearance = CARRY_CLEARANCE_FALLBACK_M
                                    if place is None:
                                        reasons.append(
                                            f"{dir_name} {tilt:.0f}° flip {flip:+.0f}: "
                                            "no feasible collision-free placement"
                                        )
                                        # A 4 mm shallower depth at the same orientation shares the
                                        # same placement bottleneck; skip redundant place_poses work.
                                        break

                                    (
                                        yaw,
                                        slot_xy,
                                        above,
                                        release,
                                        q_above,
                                        q_release,
                                        place_score,
                                    ) = place
                                    pick_margin = min(
                                        kinematics.limit_margin(q_grasp),
                                        kinematics.limit_margin(q_pre),
                                        kinematics.limit_margin(q_lift),
                                    )
                                    pick_clear = min(c_g.clearance_m, c_p.clearance_m)
                                    cam_up_bonus = 0.25 if float(rot_grasp[2, 0]) < 0.0 else 0.0
                                    depth_bonus = (
                                        0.0
                                        if tall_round
                                        else min(top_z - float(grasp_point[2]), 0.055) * 8.0
                                    )
                                    insert_bonus = (insert_m * 30.0) if tall_round else 0.0
                                    height_pen = (
                                        max(0.0, float(grasp_point[2]) - base_tcp_z) * 10.0
                                        if tall_round
                                        else 0.0
                                    )
                                    frontal_pen = (
                                        (1.0 - frontal_dot) * 2.5 if round_upright else 0.0
                                    )
                                    low_margin_pen = max(0.0, 0.08 - pick_margin) * 15.0
                                    carry_bonus = (
                                        0.25
                                        if used_carry_clearance >= CARRY_CLEARANCE_M - 1e-4
                                        else 0.0
                                    )
                                    total_score = (
                                        place_score
                                        + min(pick_clear, 0.04) * 14.0
                                        + min(pick_margin, 0.25) * 3.0
                                        + cam_up_bonus
                                        + depth_bonus
                                        + insert_bonus
                                        + carry_bonus
                                        - height_pen
                                        - frontal_pen
                                        - reach_pen
                                        - low_margin_pen
                                        - (0.004 * tilt if tall_round else 0.012 * tilt)
                                        - 3.5 * jaw_tilt_z
                                        - 12.0 * abs(off)
                                        - 0.02 * abs(yt_deg)
                                        - (0.25 if lift_clear is not None else 0.0)
                                        - 0.20 * axis_idx
                                        - cross_bin_pen
                                        - pass_penalty
                                    )
                                    cand_plan = Plan(
                                        side=side,
                                        tilt_deg=float(tilt),
                                        closing_width_m=float(
                                            width if is_thin_cylinder else eff_width
                                        ),
                                        pre_open_m=float(chosen_open),
                                        item_height_m=float(height),
                                        q_pre=q_pre,
                                        q_grasp=q_grasp,
                                        q_lift_clear=q_lift_clear,
                                        q_lift=q_lift,
                                        q_above=q_above,
                                        q_release=q_release,
                                        grasp=grasp,
                                        pre=pre,
                                        lift_clear=lift_clear,
                                        lift=lift_pose,
                                        above=above,
                                        release=release,
                                        place_yaw_deg=yaw,
                                        place_slot_local_xy=slot_xy,
                                        score=total_score,
                                        pick_margin=float(pick_margin),
                                        reach_dist_m=float(rn),
                                        insert_m=float(insert_m),
                                        cross_bin=cross_bin,
                                        carry_clearance_m=float(used_carry_clearance),
                                    )
                                    if best_plan is None or cand_plan.score > best_plan.score:
                                        best_plan = cand_plan
                                        best_insert_m = insert_m
                                        best_frontal_dot = frontal_dot
                                    if (
                                        fast_accept
                                        and pick_margin >= 0.04
                                        and ((not round_upright) or frontal_dot >= 0.85)
                                    ):
                                        return best_plan
                                    break

                        if (
                            best_plan is not None
                            and best_plan.pick_margin >= 0.12
                            and (
                                best_plan.score >= 0.90
                                or (off == 0.0 and tilt <= 34.0 and best_plan.score >= 0.55)
                            )
                            and ((not round_upright) or best_frontal_dot >= 0.95)
                            and ((not tall_round) or best_insert_m >= BODY_INSERT_PREFERRED_M)
                        ):
                            return best_plan
                    if best_plan is not None:
                        return best_plan
                if best_plan is not None:
                    return best_plan
        return best_plan

    # Pass 1: main-axis (or frontal radial for round objects) + level placement + 4 mm palm margin
    found = _search_pass(
        yaw_tweaks_deg=(0.0,),
        tilts_deg=TILTS_DEG,
        allow_mild_place_tilt=False,
        round_fan_mode="narrow",
        insert_depths_m=BODY_INSERT_DEPTHS_M,
        palm_margin_m=0.004,
        pass_penalty=0.0,
        fast_accept=False,
    )
    if found is not None:
        return found

    # Pass 2: wider round fan + optimal radial slight-tilt placement + fine steep tilts
    found = _search_pass(
        yaw_tweaks_deg=(0.0,),
        tilts_deg=(14.0, 24.0, 34.0, 42.0, 46.0, 50.0, 54.0),
        allow_mild_place_tilt=True,
        allow_away_offset=True,
        round_fan_mode="medium",
        insert_depths_m=BODY_INSERT_FALLBACK_DEPTHS_M,
        max_directions=60 if round_upright else MAX_DIRECTIONS_PER_PASS,
        palm_margin_m=0.002,
        depth_relax_m=0.003,
        pass_penalty=0.35,
        fast_accept=True,
    )
    if found is not None:
        return found

    # Pass 3: narrow objects / thin cylinders yaw tweaks, or wide round fan fallback
    p3_yaws = (-18.0, 18.0, -28.0, 28.0) if is_thin_cylinder else (-14.0, 14.0)
    found = _search_pass(
        yaw_tweaks_deg=p3_yaws,
        tilts_deg=(18.0, 30.0, 42.0, 52.0),
        allow_mild_place_tilt=True,
        allow_away_offset=False,
        round_fan_mode="wide",
        insert_depths_m=BODY_INSERT_FALLBACK_DEPTHS_M,
        max_directions=45 if round_upright else MAX_DIRECTIONS_PER_PASS,
        palm_margin_m=0.002,
        depth_relax_m=0.003,
        pass_penalty=0.70,
        fast_accept=True,
    )
    if found is not None:
        return found

    raise ExpertFailure("No collision-free grasp-and-place plan: " + "; ".join(reasons[-4:]))


def _find_safe_joint_waypoints(
    skills: Skills,
    collision: WorkcellCollisionChecker,
    side: str,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    opening_m: float,
    *,
    held_hull_m: np.ndarray | None = None,
    tcp_in_item: np.ndarray | None = None,
    extra_arch_z: float = 0.0,
    basket_rim_margin_m: float = 0.003,
    min_held_bottom_z: float | None = None,
) -> np.ndarray:
    """Find a collision-free joint waypoint sequence from q_start to q_goal (direct, or with an
    automatically inserted high bridging waypoint)."""
    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_goal, dtype=np.float64)
    kin = skills.kinematics[side]
    item_in_tcp = (
        np.linalg.inv(tcp_in_item)
        if (held_hull_m is not None and tcp_in_item is not None and min_held_bottom_z is not None)
        else None
    )

    def _path_min_item_z(q_path: np.ndarray) -> float:
        if item_in_tcp is None or held_hull_m is None:
            return math.inf
        low = math.inf
        for qi in q_path[::2]:
            ip = kin.tcp_pose(qi) @ item_in_tcp
            z_min = float((held_hull_m @ ip[:3, :3].T + ip[:3, 3])[:, 2].min())
            if z_min < low:
                low = z_min
        return low

    best_fallback: tuple[float, np.ndarray] | None = None
    direct_wps = np.vstack([q0, q1])
    direct_geo = sample_joint_segment(direct_wps, max_step_rad=0.04)
    if collision.check_path(
        side,
        direct_geo.q,
        opening_m,
        held_hull_m=held_hull_m,
        tcp_in_item=tcp_in_item,
        basket_wall_margin_m=0.003,
        basket_rim_margin_m=basket_rim_margin_m,
    ).ok:
        min_z = _path_min_item_z(direct_geo.q)
        if min_held_bottom_z is None or min_z >= min_held_bottom_z:
            return direct_wps
        best_fallback = (min_z, direct_wps)

    p0 = kin.tcp_pose(q0)
    p1 = kin.tcp_pose(q1)
    mid_xy = 0.5 * (p0[:2, 3] + p1[:2, 3])
    mid_xy[0] = max(mid_xy[0], LEFT_WALL_X_M + 0.14)
    base_z = (
        max(float(p0[2, 3]), float(p1[2, 3]))
        if min_held_bottom_z is not None
        else max(float(p0[2, 3]), float(p1[2, 3]), extra_arch_z)
    )
    dz_cands = (0.02, 0.06, 0.11, 0.16) if min_held_bottom_z is not None else (0.06, 0.11, 0.16)
    for dz in dz_cands:
        mid_pose = make_pose([mid_xy[0], mid_xy[1], base_z + dz], p1[:3, :3])
        try:
            q_mid = kin.solve(mid_pose, 0.5 * (q0 + q1), iterations=70)
        except IKError:
            continue
        arch_wps = np.vstack([q0, q_mid, q1])
        arch_geo = sample_joint_segment(arch_wps, max_step_rad=0.04)
        if collision.check_path(
            side,
            arch_geo.q,
            opening_m,
            held_hull_m=held_hull_m,
            tcp_in_item=tcp_in_item,
            basket_wall_margin_m=0.003,
            basket_rim_margin_m=basket_rim_margin_m,
        ).ok:
            min_z = _path_min_item_z(arch_geo.q)
            if min_held_bottom_z is None or min_z >= min_held_bottom_z:
                return arch_wps
            if best_fallback is None or min_z > best_fallback[0]:
                best_fallback = (min_z, arch_wps)

    if best_fallback is not None:
        return best_fallback[1]

    q_high = 0.5 * (q0 + q1)
    q_high[1] = max(kin.lower[1] + 0.05, min(q0[1], q1[1]) - 0.35)
    q_high[2] = max(kin.lower[2] + 0.05, min(q0[2], q1[2]) - 0.25)
    arch2_wps = np.vstack([q0, q_high, q1])
    arch2_geo = sample_joint_segment(arch2_wps, max_step_rad=0.04)
    if collision.check_path(
        side,
        arch2_geo.q,
        opening_m,
        held_hull_m=held_hull_m,
        tcp_in_item=tcp_in_item,
        basket_wall_margin_m=0.002,
        basket_rim_margin_m=max(0.002, basket_rim_margin_m - 0.005),
    ).ok:
        return arch2_wps
    return direct_wps


def _plan_safe_joint_transfer(
    skills: Skills,
    collision: WorkcellCollisionChecker,
    side: str,
    q_goal: np.ndarray,
    opening_m: float,
    *,
    held_hull_m: np.ndarray | None = None,
    tcp_in_item: np.ndarray | None = None,
    max_vel: float = FAST_JOINT_VEL,
    max_acc: float = FAST_JOINT_ACC,
    extra_arch_z: float = 0.0,
) -> np.ndarray:
    """Plan a collision-free PCHIP joint trajectory from the current joints to q_goal, inserting a
    high bridging waypoint automatically when needed."""
    wps = _find_safe_joint_waypoints(
        skills,
        collision,
        side,
        skills.arm_command(side),
        q_goal,
        opening_m,
        held_hull_m=held_hull_m,
        tcp_in_item=tcp_in_item,
        extra_arch_z=extra_arch_z,
    )
    return smooth_joint_trajectory(
        wps, skills.ctx.control_dt, max_vel_rad_s=max_vel, max_acc_rad_s2=max_acc
    )


def _plan_continuous_pair(
    seg_a: PathSegment,
    seg_b: PathSegment,
    control_dt: float,
    *,
    blend_candidates: tuple[tuple[float, float], ...],
    max_blend_rad_a: float = 0.28,
    max_blend_rad_b: float = 0.16,
    check_blend_fn=None,
) -> tuple[np.ndarray, list[str]]:
    """Blend the two geometric paths, trying corner radii from largest to smallest; the first radius
    that passes the collision check gets a single 1D TOPP continuous time parameterization."""
    chosen = None
    for fa, fb in blend_candidates:
        q_all, v_all, a_all, ph_all, (b0, b1) = blend_two_segments(
            seg_a,
            seg_b,
            blend_frac_a=fa,
            blend_frac_b=fb,
            max_blend_rad_a=max_blend_rad_a,
            max_blend_rad_b=max_blend_rad_b,
        )
        if (
            fa > 0.0
            and fb > 0.0
            and check_blend_fn is not None
            and b1 > b0
            and not check_blend_fn(q_all[b0 : b1 + 1])
        ):
            continue
        chosen = (q_all, v_all, a_all, ph_all)
        break
    if chosen is None:
        q_all, v_all, a_all, ph_all, _ = blend_two_segments(
            seg_a, seg_b, blend_frac_a=0.0, blend_frac_b=0.0
        )
        chosen = (q_all, v_all, a_all, ph_all)
    return time_parameterize_polyline(*chosen, control_dt)


def _basket_disturbance(
    basket_now: ContainerState, basket_init: ContainerState
) -> tuple[float, float]:
    shift_m = float(np.linalg.norm(basket_now.pose[:2, 3] - basket_init.pose[:2, 3]))
    tilt_deg = math.degrees(math.acos(float(np.clip(basket_now.pose[2, 2], -1.0, 1.0))))
    return shift_m, tilt_deg


def run(ctx: ExpertContext) -> None:
    skills = Skills(ctx)
    world = ctx.state()
    item = world.objects["target"]
    round_upright = is_round_upright(item.bounds_m, item.pose)
    radial_profile: RadialProfile | None = (
        build_radial_profile(item.hull_m) if round_upright else None
    )
    tall_round = is_tall_round(
        item.bounds_m, item.pose
    )  # tall round objects: place upright, correcting small in-hand tilt
    basket_init = world.containers["basket"]
    idle_q = {s: skills.arm_command(s) for s in ARMS}
    collision = WorkcellCollisionChecker(
        skills.kinematics, world.table_top_z_m, basket_init, idle_q
    )

    # 1. Arm selection and joint full-chain planning:
    # Prioritize the arm that is comfortably close to the object and has balanced reach to both
    # object and basket; compare both arms unless the first arm is demonstrably the closer,
    # high-margin, deep-insert choice.
    arm_var = ctx.spec.variant.get(
        "arm", "auto"
    )  # task variants have no arm key, so always auto; tests may set arm
    item_xy = item.hull_world()[:, :2].mean(0)
    bin_xy = basket_init.pose[:2, 3]
    dist_item = {s: float(np.linalg.norm(item_xy - skills.kinematics[s].base[:2, 3])) for s in ARMS}
    dist_bin = {s: float(np.linalg.norm(bin_xy - skills.kinematics[s].base[:2, 3])) for s in ARMS}
    if arm_var in ARMS:
        candidate_sides = [arm_var]
    else:
        candidate_sides = sorted(
            ARMS,
            key=lambda s: (
                1.4 * dist_item[s] + 0.8 * dist_bin[s] + 0.6 * max(dist_item[s], dist_bin[s])
            ),
        )

    plan: Plan | None = None
    plan_errors: list[str] = []
    for cand_side in candidate_sides:
        try:
            cand = plan_pick_place(
                skills.kinematics[cand_side],
                item,
                basket_init,
                collision=collision,
                side=cand_side,
                table_top_z_m=world.table_top_z_m,
            )
            if plan is None or cand.score > plan.score:
                plan = cand
            other_side = "right" if cand_side == "left" else "left"
            clearly_best_arm = (
                dist_item[cand_side] <= dist_item[other_side] + 0.02
                and cand.reach_dist_m <= 0.50
                and cand.pick_margin >= 0.12
                and not cand.cross_bin
                and ((not tall_round) or cand.insert_m >= BODY_INSERT_PREFERRED_M)
                and cand.score >= 1.80
            )
            if arm_var in ARMS or clearly_best_arm:
                break
        except ExpertFailure as err:
            plan_errors.append(f"{cand_side}: {err}")

    if plan is None:  # nothing moved: infeasible layout, resampled; not an exec failure
        raise LayoutInfeasible("; ".join(plan_errors) or "No feasible grasp-and-place plan")

    side = plan.side
    kin = skills.kinematics[side]
    # Keep gripper strictly full-open (100 mm) throughout pregrasp and approach
    pre_open = ctx.robot.gripper_max_opening_m
    release_open = min(
        ctx.robot.gripper_max_opening_m, plan.closing_width_m + RELEASE_EXTRA_OPENING_M
    )

    def _guard_basket(_step_i: int) -> None:
        if _step_i % 2 != 0:
            return
        shift_m, tilt_deg = _basket_disturbance(ctx.state().containers["basket"], basket_init)
        if shift_m > MAX_LIVE_BASKET_SHIFT_M or tilt_deg > MAX_LIVE_BASKET_TILT_DEG:
            raise ExpertFailure(
                f"Basket pushed beyond limit (shift {shift_m * 1000:.1f} mm, tilt {tilt_deg:.1f}°)"
            )

    # 2 & 3. pregrasp -> approach: single continuous plan with a smooth rounded corner at the
    # pre-grasp point (no stop); gripper stays strictly at 100 mm full open until approach settles.
    is_heavy = (item.mass_kg >= HEAVY_MASS_KG) or tall_round
    is_flat = plan.item_height_m <= 0.032
    is_thin_cyl = plan.item_height_m <= 0.025
    min_fg_app = 0.0025 if is_thin_cyl else (0.0018 if is_flat else 0.0025)

    pre_wps = _find_safe_joint_waypoints(
        skills,
        collision,
        side,
        skills.arm_command(side),
        plan.q_pre,
        pre_open,
        extra_arch_z=basket_init.pose[2, 3] + basket_init.rim_height_m + 0.09,
    )
    seg_pre = sample_joint_segment(
        pre_wps, max_vel=FAST_JOINT_VEL, max_acc=FAST_JOINT_ACC, phase="pregrasp"
    )
    seg_app = sample_cartesian_segment(
        kin,
        plan.q_pre,
        plan.grasp,
        lin_speed=APPROACH_SPEED_M_S,
        rot_speed=1.2,
        max_joint_vel=CARRY_JOINT_VEL,
        max_joint_acc=CARRY_JOINT_ACC,
        phase="approach",
    )

    def _check_pre_app_blend(q_slice: np.ndarray) -> bool:
        if not collision.check_path(
            side,
            q_slice,
            pre_open,
            stride=1,
            basket_wall_margin_m=0.003,
            basket_rim_margin_m=0.003,
            min_finger_table_m=min_fg_app,
            min_non_finger_table_m=0.007,
        ).ok:
            return False
        item_margin = 0.004 if tall_round else 0.002
        for qk in q_slice:
            tcp = kin.tcp_pose(qk)
            if not palm_clears_item(
                tcp,
                item.pose,
                item.bounds_m,
                margin_m=item_margin,
                radial_profile=radial_profile,
            ):
                return False
            if not ee_clears_item(
                tcp,
                pre_open,
                item.pose,
                item.bounds_m,
                margin_m=item_margin,
                radial_profile=radial_profile,
            ):
                return False
        return True

    pre_app_cands = (
        ((0.22, 0.25), (0.14, 0.16), (0.0, 0.0))
        if tall_round
        else ((0.28, 0.34), (0.20, 0.24), (0.12, 0.14), (0.0, 0.0))
    )
    pre_app_traj, pre_app_phases = _plan_continuous_pair(
        seg_pre,
        seg_app,
        ctx.control_dt,
        blend_candidates=pre_app_cands,
        max_blend_rad_a=0.24 if tall_round else 0.28,
        max_blend_rad_b=0.10 if tall_round else 0.14,
        check_blend_fn=_check_pre_app_blend,
    )
    pre_app_grip = np.full(len(pre_app_traj), pre_open, dtype=np.float64)
    skills.follow_phases(
        side, pre_app_traj, pre_app_phases, gripper_path=pre_app_grip, on_step=_guard_basket
    )
    # Wait (0 rows if already converged, up to 0.30 s) so the physical TCP actually reaches the
    # grasp pose before commanding gripper = 0.
    skills.settle(
        side,
        "approach",
        tolerance_rad=APPROACH_SETTLE_TOL_RAD,
        timeout_s=APPROACH_SETTLE_TIMEOUT_S,
    )
    _guard_basket(0)

    # 4. close: once at the grasp pose, command opening straight to 0; closing speed is set by
    # the finger joint velocity limit (calibrated against the real gripper's closing curve).
    squeeze_m = 0.048 if is_heavy else (0.044 if is_flat else 0.034)
    squeeze_rows = 4 if (is_heavy or is_flat) else 3
    if not skills.close_until_contact(
        side,
        "close",
        min_force_n=0.8,
        confirm_rows=2,
        squeeze_m=squeeze_m,
        squeeze_rows=squeeze_rows,
        speed=0.085,
        expected_width_m=plan.closing_width_m,
        settle_s=0.0,
        direct=True,
    ):
        raise ExpertFailure("No stable two-finger contact after closing; aborting early")

    # 5. lift: vertical lift-off (a two-stage lift is merged into one continuous smooth trajectory,
    # removing the hitch at lift_clear)
    start_z = float(ctx.state().objects["target"].hull_world()[:, 2].mean())
    q_cur_lift = skills.arm_command(side)
    lift_spd = 0.13 if (is_heavy or tall_round) else (0.14 if is_flat else LIFT_SPEED_M_S)
    carry_acc = 2.6 if tall_round else (2.9 if (is_heavy or is_flat) else CARRY_JOINT_ACC)
    if plan.lift_clear is not None and plan.q_lift_clear is not None:
        try:
            seg_l1 = sample_cartesian_segment(
                kin,
                q_cur_lift,
                plan.lift_clear,
                lin_speed=lift_spd,
                rot_speed=1.3,
                max_joint_vel=CARRY_JOINT_VEL,
                max_joint_acc=carry_acc,
                phase="lift",
            )
        except ExpertFailure:
            seg_l1 = sample_joint_segment(
                np.vstack([q_cur_lift, plan.q_lift_clear]),
                max_vel=CARRY_JOINT_VEL,
                max_acc=carry_acc,
                phase="lift",
            )
        try:
            seg_l2 = sample_cartesian_segment(
                kin,
                seg_l1.q[-1],
                plan.lift,
                lin_speed=lift_spd,
                rot_speed=1.4,
                max_joint_vel=CARRY_JOINT_VEL,
                max_joint_acc=carry_acc,
                phase="lift",
            )
        except ExpertFailure:
            seg_l2 = sample_joint_segment(
                np.vstack([seg_l1.q[-1], plan.q_lift]),
                max_vel=CARRY_JOINT_VEL,
                max_acc=carry_acc,
                phase="lift",
            )

        def _check_lift_blend(q_slice: np.ndarray) -> bool:
            return collision.check_path(
                side,
                q_slice,
                plan.closing_width_m,
                stride=1,
                basket_wall_margin_m=0.003,
                basket_rim_margin_m=0.003,
            ).ok

        lift_cands = (
            ((0.22, 0.22), (0.12, 0.12), (0.0, 0.0))
            if tall_round
            else ((0.30, 0.28), (0.18, 0.18), (0.0, 0.0))
        )
        lift_path, _ = _plan_continuous_pair(
            seg_l1,
            seg_l2,
            ctx.control_dt,
            blend_candidates=lift_cands,
            max_blend_rad_a=0.08 if tall_round else 0.10,
            max_blend_rad_b=0.14 if tall_round else 0.18,
            check_blend_fn=_check_lift_blend,
        )
    else:
        try:
            lift_path = skills.plan_line(
                side, plan.lift, speed=lift_spd, rot_speed=1.3, max_joint_vel=CARRY_JOINT_VEL
            )
        except ExpertFailure:
            lift_path = smooth_joint_trajectory(
                np.vstack([q_cur_lift, plan.q_lift]),
                ctx.control_dt,
                max_vel_rad_s=CARRY_JOINT_VEL,
                max_acc_rad_s2=carry_acc,
            )
    skills.follow(side, lift_path, "lift", on_step=_guard_basket)

    # 6. lift_hold: only 1 frame (0.05 s, no visible pause, still satisfies the phase contract),
    # with a live check that the grasp holds and clears the basket rim.
    skills.hold(ctx.control_dt, "lift_hold")
    world = ctx.state()
    held = world.objects["target"]
    basket_now = world.containers["basket"]
    held_hull_w = held.hull_world()
    risen = float(held_hull_w[:, 2].mean()) - start_z
    expected_rise = float(plan.lift[2, 3] - plan.grasp[2, 3])
    rim_world_z = float(basket_now.pose[2, 3]) + basket_now.rim_height_m
    held_bottom_z = float(held_hull_w[:, 2].min())
    if risen < 0.65 * expected_rise or held_bottom_z < rim_world_z + 0.010:
        raise ExpertFailure(
            f"Object slipped or lagged on lift (rose {risen * 100:.1f} cm, "
            f"expected {expected_rise * 100:.1f} cm)"
        )
    if float(world.finger_contact_n[side].min()) < 0.2:
        raise ExpertFailure("Two-finger contact lost after lift; object may have slipped")
    shift_m, tilt_deg = _basket_disturbance(basket_now, basket_init)
    if shift_m > MAX_LIVE_BASKET_SHIFT_M or tilt_deg > MAX_LIVE_BASKET_TILT_DEG:
        raise ExpertFailure(f"Basket shift over limit after lift ({shift_m * 1000:.1f} mm)")

    # 7. Re-validate / fine-tune the placement plan with measured in-hand and basket poses
    tcp_in_item = np.linalg.inv(held.pose) @ world.tcp_pose[side]
    item_in_tcp = np.linalg.inv(tcp_in_item)
    place_ref_pose = _uprighted(held.pose) if tall_round else held.pose
    collision_now = WorkcellCollisionChecker(
        skills.kinematics, world.table_top_z_m, basket_now, idle_q
    )
    replan_yaws = [plan.place_yaw_deg + d for d in (0, -5, 5, -10, 10, -20, 20)]
    replan_slots = [tuple(plan.place_slot_local_xy.tolist()), *_candidate_slots(basket_now)]
    place = place_poses(
        kin,
        collision_now,
        side,
        tcp_in_item,
        place_ref_pose,
        held.hull_m,
        basket_now,
        plan.closing_width_m,
        plan.item_height_m,
        skills.arm_command(side),
        yaw_candidates=replan_yaws,
        slot_candidates=replan_slots,
        strict_wall_margin_m=0.004,
        carry_clearance_m=plan.carry_clearance_m,
    )
    if place is None:
        place = place_poses(
            kin,
            collision_now,
            side,
            tcp_in_item,
            place_ref_pose,
            held.hull_m,
            basket_now,
            plan.closing_width_m,
            plan.item_height_m,
            skills.arm_command(side),
            strict_wall_margin_m=0.002,
            fit_margin_m=0.003,
            allow_mild_tilt=True,
            carry_clearance_m=CARRY_CLEARANCE_FALLBACK_M,
        )
    if place is None:
        place = place_poses(
            kin,
            collision_now,
            side,
            tcp_in_item,
            place_ref_pose,
            held.hull_m,
            basket_now,
            plan.closing_width_m,
            plan.item_height_m,
            skills.arm_command(side),
            strict_wall_margin_m=0.001,
            fit_margin_m=0.0015,
            allow_mild_tilt=True,
            carry_clearance_m=CARRY_CLEARANCE_FALLBACK_M,
        )
    if place is None:
        # Final fallback: reuse the pre-planned (plan.above, plan.release) if, under the measured
        # in-hand pose and the latest basket pose, the object still lands in the cavity without
        # collision
        pred_item_rel = plan.release @ item_in_tcp
        if (
            fits_in_basket(pred_item_rel, held.hull_m, basket_now, margin_m=0.001)
            and collision_now.check_pose(
                side,
                plan.q_above,
                plan.closing_width_m,
                held_hull_m=held.hull_m,
                tcp_in_item=tcp_in_item,
                basket_wall_margin_m=0.001,
                basket_rim_margin_m=0.001,
            ).ok
            and collision_now.check_pose(
                side,
                plan.q_release,
                release_open,
                held_hull_m=held.hull_m,
                tcp_in_item=tcp_in_item,
                basket_wall_margin_m=0.001,
                basket_rim_margin_m=0.001,
                ignore_basket_floor_for_item=True,
            ).ok
        ):
            place = (
                plan.place_yaw_deg,
                plan.place_slot_local_xy,
                plan.above,
                plan.release,
                plan.q_above,
                plan.q_release,
                0.0,
            )
    if place is None:
        raise ExpertFailure("No collision-free placement for the measured in-hand pose")
    _, _, above, release, q_above, q_release, _ = place

    def _guard_carry(_step_i: int) -> None:
        if _step_i % 2 != 0:
            return
        w = ctx.state()
        exp_item_pos = (w.tcp_pose[side] @ item_in_tcp)[:3, 3]
        drift = float(np.linalg.norm(w.objects["target"].pose[:3, 3] - exp_item_pos))
        if drift > MAX_IN_HAND_DRIFT_M:
            raise ExpertFailure(f"Object slipped in transfer (in-hand drift {drift * 1000:.1f} mm)")
        sh, tl = _basket_disturbance(w.containers["basket"], basket_init)
        if sh > MAX_LIVE_BASKET_SHIFT_M or tl > MAX_LIVE_BASKET_TILT_DEG:
            raise ExpertFailure(
                f"Basket pushed in transfer (shift {sh * 1000:.1f} mm, tilt {tl:.1f}°)"
            )

    # 8 & 9. transfer -> lower: merged into one continuous trajectory that turns smoothly into the
    # descent above the basket while keeping at least TRANSFER_RIM_MARGIN_M (15 mm) over the rim.
    seg_transfer: PathSegment | None = None
    try:
        cand_tr = sample_cartesian_segment(
            kin,
            skills.arm_command(side),
            above,
            lin_speed=TRANSFER_SPEED_M_S,
            rot_speed=1.4,
            max_joint_vel=CARRY_JOINT_VEL,
            max_joint_acc=carry_acc,
            phase="transfer",
        )
        if collision_now.check_path(
            side,
            cand_tr.q,
            plan.closing_width_m,
            held_hull_m=held.hull_m,
            tcp_in_item=tcp_in_item,
            basket_wall_margin_m=0.004,
            basket_rim_margin_m=TRANSFER_RIM_MARGIN_M,
        ).ok:
            seg_transfer = cand_tr
    except ExpertFailure:
        seg_transfer = None

    if seg_transfer is None:
        tr_wps = _find_safe_joint_waypoints(
            skills,
            collision_now,
            side,
            skills.arm_command(side),
            q_above,
            plan.closing_width_m,
            held_hull_m=held.hull_m,
            tcp_in_item=tcp_in_item,
            extra_arch_z=rim_world_z + plan.item_height_m + 0.09,
            basket_rim_margin_m=TRANSFER_RIM_MARGIN_M,
            min_held_bottom_z=rim_world_z + 0.035,
        )
        seg_transfer = sample_joint_segment(
            tr_wps, max_vel=CARRY_JOINT_VEL, max_acc=carry_acc, phase="transfer"
        )

    q_above_start = seg_transfer.q[-1]
    try:
        seg_lower = sample_cartesian_segment(
            kin,
            q_above_start,
            release,
            lin_speed=LOWER_SPEED_M_S,
            rot_speed=1.2,
            max_joint_vel=CARRY_JOINT_VEL,
            max_joint_acc=carry_acc,
            phase="lower",
        )
    except ExpertFailure:
        seg_lower = sample_joint_segment(
            np.vstack([q_above_start, q_release]),
            max_vel=0.9,
            max_acc=2.8,
            phase="lower",
        )

    def _check_transfer_lower_blend(q_slice: np.ndarray) -> bool:
        return collision_now.check_path(
            side,
            q_slice,
            plan.closing_width_m,
            stride=1,
            held_hull_m=held.hull_m,
            tcp_in_item=tcp_in_item,
            basket_wall_margin_m=0.004,
            basket_rim_margin_m=TRANSFER_RIM_MARGIN_M,
            ignore_basket_floor_for_item=True,
        ).ok

    tr_lo_cands = (
        ((0.20, 0.22), (0.12, 0.14), (0.0, 0.0))
        if tall_round
        else ((0.26, 0.28), (0.16, 0.18), (0.08, 0.10), (0.0, 0.0))
    )
    tr_lo_traj, tr_lo_phases = _plan_continuous_pair(
        seg_transfer,
        seg_lower,
        ctx.control_dt,
        blend_candidates=tr_lo_cands,
        max_blend_rad_a=0.20 if tall_round else 0.24,
        max_blend_rad_b=0.09 if tall_round else 0.12,
        check_blend_fn=_check_transfer_lower_blend,
    )
    skills.follow_phases(side, tr_lo_traj, tr_lo_phases, on_step=_guard_carry)

    # 10. release: smoothly open to a safe clearance width and retreat as soon as the fingertips
    # leave the object (no long dead pause)
    skills.set_gripper(side, release_open, "release", speed=RELEASE_GRIPPER_SPEED_M_S)
    for _ in range(2):
        if skills.opening(side) >= min(release_open - 0.004, plan.closing_width_m + 0.014):
            break
        skills.ctx.step(skills.command, "release")

    # 11 & 12. retreat -> home: merged into one continuous trajectory; for side-grasped tall
    # bottles prefer pulling back horizontally away from the bottle body before arching home so
    # the fingers do not clip the bottle cap on lift-out.
    placed_item = ctx.state().objects["target"]
    placed_top_z = float(placed_item.hull_world()[:, 2].max())
    q_cur_ret = skills.arm_command(side)
    seg_retreat: PathSegment | None = None
    if tall_round:

        def _try_retreat_pose(
            pose: np.ndarray, *, margin_m: float, check_item: bool
        ) -> PathSegment | None:
            if not kin.within_reach_sphere(pose):
                return None
            try:
                cand = sample_cartesian_segment(
                    kin,
                    q_cur_ret,
                    pose,
                    lin_speed=RETREAT_SPEED_M_S,
                    rot_speed=1.4,
                    max_joint_vel=FAST_JOINT_VEL,
                    max_joint_acc=FAST_JOINT_ACC,
                    phase="retreat",
                )
            except ExpertFailure:
                return None
            if not collision_now.check_path(
                side,
                cand.q,
                release_open,
                stride=1,
                basket_wall_margin_m=margin_m,
                basket_rim_margin_m=margin_m,
            ).ok:
                return None
            if check_item and not ee_clears_item(
                pose,
                release_open,
                placed_item.pose,
                placed_item.bounds_m,
                margin_m=0.005,
                radial_profile=radial_profile,
            ):
                return None
            return cand

        tcp_rel = kin.tcp_pose(q_cur_ret)
        app_h = tcp_rel[:2, 2].copy()
        an = float(np.linalg.norm(app_h))
        if an > 0.25:
            app_h /= an
            for back_m in (0.055, 0.042):
                ret_pt = tcp_rel[:3, 3] + np.array([-back_m * app_h[0], -back_m * app_h[1], 0.015])
                seg_retreat = _try_retreat_pose(
                    make_pose(ret_pt, tcp_rel[:3, :3]), margin_m=0.004, check_item=True
                )
                if seg_retreat is not None:
                    break
        if seg_retreat is None and placed_top_z + 0.035 > float(above[2, 3]):
            high_ret = above.copy()
            high_ret[2, 3] = placed_top_z + 0.035
            seg_retreat = _try_retreat_pose(high_ret, margin_m=0.003, check_item=False)

    if seg_retreat is None:
        try:
            seg_retreat = sample_cartesian_segment(
                kin,
                q_cur_ret,
                above,
                lin_speed=RETREAT_SPEED_M_S,
                rot_speed=1.4,
                max_joint_vel=FAST_JOINT_VEL,
                max_joint_acc=FAST_JOINT_ACC,
                phase="retreat",
            )
        except ExpertFailure:
            seg_retreat = sample_joint_segment(
                np.vstack([q_cur_ret, q_above]),
                max_vel=FAST_JOINT_VEL,
                max_acc=FAST_JOINT_ACC,
                phase="retreat",
            )

    q_home = ctx.robot.home_qpos[ctx.robot.arm_slice(side)]
    ret_arch_z = max(rim_world_z + 0.11, placed_top_z + 0.04) if tall_round else rim_world_z + 0.10
    home_wps = _find_safe_joint_waypoints(
        skills,
        collision_now,
        side,
        seg_retreat.q[-1],
        q_home,
        ctx.robot.gripper_max_opening_m,
        extra_arch_z=ret_arch_z,
        basket_rim_margin_m=0.008,
    )
    seg_home = sample_joint_segment(
        home_wps, max_vel=FAST_JOINT_VEL, max_acc=FAST_JOINT_ACC, phase="home"
    )

    def _check_retreat_home_blend(q_slice: np.ndarray) -> bool:
        if not collision_now.check_path(
            side,
            q_slice,
            release_open,
            stride=1,
            basket_wall_margin_m=0.003,
            basket_rim_margin_m=0.005,
        ).ok:
            return False
        half = len(q_slice) // 2
        if not collision_now.check_path(
            side,
            q_slice[half:],
            ctx.robot.gripper_max_opening_m,
            stride=1,
            basket_wall_margin_m=0.003,
            basket_rim_margin_m=0.005,
        ).ok:
            return False
        if tall_round:
            # Tall round bottles/cans stand above the rim: the retreat turn must keep both fingers
            # and the palm fully clear of the just-placed bottle so it is not knocked over
            for idx_k, qk in enumerate(q_slice):
                open_k = release_open if idx_k < half else ctx.robot.gripper_max_opening_m
                if not ee_clears_item(
                    kin.tcp_pose(qk),
                    open_k,
                    placed_item.pose,
                    placed_item.bounds_m,
                    margin_m=0.005,
                    radial_profile=radial_profile,
                ):
                    return False
        return True

    ret_home_cands = (
        ((0.20, 0.22), (0.12, 0.14), (0.0, 0.0))
        if tall_round
        else ((0.30, 0.25), (0.20, 0.18), (0.10, 0.10), (0.0, 0.0))
    )
    ret_home_traj, ret_home_phases = _plan_continuous_pair(
        seg_retreat,
        seg_home,
        ctx.control_dt,
        blend_candidates=ret_home_cands,
        max_blend_rad_a=0.08 if tall_round else 0.14,
        max_blend_rad_b=0.22 if tall_round else 0.28,
        check_blend_fn=_check_retreat_home_blend,
    )
    g_ret_start = float(skills.command[ctx.robot.gripper_index(side)])
    g_home_goal = ctx.robot.gripper_max_opening_m
    ret_home_grip = np.full(len(ret_home_traj), g_ret_start, dtype=np.float64)
    home_indices = [i for i, p in enumerate(ret_home_phases) if p == "home"]
    if home_indices:
        ramps = np.linspace(g_ret_start, g_home_goal, len(home_indices) + 1)[1:]
        for k, idx_h in enumerate(home_indices):
            ret_home_grip[idx_h] = ramps[k]
    skills.follow_phases(
        side, ret_home_traj, ret_home_phases, gripper_path=ret_home_grip, on_step=_guard_basket
    )
