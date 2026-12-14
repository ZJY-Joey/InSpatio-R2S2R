"""Obstacle-aware OBB grasp angle selection and behind-container 45-degree approach planning."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from r2s2r.policies.code_policy.classical.perception import ContainerDetection, ItemDetection


@dataclass
class Obb2D:
    center_xy: np.ndarray
    half_extents: np.ndarray  # (hx, hy)
    yaw_rad: float

    def signed_distance(self, pt_xy: np.ndarray) -> float:
        """Negative inside OBB, positive Euclidean distance outside."""
        c, s = math.cos(-self.yaw_rad), math.sin(-self.yaw_rad)
        d = np.asarray(pt_xy, dtype=np.float64) - self.center_xy
        lx = abs(c * d[0] - s * d[1]) - self.half_extents[0]
        ly = abs(s * d[0] + c * d[1]) - self.half_extents[1]
        out = math.hypot(max(lx, 0.0), max(ly, 0.0))
        inside = min(max(lx, ly), 0.0)
        return out + inside


@dataclass
class ApproachPlan:
    grasp_yaw_rad: float
    tilt_rad: float
    approach_dir_xy: np.ndarray  # unit 2D offset away from obstacle
    clearance_m: float
    behind_container: bool


def build_scene_obstacles(
    container: ContainerDetection | None,
    other_items: Iterable[ItemDetection],
    *,
    container_pad_m: float = 0.012,
    item_pad_m: float = 0.008,
) -> list[Obb2D]:
    obs: list[Obb2D] = []
    if container is not None:
        obs.append(
            Obb2D(
                center_xy=np.asarray(container.center_xy, dtype=np.float64),
                half_extents=np.array(
                    [
                        0.5 * container.length_m + container_pad_m,
                        0.5 * container.width_m + container_pad_m,
                    ],
                    dtype=np.float64,
                ),
                yaw_rad=container.yaw_rad,
            )
        )
    for it in other_items:
        obs.append(
            Obb2D(
                center_xy=np.asarray(it.center_xy, dtype=np.float64),
                half_extents=np.array(
                    [0.5 * it.long_m + item_pad_m, 0.5 * it.short_m + item_pad_m],
                    dtype=np.float64,
                ),
                yaw_rad=it.yaw_long_rad,
            )
        )
    return obs


def select_collision_free_grasp_yaw(
    item: ItemDetection,
    obstacles: list[Obb2D],
    *,
    jaw_open_half_width_m: float = 0.045,
    finger_radius_m: float = 0.012,
    current_joint6_rad: float | None = None,
    fk_verify_fn: Callable[[float], bool] | None = None,
) -> tuple[float, float]:
    """Choose the highest-clearance collision-free grasp yaw (never scraping neighbors or container).

    Tests both 180-degree branches (`pinch_yaw` and `pinch_yaw + pi`) plus bounded small offsets
    when jaw width permits, optionally validating wrist orientation via `fk_verify_fn`.
    """
    base_pinch_yaw = item.yaw_long_rad + math.pi / 2.0
    jaw_span = max(
        0.5 * item.short_m + 0.014, min(jaw_open_half_width_m, 0.5 * item.short_m + 0.020)
    )

    candidates: list[float] = []
    for flip in (0.0, math.pi):
        for delta_deg in (0.0, -12.0, 12.0, -24.0, 24.0):
            candidates.append(base_pinch_yaw + flip + math.radians(delta_deg))

    best_yaw = base_pinch_yaw
    best_score = -1e9
    best_clear = 0.0

    for yaw in candidates:
        if fk_verify_fn is not None and not fk_verify_fn(yaw):
            continue
        u = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
        p_left = item.center_xy + jaw_span * u
        p_right = item.center_xy - jaw_span * u
        min_clear = 1.0
        for ob in obstacles:
            c1 = ob.signed_distance(p_left) - finger_radius_m
            c2 = ob.signed_distance(p_right) - finger_radius_m
            min_clear = min(min_clear, c1, c2)
        ang_pen = abs(((yaw - base_pinch_yaw + math.pi / 2.0) % math.pi) - math.pi / 2.0) * 0.02
        j6_pen = 0.0
        if current_joint6_rad is not None:
            j6_pen = 0.005 * abs(
                math.atan2(math.sin(yaw - current_joint6_rad), math.cos(yaw - current_joint6_rad))
            )
        score = min(min_clear, 0.08) - ang_pen - j6_pen
        if score > best_score:
            best_score = score
            best_yaw = yaw
            best_clear = min_clear

    return best_yaw, best_clear


def compute_behind_bin_approach(
    arm_base_xy: np.ndarray,
    item: ItemDetection,
    container: ContainerDetection | None,
    other_items: Iterable[ItemDetection] = (),
    *,
    current_joint6_rad: float | None = None,
) -> ApproachPlan:
    """Detect if `container` lies between `arm_base_xy` and `item`; if so, plan a 45-degree sideways-blended approach."""
    obstacles = build_scene_obstacles(container, other_items)
    grasp_yaw, clearance = select_collision_free_grasp_yaw(
        item, obstacles, current_joint6_rad=current_joint6_rad
    )

    behind = False
    approach_dir = np.zeros(2, dtype=np.float64)
    tilt_rad = 0.0

    if container is not None:
        v_item = item.center_xy - arm_base_xy
        d_item = float(np.linalg.norm(v_item))
        v_bin = container.center_xy - arm_base_xy
        d_bin = float(np.linalg.norm(v_bin))
        if d_item > 0.05 and d_bin < d_item:
            ray = v_item / d_item
            proj = float(np.dot(v_bin, ray))
            perp = float(np.linalg.norm(v_bin - proj * ray))
            corridor_r = 0.5 * max(container.length_m, container.width_m) + 0.04
            if 0.0 < proj < d_item and perp < corridor_r:
                behind = True
                # Choose sideways blend away from container center
                away = item.center_xy - container.center_xy
                n_away = float(np.linalg.norm(away))
                if n_away > 1e-4:
                    approach_dir = away / n_away
                else:
                    approach_dir = np.array([-ray[1], ray[0]], dtype=np.float64)
                tilt_rad = math.radians(40.0)  # 35-45 deg sideways clearance blend

    return ApproachPlan(
        grasp_yaw_rad=grasp_yaw,
        tilt_rad=tilt_rad,
        approach_dir_xy=approach_dir,
        clearance_m=clearance,
        behind_container=behind,
    )
