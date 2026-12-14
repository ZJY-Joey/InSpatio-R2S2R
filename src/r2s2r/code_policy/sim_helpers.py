"""Reusable Phase 1.5 MuJoCo Backend Helpers: realistic hardware fidelity & physically grounded judges.

Designed so ANY AI agent building `<task_dir>/backend.py` avoids classic MuJoCo traps:
  - `ActuatorFidelitySimulator` : models finite gripper open/close speed, physical encoder ceiling below command
    ceiling, and optional static joint gravity droop so real-hardware timing/droop bugs surface IN SIMULATION!
  - `inject_oblique_wall_bleed` : adds realistic oblique RGB-D front/back inner-wall depth bleed points.
  - `scale_effective_friction`  : scales both `geom_friction` and explicit `pair_friction` entries so friction
    domain randomization actually takes effect despite MuJoCo contact priority rules.
  - `is_cleanly_inside_container` : post-settle container placement judge that rejects dual-rim straddling while
    allowing items resting gently against an inner wall on the container floor.
  - `check_container_safety`    : calibrated container upright tilt (>15 deg) and excursion (>35 mm) safety check.
  - `check_end_of_episode_park` : checks whether arms returned to `park_rest_q_deg` / `startup_q_deg` with grippers open.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class HardwareFidelityConfig:
    """Optional real-hardware non-idealities simulated inside MuJoCo `dev`/`sealed` stress regimes."""

    grip_speed_m_s: float = 0.045  # Finite firmware/mechanical jaw rate (e.g. ~40-60 mm/s)
    physical_max_opening_m: float | None = (
        None  # Physical jaw stop slightly below command ceiling (e.g. 0.0876 vs 0.090)
    )
    unloaded_droop_rad: float = 0.0  # Optional static PD droop bias on pitch/wrist joints (rad)
    loaded_droop_rad: float = 0.0  # Additional droop bias when carrying payload (rad)
    droop_joint_indices: tuple[int, ...] = ()


class ActuatorFidelitySimulator:
    """Tracks realistic rate-limited gripper opening & optional steady-state joint droop in `backend.py`."""

    def __init__(self, sides: Sequence[str], config: HardwareFidelityConfig | None = None):
        self.sides = list(sides)
        self.cfg = config or HardwareFidelityConfig()
        self._grip_state: dict[str, float] = {}

    def reset(self, initial_gripper_m: dict[str, float]) -> None:
        self._grip_state = {s: float(initial_gripper_m.get(s, 0.0)) for s in self.sides}

    def step_gripper(
        self, side: str, cmd_m: float, dt: float, *, max_cmd_m: float | None = None
    ) -> float:
        """Advance physical gripper opening toward `cmd_m` at finite `grip_speed_m_s` capped at physical stop."""
        cap = self.cfg.physical_max_opening_m
        if cap is None:
            cap = float(max_cmd_m) if max_cmd_m is not None else float(cmd_m)
        target = float(np.clip(cmd_m, 0.0, cap))
        cur = self._grip_state.get(side, target)
        if self.cfg.grip_speed_m_s > 0.0 and dt > 0.0:
            max_step = self.cfg.grip_speed_m_s * dt
            nxt = cur + float(np.clip(target - cur, -max_step, max_step))
        else:
            nxt = target
        self._grip_state[side] = nxt
        return nxt

    def apply_droop_to_observed_q(
        self, q_meas: np.ndarray, *, carrying: bool = False
    ) -> np.ndarray:
        """Optionally add calibrated PD gravity-droop offset to observed joints (tests arrived() robustness)."""
        q = np.asarray(q_meas, dtype=np.float64).copy()
        bias = self.cfg.loaded_droop_rad if carrying else self.cfg.unloaded_droop_rad
        if abs(bias) <= 1e-9 or not self.cfg.droop_joint_indices:
            return q
        for idx in self.cfg.droop_joint_indices:
            if 0 <= idx < len(q):
                q[idx] += bias
        return q


def inject_oblique_wall_bleed(
    pts_world: np.ndarray,
    *,
    container_center_xy: np.ndarray,
    container_yaw_rad: float,
    container_length_m: float,
    container_width_m: float,
    container_height_m: float,
    table_z_m: float = 0.0,
    n_points_per_wall: int = 12,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Append sparse oblique stereo-camera depth bleed along BOTH front (-Y) and back (+Y) inner walls."""
    if n_points_per_wall <= 0:
        return pts_world
    gen = rng or np.random.default_rng(0)
    hx = max(0.01, 0.5 * container_length_m - 0.012)
    hy = max(0.01, 0.5 * container_width_m - 0.008)
    c, s = math.cos(container_yaw_rad), math.sin(container_yaw_rad)
    bleed: list[np.ndarray] = []
    for wall_sign in (-1.0, 1.0):
        lx = gen.uniform(-0.85 * hx, 0.85 * hx, size=n_points_per_wall)
        ly = wall_sign * gen.uniform(max(0.0, hy - 0.018), hy, size=n_points_per_wall)
        lz = table_z_m + gen.uniform(
            0.018, max(0.025, container_height_m - 0.015), size=n_points_per_wall
        )
        wx = container_center_xy[0] + c * lx - s * ly
        wy = container_center_xy[1] + s * lx + c * ly
        bleed.append(np.column_stack([wx, wy, lz]))
    bleed_pts = np.vstack(bleed)
    if pts_world.size == 0:
        return bleed_pts
    return np.vstack([pts_world, bleed_pts])


def scale_effective_friction(
    model: Any,
    geom_ids: Sequence[int],
    factor: float,
    *,
    baseline_geom_friction: np.ndarray | None = None,
    baseline_pair_friction: np.ndarray | None = None,
) -> None:
    """Scale MuJoCo friction on `geom_ids` AND any explicit `<contact><pair>` rows referencing them.

    Prevents the classic MuJoCo trap where randomizing `geom_friction` alone has zero effect because
    an explicit contact pair or higher-priority table/finger geom overrides the item's friction.
    """
    fac = max(0.05, float(factor))
    id_set = {int(g) for g in geom_ids}
    base_gf = baseline_geom_friction if baseline_geom_friction is not None else model.geom_friction
    for gid in id_set:
        if 0 <= gid < model.ngeom:
            model.geom_friction[gid, :2] = base_gf[gid, :2] * fac
    if getattr(model, "npair", 0) > 0:
        base_pf = (
            baseline_pair_friction if baseline_pair_friction is not None else model.pair_friction
        )
        for pid in range(int(model.npair)):
            g1 = int(model.pair_geom1[pid])
            g2 = int(model.pair_geom2[pid])
            if g1 in id_set or g2 in id_set:
                model.pair_friction[pid, :2] = base_pf[pid, :2] * fac


def is_cleanly_inside_container(
    *,
    item_pos_xyz: np.ndarray,
    item_bottom_z_m: float,
    container_center_xyz: np.ndarray,
    container_yaw_rad: float,
    container_length_m: float,
    container_width_m: float,
    container_height_m: float,
    wall_thickness_m: float = 0.004,
    floor_thickness_m: float = 0.004,
    rim_straddle_clearance_m: float = 0.015,
) -> tuple[bool, str]:
    """Post-settle container placement judge that rejects rim-straddling while allowing inner-wall resting."""
    c, s = math.cos(-container_yaw_rad), math.sin(-container_yaw_rad)
    dxy = np.asarray(item_pos_xyz[:2], dtype=np.float64) - np.asarray(
        container_center_xyz[:2], dtype=np.float64
    )
    lx = c * dxy[0] - s * dxy[1]
    ly = s * dxy[0] + c * dxy[1]

    inner_hx = max(0.01, 0.5 * container_length_m - wall_thickness_m)
    inner_hy = max(0.01, 0.5 * container_width_m - wall_thickness_m)
    if abs(lx) > inner_hx or abs(ly) > inner_hy:
        return False, "outside_container_xy"

    rim_z = float(container_center_xyz[2]) + float(container_height_m)
    floor_z = float(container_center_xyz[2]) + float(floor_thickness_m)
    # Reject items perched across opposing/adjacent container rims (dual-rim straddle)!
    if float(item_bottom_z_m) >= rim_z - rim_straddle_clearance_m:
        return False, "stack_or_rim_straddle"
    if float(item_bottom_z_m) < floor_z - 0.015:
        return False, "below_container_floor"
    return True, "inside_container"


def check_container_safety(
    *,
    current_pos_xyz: np.ndarray,
    expected_pos_xyz: np.ndarray,
    up_vector_world: np.ndarray,
    max_tilt_deg: float = 15.0,
    max_shift_m: float = 0.040,
) -> list[str]:
    """Physically calibrated container safety checks (ignores micro solver jitter)."""
    violations: list[str] = []
    uz = float(np.clip(up_vector_world[2], -1.0, 1.0))
    tilt_deg = math.degrees(math.acos(uz))
    if tilt_deg > max_tilt_deg:
        violations.append(f"container_tipped({tilt_deg:.1f}deg>{max_tilt_deg:.0f}deg)")
    shift_m = float(
        np.linalg.norm(np.asarray(current_pos_xyz[:2]) - np.asarray(expected_pos_xyz[:2]))
    )
    if shift_m > max_shift_m:
        violations.append(f"container_excursion({shift_m * 1000:.0f}mm>{max_shift_m * 1000:.0f}mm)")
    return violations


def check_end_of_episode_park(
    *,
    q_pos: dict[str, np.ndarray],
    gripper_pos: dict[str, float],
    contract: dict[str, Any],
    max_joint_err_deg: float = 6.0,
    min_open_ratio: float = 0.85,
) -> tuple[bool, list[str]]:
    """Verify arms returned to `park_rest_q_deg` / `startup_q_deg` and grippers reopened cleanly."""
    issues: list[str] = []
    robot = contract.get("robot", {})
    park_deg = np.asarray(robot.get("park_rest_q_deg", []), dtype=np.float64)
    start_deg = np.asarray(robot.get("startup_q_deg", park_deg), dtype=np.float64)
    for side, q in sorted(q_pos.items()):
        q_deg = np.degrees(np.asarray(q, dtype=np.float64))
        if len(park_deg) == len(q_deg) and len(q_deg) > 0:
            err = min(
                float(np.max(np.abs(q_deg - park_deg))), float(np.max(np.abs(q_deg - start_deg)))
            )
            if err > max_joint_err_deg:
                issues.append(f"arm_not_parked:{side}({err:.1f}deg>{max_joint_err_deg:.1f}deg)")
    grip_max = float((robot.get("gripper") or {}).get("max_opening_m", 0.0))
    if grip_max > 0.0 and gripper_pos:
        min_open_m = grip_max * min_open_ratio
        for side, g in sorted(gripper_pos.items()):
            if float(g) < min_open_m:
                issues.append(
                    f"gripper_not_open:{side}({float(g) * 1000:.1f}mm<{min_open_m * 1000:.1f}mm)"
                )
    return len(issues) == 0, issues
