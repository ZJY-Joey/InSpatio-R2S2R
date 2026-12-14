"""Robot-agnostic real-hardware execution primitives for zero-privilege manipulation policies.

Eliminates the most common Sim2Real state-machine failure modes across ANY arm (single/dual/N-arm,
5/6/7-DOF, any parallel-jaw stroke or gripless arm) using parameters derived from `task_contract.yaml`:
  - `JointArrivalMonitor` : 3-tier deadlock-proof arrival with gravity-droop tolerance & via-point blending
  - `PhysicalGripperGate` : physical encoder close-stall + preload hold, release command-snap + slow-unwind wait, park-open check
  - `BinWaitTracker`      : 2-frame debounced moving-container tracker with occlusion & total timeout exits
  - `EmptyTableGuard`     : suppresses empty-table count while retiring arm(s) occlude the scene camera
  - `payload_carry_speed` : height-aware anti-swing carry velocity scaling
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ArrivalConfig:
    """Parameters for deadlock-proof joint arrival checking (radians / seconds)."""

    exact_tol_rad: float = 0.014  # ~0.8 deg (instant pass in sim or stiff servo)
    settle_tol_rad: float = 0.021  # ~1.2 deg (fast 40 ms settle when velocity ~0)
    unloaded_droop_rad: float = 0.035  # ~2.0 deg steady-state PD droop unloaded
    loaded_droop_rad: float = 0.080  # ~4.6 deg steady-state PD droop carrying payload
    via_tol_rad: float = 0.061  # ~3.5 deg continuous via-point blending radius
    vel_tol_rad_s: float = 0.065
    stop_vel_rad_s: float = 0.025
    settle_hold_s: float = 0.04
    droop_hold_s: float = 0.10
    max_droop_wait_s: float = 0.35  # Hard anti-deadlock ceiling once inside droop band


class JointArrivalMonitor:
    """3-tier deadlock-proof joint arrival monitor tolerant to real PD servo gravity droop."""

    def __init__(self, config: ArrivalConfig | None = None):
        self.cfg = config or ArrivalConfig()
        self._settled_since: dict[str, float | None] = {}
        self._band_since: dict[str, float | None] = {}

    def reset(self, arm: str | None = None) -> None:
        if arm is None:
            self._settled_since.clear()
            self._band_since.clear()
        else:
            self._settled_since.pop(arm, None)
            self._band_since.pop(arm, None)

    def check(
        self,
        arm: str,
        q_meas: np.ndarray,
        q_goal: np.ndarray,
        q_vel: np.ndarray | None,
        now_s: float,
        *,
        loaded: bool = False,
        is_via_point: bool = False,
        tol_rad: float | None = None,
    ) -> tuple[bool, str]:
        """Return `(arrived, diagnostic_note)` for arbitrary-DOF arm `arm`."""
        q_m = np.asarray(q_meas, dtype=np.float64).reshape(-1)
        q_g = np.asarray(q_goal, dtype=np.float64).reshape(-1)
        err = float(np.max(np.abs(q_m - q_g))) if q_m.size else 0.0
        vel = float(np.max(np.abs(q_vel))) if (q_vel is not None and len(q_vel) > 0) else 0.0

        # Continuous via-point blending: pass through without braking to zero velocity.
        if is_via_point:
            via_tol = max(self.cfg.via_tol_rad, float(tol_rad) if tol_rad is not None else 0.0)
            if err <= via_tol:
                self.reset(arm)
                return True, "via_blend"
            return False, f"via(err={np.degrees(err):.1f}deg)"

        exact_tol = float(tol_rad) if tol_rad is not None else self.cfg.exact_tol_rad
        if err <= exact_tol and vel <= self.cfg.vel_tol_rad_s:
            self.reset(arm)
            return True, "exact"

        droop_band = max(
            exact_tol,
            self.cfg.loaded_droop_rad if loaded else self.cfg.unloaded_droop_rad,
        )
        if err <= droop_band:
            if self._band_since.get(arm) is None:
                self._band_since[arm] = now_s
            band_elapsed = now_s - float(self._band_since[arm])

            if vel <= self.cfg.stop_vel_rad_s:
                if self._settled_since.get(arm) is None:
                    self._settled_since[arm] = now_s
                settle_elapsed = now_s - float(self._settled_since[arm])
                req = (
                    self.cfg.settle_hold_s
                    if err <= max(exact_tol, self.cfg.settle_tol_rad)
                    else self.cfg.droop_hold_s
                )
                if settle_elapsed >= req:
                    self.reset(arm)
                    return True, "settled" if err <= self.cfg.settle_tol_rad else "droop_settled"
            else:
                self._settled_since[arm] = None

            if band_elapsed >= self.cfg.max_droop_wait_s:
                self.reset(arm)
                return True, "anti_deadlock"
        else:
            self._band_since[arm] = None
            self._settled_since[arm] = None

        return False, f"wait_arrived(err={np.degrees(err):.1f}deg,vel={vel:.2f})"


@dataclass
class GripperGateConfig:
    """Contract-derived parameters for closed-loop physical gripper close/release/park gating."""

    min_opening_m: float = 0.0
    max_opening_m: float = 0.088
    close_speed_m_s: float = 0.24
    flat_close_speed_m_s: float = 0.14
    flat_height_thresh_m: float = 0.035
    open_speed_m_s: float = 0.30
    preload_hold_s: float = 0.22
    release_settle_s: float = 0.15
    close_timeout_s: float = 2.5
    release_timeout_s: float = 4.5
    stall_delta_m: float = 0.0012
    open_tol_m: float = 0.005

    @classmethod
    def from_contract(cls, robot_cfg: dict[str, Any]) -> GripperGateConfig:
        """Build proportional tolerances directly from `task_contract.yaml -> robot` (any gripper stroke)."""
        g_cfg = robot_cfg.get("gripper") or {}
        g_min = float(g_cfg.get("min_opening_m", 0.0))
        g_max = float(g_cfg.get("max_opening_m", 0.0))
        stroke = max(0.0, g_max - g_min)
        if stroke <= 1e-5:
            return cls(min_opening_m=0.0, max_opening_m=0.0)
        return cls(
            min_opening_m=g_min,
            max_opening_m=g_max,
            stall_delta_m=max(0.0008, 0.014 * stroke),
            open_tol_m=max(0.004, 0.055 * stroke),
        )


class PhysicalGripperGate:
    """Closed-loop encoder gate for decisive clamping, complete release unwind, and open-jaw parking.

    Gracefully acts as an immediate pass-through when `max_opening_m <= 0` (gripless robots).
    """

    def __init__(self, config: GripperGateConfig):
        self.cfg = config
        self._cmd_m: dict[str, float] = {}
        self._started_s: dict[str, float] = {}
        self._stable_since: dict[str, float | None] = {}
        self._ref_meas: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        return self.cfg.max_opening_m > 1e-5

    def begin_close(self, arm: str, g_meas: float, now_s: float) -> None:
        self._cmd_m[arm] = float(np.clip(g_meas, self.cfg.min_opening_m, self.cfg.max_opening_m))
        self._started_s[arm] = now_s
        self._stable_since[arm] = None
        self._ref_meas[arm] = float(g_meas)

    def step_close(
        self,
        arm: str,
        g_meas: float,
        now_s: float,
        dt: float,
        *,
        target_m: float | None = None,
        item_height_m: float | None = None,
    ) -> tuple[float, bool, str]:
        """Ramp closing command & wait until physical encoder truly stalls on object + holds preload."""
        if not self.enabled:
            return 0.0, True, "no_gripper"
        if arm not in self._started_s:
            self.begin_close(arm, g_meas, now_s)

        goal = (
            self.cfg.min_opening_m
            if target_m is None
            else float(np.clip(target_m, self.cfg.min_opening_m, self.cfg.max_opening_m))
        )
        is_flat = item_height_m is not None and float(item_height_m) < self.cfg.flat_height_thresh_m
        speed = self.cfg.flat_close_speed_m_s if is_flat else self.cfg.close_speed_m_s
        cur_cmd = self._cmd_m.get(arm, float(g_meas))
        next_cmd = max(goal, cur_cmd - speed * dt)
        self._cmd_m[arm] = next_cmd

        # Keep `_ref_meas` pinned to the start of the candidate stall window so slow finite-rate
        # closing (e.g. 40-55 mm/s = ~1 mm/step) always accumulates > stall_delta_m and resets!
        ref = self._ref_meas.get(arm, float(g_meas))
        cmd_has_caught_up = (next_cmd <= g_meas - self.cfg.stall_delta_m) or (
            next_cmd <= goal + 1e-4
        )
        if not cmd_has_caught_up or abs(g_meas - ref) > self.cfg.stall_delta_m:
            self._ref_meas[arm] = float(g_meas)
            self._stable_since[arm] = None
        elif self._stable_since.get(arm) is None:
            self._stable_since[arm] = now_s

        elapsed = now_s - self._started_s[arm]
        held = (
            0.0 if self._stable_since.get(arm) is None else (now_s - float(self._stable_since[arm]))
        )
        if held >= self.cfg.preload_hold_s:
            return next_cmd, True, f"clamped({g_meas * 1000:.1f}mm)"
        if elapsed >= self.cfg.close_timeout_s:
            return next_cmd, True, f"close_timeout({g_meas * 1000:.1f}mm)"
        return next_cmd, False, f"closing(meas={g_meas * 1000:.1f}mm,cmd={next_cmd * 1000:.1f}mm)"

    def begin_release(self, arm: str, g_meas: float, now_s: float) -> None:
        # Snap command up to current physical opening immediately so we never waste 0.4+ s
        # ramping from preload (e.g. 5 mm) back up to the object's physical width!
        prev_cmd = self._cmd_m.get(arm, float(g_meas))
        self._cmd_m[arm] = float(
            np.clip(max(prev_cmd, float(g_meas)), self.cfg.min_opening_m, self.cfg.max_opening_m)
        )
        self._started_s[arm] = now_s
        self._stable_since[arm] = None

    def step_release(
        self,
        arm: str,
        g_meas: float,
        now_s: float,
        dt: float,
        *,
        target_open_m: float | None = None,
    ) -> tuple[float, bool, str]:
        """Snap command to measured opening & wait for physical full-open + settle before retracting."""
        if not self.enabled:
            return 0.0, True, "no_gripper"
        if arm not in self._started_s:
            self.begin_release(arm, g_meas, now_s)

        goal = (
            self.cfg.max_opening_m
            if target_open_m is None
            else float(np.clip(target_open_m, self.cfg.min_opening_m, self.cfg.max_opening_m))
        )
        cur_cmd = self._cmd_m.get(arm, float(g_meas))
        next_cmd = min(goal, cur_cmd + self.cfg.open_speed_m_s * dt)
        self._cmd_m[arm] = next_cmd

        reached = g_meas >= goal - self.cfg.open_tol_m
        if reached:
            if self._stable_since.get(arm) is None:
                self._stable_since[arm] = now_s
            if (now_s - float(self._stable_since[arm])) >= self.cfg.release_settle_s:
                return next_cmd, True, f"released({g_meas * 1000:.1f}mm)"
        else:
            self._stable_since[arm] = None

        if (now_s - self._started_s[arm]) >= self.cfg.release_timeout_s:
            return next_cmd, True, f"release_timeout({g_meas * 1000:.1f}mm)"
        return next_cmd, False, f"releasing(meas={g_meas * 1000:.1f}mm,goal={goal * 1000:.1f}mm)"

    def is_physically_open(self, g_meas: float, *, target_open_m: float | None = None) -> bool:
        """Check whether gripper has physically opened to its safe park/clear width."""
        if not self.enabled:
            return True
        goal = self.cfg.max_opening_m if target_open_m is None else float(target_open_m)
        return float(g_meas) >= goal - max(self.cfg.open_tol_m, 0.006)


class BinWaitTracker:
    """Debounced moving-container monitor with hard occlusion & total timeout exits (prevents wait_bin hangs)."""

    def __init__(
        self,
        *,
        shift_trigger_m: float = 0.028,
        confirm_frames: int = 2,
        stable_tol_m: float = 0.012,
        stable_frames: int = 2,
        occlusion_timeout_s: float = 1.0,
        total_timeout_s: float = 1.8,
    ):
        self.shift_trigger_m = float(shift_trigger_m)
        self.confirm_frames = int(confirm_frames)
        self.stable_tol_m = float(stable_tol_m)
        self.stable_frames = int(stable_frames)
        self.occlusion_timeout_s = float(occlusion_timeout_s)
        self.total_timeout_s = float(total_timeout_s)
        self._shift_streak = 0
        self._wait_started_s: float | None = None
        self._occluded_since_s: float | None = None
        self._last_xy: np.ndarray | None = None
        self._stable_streak = 0

    def reset(self) -> None:
        self._shift_streak = 0
        self._wait_started_s = None
        self._occluded_since_s = None
        self._last_xy = None
        self._stable_streak = 0

    def should_trigger_wait(
        self,
        planned_center_xy: np.ndarray,
        observed_center_xy: np.ndarray | None,
        *,
        full_walls_visible: bool = True,
        in_relay_mode: bool = False,
    ) -> bool:
        """Require `confirm_frames` consecutive unobstructed full-wall shifts > threshold before pausing."""
        if in_relay_mode or observed_center_xy is None or not full_walls_visible:
            self._shift_streak = 0
            return False
        dist = float(
            np.linalg.norm(np.asarray(observed_center_xy[:2]) - np.asarray(planned_center_xy[:2]))
        )
        if dist > self.shift_trigger_m:
            self._shift_streak += 1
            return self._shift_streak >= self.confirm_frames
        self._shift_streak = 0
        return False

    def step_wait(
        self,
        observed_center_xy: np.ndarray | None,
        now_s: float,
    ) -> tuple[bool, np.ndarray | None, str]:
        """Return `(done_waiting, settled_xy_or_None, reason)`. Never hangs under arm occlusion."""
        if self._wait_started_s is None:
            self._wait_started_s = now_s
        if observed_center_xy is None:
            if self._occluded_since_s is None:
                self._occluded_since_s = now_s
            self._stable_streak = 0
            if (now_s - self._occluded_since_s) >= self.occlusion_timeout_s:
                self.reset()
                return True, None, "wait_bin_occlusion_fallback"
        else:
            self._occluded_since_s = None
            xy = np.asarray(observed_center_xy[:2], dtype=np.float64)
            if (
                self._last_xy is not None
                and float(np.linalg.norm(xy - self._last_xy)) <= self.stable_tol_m
            ):
                self._stable_streak += 1
            else:
                self._stable_streak = 1
            self._last_xy = xy
            if self._stable_streak >= self.stable_frames:
                settled = xy.copy()
                self.reset()
                return True, settled, "wait_bin_settled"

        if (now_s - self._wait_started_s) >= self.total_timeout_s:
            settled = self._last_xy.copy() if self._last_xy is not None else None
            self.reset()
            return True, settled, "wait_bin_timeout_fallback"

        return False, None, "wait_bin_tracking"


class EmptyTableGuard:
    """Prevents premature task termination when a retiring arm temporarily occludes the overhead camera."""

    def __init__(self, confirm_frames: int = 2):
        self.confirm_frames = max(1, int(confirm_frames))
        self.empty_views = 0

    def reset(self) -> None:
        self.empty_views = 0

    def update(self, detections_count: int, *, retiring_arms_active: bool = False) -> bool:
        """Return `True` only after `confirm_frames` consecutive unobstructed empty-table observations."""
        if detections_count > 0:
            self.empty_views = 0
            return False
        if retiring_arms_active:
            # Never count camera views occluded by a returning/retiring arm!
            return False
        self.empty_views += 1
        return self.empty_views >= self.confirm_frames


def payload_carry_speed(
    base_vel_rad_s: float,
    *,
    carrying: bool = False,
    item_height_m: float = 0.0,
    near_contact: bool = False,
) -> float:
    """Compute payload-aware joint velocity cap to prevent tall-item swing & container tipping."""
    base = max(0.05, float(base_vel_rad_s))
    if near_contact:
        return min(base, max(0.20, 0.38 * base))
    if not carrying:
        return base
    if float(item_height_m) >= 0.160:
        return min(base, max(0.25, 0.55 * base))
    return min(base, max(0.30, 0.80 * base))
