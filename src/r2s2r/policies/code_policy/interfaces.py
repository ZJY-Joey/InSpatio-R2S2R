"""Zero-privilege Sim2Real runtime interfaces shared identically by simulation and real hardware."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CameraFrame:
    """Calibrated RGB-D sensor frame in OpenCV optical convention (+X right, +Y down, +Z forward)."""

    name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    depth_m: np.ndarray  # (H, W) float32, meters, 0 or NaN for invalid pixels
    K: np.ndarray  # (3, 3) float64 camera intrinsics
    T_world_optical: np.ndarray  # (4, 4) float64 camera optical pose in world frame


class LazyCameraMap(Mapping[str, CameraFrame]):
    """Dict-compatible mapping that renders RGB-D camera frames strictly ON DEMAND.

    Backends pass `{role: render_fn}` so stepping trajectories without reading cameras performs
    ZERO offscreen renders (20x-50x faster MuJoCo episodes), while policies continue using
    `obs.cameras['front']` or `obs.get_camera('front')` seamlessly.
    """

    def __init__(self, loaders: Mapping[str, Callable[[], CameraFrame]]):
        self._loaders: dict[str, Callable[[], CameraFrame]] = dict(loaders)
        self._cache: dict[str, CameraFrame] = {}

    def __contains__(self, role: object) -> bool:
        return role in self._loaders

    def __getitem__(self, role: str) -> CameraFrame:
        if role not in self._loaders:
            raise KeyError(role)
        if role not in self._cache:
            self._cache[role] = self._loaders[role]()
        return self._cache[role]

    def get(self, role: str, default: CameraFrame | None = None) -> CameraFrame | None:
        if role not in self._loaders:
            return default
        return self[role]

    def __iter__(self) -> Iterator[str]:
        return iter(self._loaders)

    def __len__(self) -> int:
        return len(self._loaders)

    @property
    def rendered_roles(self) -> tuple[str, ...]:
        return tuple(self._cache.keys())


@dataclass
class Observation:
    """Strict zero-privilege observation passed to every policy in both simulation and hardware.

    Privileged simulation ground-truth (object poses, names, contact flags, hidden judge state)
    MUST NEVER be added to Observation.
    """

    step: int
    sim_time_s: float
    q_pos: dict[str, np.ndarray]  # per-arm joint positions (rad)
    q_vel: dict[str, np.ndarray]  # per-arm joint velocities (rad/s)
    gripper_pos: dict[str, float]  # per-arm gripper opening (m)
    cameras: Mapping[str, CameraFrame] = field(default_factory=dict)
    extra_sensors: dict[str, np.ndarray] = field(default_factory=dict)

    def get_camera(self, role: str) -> CameraFrame | None:
        """Fetch a calibrated camera frame on demand (triggers lazy rendering only when called)."""
        return self.cameras.get(role)

    def camera_roles(self) -> tuple[str, ...]:
        """List available camera roles without triggering lazy rendering."""
        return tuple(self.cameras.keys())


@dataclass
class Action:
    """Unified control command accepted by both MuJoCo TaskBackend and HardwareTransport."""

    joint_targets: dict[str, np.ndarray] = field(default_factory=dict)
    gripper_targets: dict[str, Any] = field(default_factory=dict)
    hold: bool = False
    done: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeResult:
    """Physical post-settle grading record produced by the backend's hidden judge."""

    regime: str
    split: str
    seed: int
    success: bool
    subgoals_completed: int
    subgoals_total: int
    safety_passed: bool
    safety_violations: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    steps: int = 0
    wall_time_s: float = 0.0
    mean_step_ms: float = 0.0
    p95_step_ms: float = 0.0
    max_step_ms: float = 0.0
    failure_reason: str = ""
    logs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "split": self.split,
            "seed": int(self.seed),
            "success": bool(self.success),
            "subgoals_completed": int(self.subgoals_completed),
            "subgoals_total": int(self.subgoals_total),
            "safety_passed": bool(self.safety_passed),
            "safety_violations": list(self.safety_violations),
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "steps": int(self.steps),
            "wall_time_s": round(float(self.wall_time_s), 4),
            "mean_step_ms": round(float(self.mean_step_ms), 4),
            "p95_step_ms": round(float(self.p95_step_ms), 4),
            "max_step_ms": round(float(self.max_step_ms), 4),
            "failure_reason": str(self.failure_reason),
            "logs": list(self.logs),
        }


class PolicyBase(ABC):
    """Single policy contract executed identically in simulation and on physical hardware."""

    @abstractmethod
    def reset(self, task_info: dict[str, Any]) -> None:
        """Reset internal state at the start of an episode using static non-privileged task_info."""

    @abstractmethod
    def act(self, obs: Observation) -> Action:
        """Compute next robot command strictly from calibrated sensor Observation."""

    def close(self) -> None:
        """Optional cleanup hook."""
        return None


class TaskBackend(ABC):
    """Task-specific simulation backend hidden behind the generic station protocol."""

    @abstractmethod
    def task_info(self) -> dict[str, Any]:
        """Static non-privileged task metadata (robot kinematics, camera roles, control Hz, ROI)."""

    @abstractmethod
    def list_regimes(self, split: str) -> dict[str, list[int]]:
        """Return `{regime_name: [seed, ...]}` for the requested split ('dev' or 'sealed')."""

    @abstractmethod
    def reset(self, regime: str, seed: int) -> Observation:
        """Reset simulation environment deterministically for `(regime, seed)`."""

    @abstractmethod
    def step(self, action: Action) -> tuple[Observation, bool]:
        """Apply control action (enforcing hardware velocity limits) and return `(next_obs, terminated)`."""

    @abstractmethod
    def grade(self) -> EpisodeResult:
        """Evaluate physical completion AFTER release and settle using hidden simulation ground truth."""

    def close(self) -> None:
        """Optional resource cleanup."""
        return None


class HardwareTransport(ABC):
    """Physical robot transport adapter (ROS 2 / 100 Hz HTTP bridge / vendor SDK).

    Subclasses that can execute multi-step `(N, DOF)` joint trajectories locally at high rate
    (e.g. 100 Hz linear-interpolated streaming over a remote HTTP bridge) should set
    `supports_trajectory_chunks = True` so `RealRobotWorker` automatically batches pure-motion
    policy ticks into smooth chunks.
    """

    supports_trajectory_chunks: bool = False

    @abstractmethod
    def connect(self) -> None:
        """Connect to physical robot controller and sensors (read-only until execute)."""

    @abstractmethod
    def disconnect(self) -> None:
        """Cleanly close connections."""

    @abstractmethod
    def stop_motion(self) -> None:
        """Immediately halt all robot motion (bound to SIGINT/SIGTERM)."""

    @abstractmethod
    def get_observation(self) -> Observation:
        """Read calibrated RGB-D frames and joint/gripper encoders."""

    @abstractmethod
    def send_action(self, action: Action) -> None:
        """Send velocity-capped joint & gripper targets (single step or `(N, DOF)` chunk) to physical robot."""

    @abstractmethod
    def park(self) -> None:
        """Return robot smoothly to `robot.park_rest_q_deg`."""

    def home_smooth(
        self,
        *,
        max_vel_rad_s: float | None = None,
        open_gripper_first: bool = True,
    ) -> None:
        """Optional smooth recovery homing (open grippers safely first, then cosine-ramp to park/zero).

        Subclasses for physical robots should override this to open grippers before retracting joints
        and append a brief stationary hold tail before calling `park()`. Defaults to `self.park()`.
        """
        _ = (max_vel_rad_s, open_gripper_first)
        self.park()
