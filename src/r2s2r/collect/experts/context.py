"""Every interface between an expert and the simulation.

An expert is a function run(ctx) that owns the loop: it reads the state, decides, and calls ctx.step
to advance the simulation.
This file depends only on numpy; expert code does not need, and must not import, isaaclab or pxr.
The real implementation is r2s2r.collect.pipeline.sim_context; tests may use any fake object that
satisfies ExpertContext.

Conventions
- An action is 14 absolute joint targets: [left arm 6 joints (rad), left gripper total opening (m),
  right arm 6 joints, right gripper total opening].
- Simulated time advances only in ctx.step, by control_dt each time, recording one row (the
  observation at the start of the row + the action of the row).
- Poses are 4x4 homogeneous matrices in world coordinates, metres.
- An expert that cannot go on raises ExpertFailure; one that judges the layout infeasible before
  moving raises LayoutInfeasible; past the step limit ctx.step raises EpisodeTimeout.
- Success is decided by the task definition; the expert can only query it through ctx.success().
- Camera images on demand: ctx.images() renders and returns RGB and depth of the three cameras in the
  current state, without advancing the simulation. The physics stage has no cameras by default;
  an expert that reads images sets run.needs_cameras = True on its function and the collector turns
  cameras on. Without cameras the call raises CamerasUnavailable.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

ARMS = ("left", "right")


class ExpertFailure(RuntimeError):
    """The expert judges that this episode cannot be done (for example no IK solution, nothing
    grasped). The collector records the reason and retries with another layout."""


class LayoutInfeasible(ExpertFailure):
    """The expert judges, before executing any row, that this layout cannot be done (for example
    neither arm has a feasible pick-and-place plan).

    The collector treats it as an unsuitable layout: it takes the next layout without counting an
    execution failure. Raised after actions were executed, it counts as an ordinary failure.
    """


class EpisodeTimeout(RuntimeError):
    """More steps than the limit of the task config."""


class CamerasUnavailable(RuntimeError):
    """The expert called ctx.images() but this run has no cameras. The expert did not declare
    needs_cameras; the collector aborts without retrying."""


@dataclass(frozen=True)
class EpisodeSpec:
    """The spec of one episode. Made by r2s2r.collect.pipeline.plan; collection only executes it."""

    episode_id: str
    task: str
    seed: int
    variant: dict  # discrete choices of the task, for example {"sku": "Oreo_Box", "visual_mode": "clean"}
    attempt: int = 0  # the layout retry index of this spec
    config_hash: str = ""  # hash of the task config when the specs were made

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> EpisodeSpec:
        return cls(**json.loads(text))


@dataclass(frozen=True)
class ArmInfo:
    side: str
    urdf: Path  # kinematics-only URDF whose root link is base_link
    base_pose: np.ndarray  # (4, 4) pose of base_link in the world frame
    joint_limits: np.ndarray  # (6, 2) radians
    tcp_link: str  # the link that carries the TCP
    # (3,) TCP position in the frame of tcp_link; the TCP z axis is the approach direction and its y
    # axis the gripper closing direction
    tcp_offset: np.ndarray


@dataclass(frozen=True)
class RobotInfo:
    arms: dict  # side → ArmInfo
    action_names: tuple  # names of the 14 action components
    gripper_max_opening_m: float
    home_qpos: np.ndarray  # (14,) pose after reset: all joints zero, grippers fully open
    # experts.planning.gripper.GripperGeometry: collision shape of the gripper; None without the
    # exported file
    gripper: object = None

    @staticmethod
    def arm_slice(side: str) -> slice:
        """Position of this arm's 6 joints in the 14-vector."""
        start = 0 if side == "left" else 7
        return slice(start, start + 6)

    @staticmethod
    def gripper_index(side: str) -> int:
        return 6 if side == "left" else 13


@dataclass(frozen=True)
class Obs:
    """The observation a policy can get on the real robot."""

    step: int  # rows executed
    time_s: float  # step x control_dt
    qpos: np.ndarray  # (14,) measured joint angles and gripper openings
    qvel: np.ndarray  # (14,)
    # camera name -> (H, W, 3) uint8. Always empty for now: call ctx.images() for images
    images: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CameraImage:
    """The image of one camera at one moment. It has the calibrated look without appearance or sensor
    randomization and never enters the dataset."""

    rgb: np.ndarray  # (H, W, 3) uint8
    # (H, W) float32, distance to the camera along its optical axis (metres), not along the ray;
    # pixels that saw nothing are inf
    depth_m: np.ndarray


@dataclass(frozen=True)
class ObjectState:
    asset: str  # object name in the assets
    label_zh: str
    label_en: str
    pose: np.ndarray  # (4, 4)
    bounds_m: np.ndarray  # (2, 3) bounding box in the object frame
    hull_m: np.ndarray  # (N, 3) convex hull vertices in the object frame
    mass_kg: float

    def hull_world(self) -> np.ndarray:
        return self.hull_m @ self.pose[:3, :3].T + self.pose[:3, 3]


@dataclass(frozen=True)
class ContainerState:
    asset: str
    pose: np.ndarray  # (4, 4)
    inner_half_extent_m: np.ndarray  # (2,) half widths of the cavity along the container x and y
    rim_height_m: float  # rim height above the container origin
    floor_top_m: float  # height of the floor top above the container origin


@dataclass(frozen=True)
class WorldState:
    """Privileged information: unavailable on the real robot, given only to experts, never part of
    the dataset observations."""

    objects: dict  # scene entity name (such as "target") -> ObjectState
    containers: dict  # scene entity name (such as "basket") -> ContainerState
    table_top_z_m: float
    tcp_pose: dict  # side -> (4, 4) measured TCP pose
    finger_contact_n: dict  # side -> (2,) contact force magnitude on each finger (N)


@dataclass(frozen=True)
class SuccessReport:
    success: bool
    checks: dict  # details of each check


@runtime_checkable
class ExpertContext(Protocol):
    spec: EpisodeSpec
    instruction: str  # English task instruction
    control_dt: float  # 1 / control_hz
    robot: RobotInfo

    def obs(self) -> Obs:
        """The current observation, without advancing the simulation."""

    def state(self) -> WorldState:
        """The current privileged state, without advancing the simulation."""

    def step(self, action14, phase: str = "") -> Obs:
        """Execute one row: record the current observation and this action, advance control_dt and
        return the new observation. `phase` is the phase name saved with the data."""

    def images(self) -> dict:
        """Camera images of the current state, without advancing the simulation: camera name (top,
        left_wrist, right_wrist) -> CameraImage (RGB and depth).

        Every call renders once; no call, no render cost.
        The expert must declare needs_cameras = True (see wants_cameras); without cameras this raises
        CamerasUnavailable.
        """

    def success(self) -> SuccessReport:
        """The task's own success check."""


def wants_cameras(expert) -> bool:
    """Whether an expert declares that it reads camera images.

    Declared by setting run.needs_cameras = True on the expert function; a reset/act policy sets it as
    a class attribute and the reactive adapter carries it over.
    The collector reads it before starting the simulator to decide whether the physics stage has
    cameras. Cameras slow it down even without reads, so experts that read no images do not declare it.
    """
    return bool(getattr(expert, "needs_cameras", False))


def load_entry(entry: str):
    """Resolve "module.path:function" to an expert function."""
    import importlib

    module_name, _, attribute = entry.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"an expert entry is written 'module:function', got {entry!r}")
    expert = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(expert):
        raise ValueError(f"{entry!r} is not a callable expert function")
    return expert
