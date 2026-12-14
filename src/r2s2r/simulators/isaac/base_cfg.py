"""Task config skeleton: every task inherits BaseTaskCfg.

This holds only what stays the same across tasks and scenes: timing, registration of objects and
containers, the success-check format, and the few hooks called by the collection pipeline.
Scene, actions, observations, randomization events and the meaning of variants are written by each
task; for a complete example see tasks/pick_place_basket/task_cfg.py.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING

from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass
from scipy.spatial.transform import Rotation

from r2s2r.simulators.isaac.assets.registry import get_container, get_object
from r2s2r.simulators.isaac.common.randomization_cfg import DomainRandomizationCfg, EventsCfg
from r2s2r.simulators.isaac.common.timing import resolve_timing

STAGES = ("physics", "render")


def rigid_cfg(entity: str, asset) -> RigidObjectCfg:
    """A freely moving rigid body. entity is the entity name in the scene (e.g. target); asset is
    the object or container obtained from assets.registry."""
    matrix = asset.default_pose
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + entity.capitalize(),
        spawn=UsdFileCfg(usd_path=str(asset.usd)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(float(v) for v in matrix[:3, 3]),
            rot=tuple(float(v) for v in Rotation.from_matrix(matrix[:3, :3]).as_quat()),  # XYZW
        ),
    )


@configclass
class EmptyCfg:
    pass


@configclass
class SuccessCfg:
    """Task success check: func(env, **params) returns a dict whose "success" is a bool; the other
    keys are per-item details."""

    func: Callable = MISSING
    params: dict = {}


@configclass
class BaseTaskCfg(ManagerBasedRLEnvCfg):
    # -- Timing: call apply_timing() after changing these three frequencies --
    control_hz: int = 20  # rate of one data row, also the LeRobot dataset fps
    physics_hz: int = 200  # physics step rate; try 400 if grasping is unstable
    interp_hz: int = 100  # interpolation rate of joint targets within one row
    max_episode_s: float = 60.0  # timeout if the expert has not finished within this duration
    settle_s: float = (
        # TODO: why is settling needed? It also puts static frames into the collected data;
        0.5  # settle this long after reset before handing over to the expert; settle
        # again after the expert finishes before checking success
    )
    render_mode: str = "PathTracing"  # "PathTracing" (default) or "RealTimePathTracing"
    render_max_bounces: int = 8  # maxBounces & maxSpecularAndTransmissionBounces (and translucency)
    render_pt_spp: int = 4  # PathTracing spp / totalSpp / clampSpp per capture
    render_pt_optix_denoiser: bool = True
    render_dlss_mode: int = 0  # DLSS (RealTimePathTracing): 0 perf, 1 balanced, 2 quality, 3 auto

    # -- Tasks must fill in: scene, observations, actions (MISSING in base ManagerBasedRLEnvCfg) --
    #   scene = <SceneCfg>(num_envs=1, ...)  scene cfg must provide add_cameras() (render stage)
    #   observations = <ObservationsCfg>()
    #   actions = <ActionsCfg>()
    rewards = EmptyCfg()
    terminations = EmptyCfg()

    # -- Randomization: tasks replace these two with their own subclasses --
    events = EventsCfg()  # events run at reset, in field order
    dr = DomainRandomizationCfg()  # per-episode seed and enabled terms, plus the task's own ranges

    # -- Filled in by the task --
    # Scene entity -> object name in assets, e.g. {"target": "Oreo_Box"}; filled via use_object
    objects: dict = {}
    containers: dict = {}  # scene entity -> container name in assets; filled via use_container
    instruction_en: str = ""  # instruction template; fields in braces are filled by instruction()
    instruction_zh: str = ""
    dataset_split: str = "train"  # split name in LeRobot meta/info.json
    # Per-episode discrete choices: key -> tuple of allowed values. collect.plan samples uniformly
    # over their combinations.
    variation: dict = {}
    success: SuccessCfg = SuccessCfg()
    expert: str = ""  # default expert entry point, "module:function"

    def __post_init__(self):
        self.sim.device = "cpu"
        self.ui_window_class_type = None
        self.apply_timing()

    # -- Timing --

    def timing(self):
        """Step relations derived from the three frequencies; raises if not evenly divisible."""
        return resolve_timing(self.control_hz, self.physics_hz, self.interp_hz)

    def apply_timing(self):
        timing = self.timing()
        self.sim.dt = timing.physics_dt
        self.decimation = timing.decimation
        self.sim.render_interval = timing.decimation
        self.episode_length_s = self.max_episode_s
        return self

    # -- Objects and containers in the scene --

    def use_object(self, entity: str, asset_name: str):
        """Add an object to the scene, or swap an entity to another object asset. Call
        before building the env."""
        setattr(self.scene, entity, rigid_cfg(entity, get_object(asset_name)))
        self.objects[entity] = asset_name
        return self

    def use_container(self, entity: str, asset_name: str):
        """Add a container to the scene. Like an object it is a pushable rigid body; the only
        difference is its role: a container has cavity dimensions and is the target to place things
        into."""
        setattr(self.scene, entity, rigid_cfg(entity, get_container(asset_name)))
        self.containers[entity] = asset_name
        return self

    def rigid_entities(self) -> tuple:
        """Entity names of all free rigid bodies in the scene, objects first, then containers.
        Per-frame poses are recorded and replayed in this order."""
        return (*self.objects, *self.containers)

    def enable_cameras(self):
        """Called in the render stage: add cameras to the scene."""
        self.scene.add_cameras()
        return self

    # -- Hooks tasks may override --

    def scene_key(self, variant: dict) -> tuple:
        """The part of the variant that determines scene composition. If it changes, the env must be
        rebuilt (e.g. a different object)."""
        return ()

    def configure_scene(self, variant: dict):
        """Modify the scene per variant before building the env, e.g.
        self.use_object("target", variant["sku"])."""
        return self

    def instruction(self, variant: dict) -> dict:
        """Chinese and English instructions for this episode."""
        return {
            "en": self.instruction_en.format(**variant),
            "zh": self.instruction_zh.format(**variant),
        }

    def configure_episode(self, spec, stage: str):
        """Called before each episode reset: write the spec into self.dr; events read it from there
        at reset.

        The skeleton only writes the seed and retry count, and enables all terms registered in
        events. Tasks override it (calling super() first) to interpret their own variant keys and
        decide which terms are enabled for this episode in this stage.
        The same spec must yield the same placement in both the physics and render stages.
        """
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
        dr = self.dr
        dr.seed, dr.episode, dr.attempt = spec.seed, 0, spec.attempt
        dr.active_terms = self.event_names()
        return self

    def event_names(self) -> tuple:
        """Names of events registered in events (those with value None are disabled by the task)."""
        return tuple(name for name, term in vars(self.events).items() if term is not None)
