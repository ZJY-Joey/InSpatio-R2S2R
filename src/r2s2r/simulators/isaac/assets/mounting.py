"""Mount a robot into a scene to get the scene config used by a task:

    scene = scene_with_robot("workcell_sh", "piper_dual")(num_envs=1, env_spacing=3.0, replicate_physics=False)

Scenes and robots each have their own directory (assets/scenes/<scene>/, assets/robots/<robot>/);
their USDs do not reference each other. How the two are combined is recorded in the scene
directory's mounts.json: the mount pose and the prim pairs whose collisions are disabled after
mounting. tools/collect/build_mount.py generates the combined file from it;
this module loads the combined file and then declares the robot's entities (arms, finger force
sensors, and, in the render phase, cameras).

Prims in each environment: {ENV_REGEX_NS}/Workcell is the scene; the whole robot sits under its
Robot prim.
"""

import importlib

from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass

from r2s2r.simulators.isaac.assets.registry import get_scene

WORKCELL_PRIM = "{ENV_REGEX_NS}/Workcell"


def scene_with_robot(scene: str, robot: str):
    """Return a scene config class. scene and robot are asset names; the pair must first be
    registered in the scene's mounts.json.

    The robot directory's robot_cfg.py must provide scene_entities(mount) and camera_entities(),
    each returning "entity name -> config".
    """
    mount = get_scene(scene).mount(robot)
    robot_cfg = importlib.import_module(f"r2s2r.simulators.isaac.assets.robots.{robot}.robot_cfg")
    if not mount.usd.is_file():
        raise FileNotFoundError(
            f"Combined file {mount.usd} not found. It is part of the asset data: fetch it with "
            "tools/collect/fetch_assets.py, or check R2S2R_ASSET_ROOT"
        )

    @configclass
    class MountedSceneCfg(InteractiveSceneCfg):
        """Scene plus the mounted robot. Tasks add objects and containers on top."""

        workcell = AssetBaseCfg(
            prim_path=WORKCELL_PRIM,
            spawn=UsdFileCfg(usd_path=str(mount.usd), activate_contact_sensors=True),
        )

        def __post_init__(self):
            for name, entity in robot_cfg.scene_entities(mount).items():
                setattr(self, name, entity)

        def add_cameras(self):
            """Add the robot's cameras. Not called in the physics phase, so it does not render."""
            for name, entity in robot_cfg.camera_entities().items():
                setattr(self, name, entity)
            return self

    return MountedSceneCfg
