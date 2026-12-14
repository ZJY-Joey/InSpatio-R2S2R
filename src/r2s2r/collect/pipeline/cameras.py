"""Camera images for experts in the physics stage: render once and read RGB and depth of every camera.

Used only when the physics stage has cameras (see physics.build_env). The dataset videos of the render
stage come from render.capture, RGB only.
"""

from __future__ import annotations

import numpy as np

from r2s2r.collect.experts.context import CameraImage
from r2s2r.simulators.isaac.assets.robots.piper_dual.robot_cfg import CAMERA_PRIMS

DEPTH = "distance_to_image_plane"  # distance along the optical axis (not along the ray), metres
RENDERS_PER_READ = 2  # RTX renders once when the sensor data is read.


def add_depth(cfg) -> None:
    """Call before building the environment: the three cameras output depth besides RGB. Call
    cfg.enable_cameras() first."""
    for name in CAMERA_PRIMS:
        getattr(cfg.scene, f"camera_{name}").data_types = ["rgb", DEPTH]


def expert_cameras(env):
    """With three depth cameras in the environment, a function that renders and returns
    {camera: CameraImage}; otherwise None."""
    entities = [f"camera_{name}" for name in CAMERA_PRIMS]
    scene_keys = env.scene.keys()  # InteractiveScene has keys() but no __contains__
    if not all(
        entity in scene_keys and DEPTH in env.scene[entity].cfg.data_types for entity in entities
    ):
        return None
    return lambda: read_cameras(env)


def read_cameras(env, env_index: int = 0) -> dict:
    """Render the current state and return {camera: CameraImage}. Does not step the simulation."""
    for _ in range(RENDERS_PER_READ):
        env.sim.render()
    env.scene.update(dt=0.0)
    images = {}
    for name in CAMERA_PRIMS:
        output = env.scene[f"camera_{name}"].data.output
        # Copy: on the CPU .numpy() shares memory with the sensor's buffer, which the next render overwrites.
        rgb = output["rgb"][env_index, ..., :3].cpu().numpy().copy()
        depth = output[DEPTH][env_index, ..., 0].cpu().numpy().astype(np.float32, copy=True)
        images[name] = CameraImage(rgb=rgb, depth_m=depth)
    return images
