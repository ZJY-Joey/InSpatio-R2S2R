"""Render stage: replay the successful trajectories saved by the physics stage as they are and write
the three camera videos.

The replay is kinematic: every frame writes the joint positions and object poses of that row, with no
physics, so the images match the physics-stage states frame by frame.
Appearance, camera and sensor randomization are applied only here; another appearance seed gives
another set of images of the same physics trajectory.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from r2s2r.collect.experts.context import EpisodeSpec
from r2s2r.datasets import schema
from r2s2r.datasets.writer import BackgroundVideoWriter, serialize
from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp import state as robot_state
from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp import transform_rgb
from r2s2r.simulators.isaac.assets.robots.piper_dual.robot_cfg import (
    ARM_ENTITIES,
    ARM_JOINTS,
    CAMERA_PRIMS,
    GRIPPER_JOINTS,
)

from .physics import build_env, reset_episode
from .plan import assert_same_config
from .store import RunStore, write_json
from .validate import validate_episode

# Each capture triggers one RTX render when it reads the camera data (see capture).
WARMUP_RENDERS = 1  # Read once after reset to stabilize frame 0.
RENDERS_PER_FRAME = 1  # one read per frame


class Replay:
    """Write the recorded state of one frame into the simulation."""

    def __init__(self, env):
        self.env = env
        self.arms = [env.scene[name] for name in ARM_ENTITIES]
        self.joint_ids = [
            arm.find_joints([*ARM_JOINTS, *GRIPPER_JOINTS], preserve_order=True)[0]
            for arm in self.arms
        ]
        self.objects = [env.scene[entity] for entity in env.cfg.rigid_entities()]

    def set(self, joint_pos: np.ndarray, object_pose: np.ndarray) -> None:
        device = self.env.device
        q = torch.as_tensor(joint_pos, dtype=torch.float32, device=device)
        for index, (arm, ids) in enumerate(zip(self.arms, self.joint_ids, strict=False)):
            arm.write_joint_position_to_sim_index(
                position=q[None, index * 8 : index * 8 + 8], joint_ids=ids
            )
            arm.write_joint_velocity_to_sim_index(
                velocity=torch.zeros(1, 8, device=device), joint_ids=ids
            )
        for index, item in enumerate(self.objects):
            pose = torch.as_tensor(
                object_pose[index : index + 1], dtype=torch.float32, device=device
            )
            item.write_root_pose_to_sim_index(root_pose=pose)
            item.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=device))
        self.env.sim.forward()

    def readback_error(self, joint_pos: np.ndarray, object_pose: np.ndarray) -> float:
        self.env.scene.update(dt=0.0)
        errors = [np.abs(robot_state.full_joint_pos(self.env) - joint_pos).max()]
        for index, item in enumerate(self.objects):
            errors.append(
                np.abs(item.data.root_link_pose_w.torch[0].cpu().numpy() - object_pose[index]).max()
            )
        return float(max(errors))


def capture(env, renders: int) -> dict:
    """Render and read the RGB of the three cameras.

    Whatever `renders` is, one call renders once: sim.render() does not trigger the RTX render, it only
    marks that a new frame is due;
    the render happens when the camera data is read below, once per read. So `renders` must be at
    least 1 and larger values have no effect.
    """
    for _ in range(renders):
        env.sim.render()
    env.scene.update(dt=0.0)
    # Copy: on the CPU .numpy() shares memory with the sensor's buffer, which the next render overwrites.
    return {
        name: env.scene[f"camera_{name}"].data.output["rgb"][0, ..., :3].cpu().numpy().copy()
        for name in CAMERA_PRIMS
    }


def _sensor_transform(profile: dict | None):
    """The image perturbation of one camera as the transform(rgb, frame) of BackgroundVideoWriter;
    None when the camera has no recipe."""
    if not profile:
        return None
    return lambda rgb, frame: transform_rgb(rgb, profile, frame)


def replay_videos(
    env, joint_pos: np.ndarray, object_pose: np.ndarray, frames: int, folder: Path
) -> tuple[dict, float]:
    """Replay recorded joint positions and object poses frame by frame and write the three camera
    videos to folder/<camera>.mp4, applying each camera's imaging recipe as the frames are written.

    Call it after a reset with the render-stage config. Returns (image statistics per camera,
    largest replay read-back error). The render stage and closed-loop policy evaluation
    (r2s2r.eval, with --videos) both write their videos with it.
    """
    replay = Replay(env)
    replay.set(joint_pos[0], object_pose[0])
    capture(env, WARMUP_RENDERS)
    profiles = getattr(env, "sensor_profiles", {})
    fps = env.cfg.control_hz
    # One worker thread per camera: perturbation and encoding run there; the main loop writes states,
    # renders and reads images.
    writers, worst_error = {}, 0.0
    try:
        for name in CAMERA_PRIMS:
            writers[name] = BackgroundVideoWriter(
                folder / f"{schema.CAMERAS[name]}.mp4",
                fps,
                transform=_sensor_transform(profiles.get(name)),
            )
        for index in range(frames):
            replay.set(joint_pos[index], object_pose[index])
            images = capture(
                env, RENDERS_PER_FRAME
            )  # capture returns copies; the worker may keep them
            if index % 50 == 0:
                worst_error = max(
                    worst_error, replay.readback_error(joint_pos[index], object_pose[index])
                )
            for name, rgb in images.items():
                writers[name].append(rgb)
        image_stats = {
            schema.image_key(name): serialize({"s": writer.close()})["s"]
            for name, writer in writers.items()
        }
    except BaseException:
        for writer in writers.values():
            writer.discard()
        raise
    return image_stats, worst_error


def render_episode(env, store: RunStore, episode_id: str) -> dict:
    started = time.monotonic()
    folder = store.episode_dir(episode_id)
    physics = store.result(episode_id, "physics")
    spec = EpisodeSpec(**physics["spec"])  # holds the layout retry index of the successful attempt
    with np.load(folder / "physics.npz") as archive:
        joint_pos, object_pose = archive["replay_joint_pos"], archive["replay_object_pose"]
        frames = len(archive["action"])
    expected_layout = physics["attempts"][-1]["randomization"]["layout"]
    if expected_layout and "rest_face" in expected_layout[0]:
        # The list of rest faces may grow after collection; the replay keeps the face the physics stage drew.
        spec = replace(spec, variant={**spec.variant, "rest_face": expected_layout[0]["rest_face"]})
    reset_episode(env, spec, "render")
    if env.dr_report["layout"] != expected_layout:
        raise RuntimeError(
            f"{episode_id}: the layout reproduced by the render stage differs from the physics stage; the task config or code may have changed"
        )
    image_stats, worst_error = replay_videos(env, joint_pos, object_pose, frames, folder / "videos")
    fps = env.cfg.control_hz
    report = env.dr_report
    summary = {
        "episode_id": episode_id,
        "frames": frames,
        "fps": fps,
        "visual_mode": spec.variant.get("visual_mode", "clean"),
        "randomization": {key: report.get(key) for key in ("appearance", "camera", "sensor")},
        "image_stats": image_stats,
        "replay_readback_max_error": worst_error,
        "videos": {
            schema.CAMERAS[name]: f"videos/{schema.CAMERAS[name]}.mp4" for name in CAMERA_PRIMS
        },
        "wall_s": time.monotonic() - started,
    }
    write_json(folder / "render.json", summary)
    receipt = validate_episode(store, episode_id)
    write_json(folder / "receipt.json", receipt)
    return dict(summary, accepted=receipt["accepted"], errors=receipt["errors"])


def run(
    run_dir: Path,
    task_cls: type,
    shard: tuple[int, int] = (0, 1),
    limit: int | None = None,
    retry_failed: bool = False,
) -> None:
    store = RunStore(run_dir)
    plan = store.plan()
    assert_same_config(plan, task_cls)
    task_cfg = task_cls()
    todo = []
    for spec in store.shard(*shard):
        physics = store.result(spec.episode_id, "physics")
        receipt = store.result(spec.episode_id, "receipt")
        if (
            physics
            and physics["success"]
            and (receipt is None or (retry_failed and not receipt["accepted"]))
        ):
            todo.append(spec)
    todo = todo[:limit] if limit else todo
    if not todo:
        print(
            "[render] no episode to render in this shard (only physics successes without a receipt are rendered)"
        )
        return
    groups: dict[tuple, list] = {}
    for spec in todo:
        groups.setdefault(task_cfg.scene_key(spec.variant), []).append(spec)
    accepted = 0
    for specs in groups.values():
        env = build_env(task_cls, specs[0].variant, "render")
        try:
            for spec in specs:
                with store.claim(spec.episode_id, "render") as folder:
                    if folder is None:
                        continue
                    result = render_episode(env, store, spec.episode_id)
                accepted += result["accepted"]
                verdict = "accepted" if result["accepted"] else f"rejected: {result['errors']}"
                print(
                    f"[render] {spec.episode_id} {result['frames']} frames, {result['wall_s']:.1f} s, {verdict}",
                    flush=True,
                )
        finally:
            env.close()
    print(f"[render] rendered {len(todo)}, accepted {accepted}", flush=True)
