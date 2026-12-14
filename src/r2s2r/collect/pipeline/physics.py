"""Physics stage: the expert completes the task in simulation; a success saves the trajectory for the
render stage to replay.

By default no cameras and no rendering. When the expert declares needs_cameras (or the command line
has --cameras) the scene has three cameras,
and the expert reads RGB and depth on demand with ctx.images(); only those reads render, and the
images do not enter the dataset.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from r2s2r.collect.experts.context import (
    CamerasUnavailable,
    EpisodeSpec,
    EpisodeTimeout,
    ExpertFailure,
    LayoutInfeasible,
    load_entry,
    wants_cameras,
)
from r2s2r.simulators.isaac.common.mdp import state
from r2s2r.simulators.isaac.common.mdp.events.base import seed_for

from .cameras import add_depth, expert_cameras
from .plan import assert_same_config
from .robot import load_robot_info
from .sim_context import SimContext
from .store import RunStore, write_json, write_npz


def _apply_render_settings(cfg) -> None:
    """Apply process-wide RTX renderer settings from the task config."""
    import carb

    settings = carb.settings.get_settings()
    # Isaac Lab defaults to DLSS quality (2); keep the configured value applied process-wide.
    settings.set("/rtx/post/dlss/execMode", int(cfg.render_dlss_mode))
    settings.set("/rtx/rendermode", str(cfg.render_mode))
    bounces = int(cfg.render_max_bounces)
    if cfg.render_mode == "PathTracing":
        spp = int(cfg.render_pt_spp)
        settings.set("/rtx/pathtracing/maxBounces", bounces)
        settings.set("/rtx/pathtracing/maxSpecularAndTransmissionBounces", bounces)
        settings.set("/rtx/pathtracing/spp", spp)
        settings.set("/rtx/pathtracing/totalSpp", spp)
        settings.set("/rtx/pathtracing/clampSpp", spp)
        settings.set("/rtx/pathtracing/optixDenoiser/enabled", bool(cfg.render_pt_optix_denoiser))
    elif cfg.render_mode == "RealTimePathTracing":
        settings.set("/rtx/translucency/enabled", True)
        settings.set("/rtx/reflections/enabled", True)
        settings.set("/rtx/rtpt/maxBounces", bounces)
        settings.set("/rtx/rtpt/maxSpecularAndTransmissionBounces", bounces)
        settings.set("/rtx/translucency/maxRefractionBounces", bounces)
    else:
        raise ValueError(
            f"unsupported render_mode {cfg.render_mode!r}; "
            "expected 'PathTracing' or 'RealTimePathTracing'"
        )


def build_env(task_cls: type, variant: dict, stage: str, cameras: bool | None = None):
    """Build an environment from the task and the scene-defining part of the variant.

    task_cls: the task config class, looked up in the task registry by name by the caller.
    cameras: whether the scene has the three cameras. Unset: yes in the render stage, no in the physics
    stage; pass True when an expert reads images in the physics stage.
    Physics-stage cameras output depth besides RGB; the render stage outputs RGB only, as before.
    Cameras need the simulation app started with enable_cameras.
    """
    from isaaclab.envs import ManagerBasedRLEnv

    task = task_cls.task_name
    cfg = task_cls()
    cfg.configure_scene(variant)
    # The seed of whatever is sampled while the environment is built. It depends only on the task
    # and the scene composition, not on what ran earlier in the process, so shards and resumed runs
    # build the same environment. (Per-episode values are seeded by the spec at reset.)
    cfg.seed = seed_for(task, *cfg.scene_key(variant))
    if cameras is None:
        cameras = stage == "render"
    if cameras:
        cfg.enable_cameras()
        if stage == "physics":
            add_depth(cfg)
    env = ManagerBasedRLEnv(cfg)
    if cameras:
        _apply_render_settings(cfg)
    if cameras and stage == "physics":
        # With cameras Isaac Lab drives the render app every control period. The physics stage renders
        # only when the expert reads images, so this is turned off.
        env.render_enabled = False
    return env


def reset_episode(env, spec: EpisodeSpec, stage: str) -> None:
    """Write the spec into the config and reset. A spec gets the same layout in both stages."""
    env.cfg.configure_episode(spec, stage)
    # Start from what was fixed when the environment was built (events.base.report_fixed).
    env.dr_report = dict(getattr(env, "dr_fixed", {}))
    env.reset(seed=spec.seed)
    env.dr_report["physics"] = {
        entity: state.object_physics(env, entity) for entity in env.cfg.rigid_entities()
    }


def hold(env, action: np.ndarray, seconds: float) -> None:
    """Hold an action for some seconds without recording. Lets objects settle after reset."""
    tensor = torch.as_tensor(action, dtype=torch.float32, device=env.device).unsqueeze(0)
    for _ in range(round(seconds * env.cfg.control_hz)):
        env.step(tensor)


def rollout(env, spec: EpisodeSpec, expert, stage: str = "physics") -> tuple[dict, dict]:
    """One attempt at one spec. Returns (trajectory, result).

    stage: the stage whose config the reset applies. Collection uses "physics". Closed-loop
    policy evaluation (r2s2r.eval) reads images while it executes and passes "render", so the
    appearance, camera and imaging randomization are applied as in the render stage and the
    policy sees the images the dataset holds.
    """
    started = time.monotonic()
    reset_episode(env, spec, stage)
    hold(env, load_robot_info().home_qpos, env.cfg.settle_s)
    ctx = SimContext(env, spec, cameras=expert_cameras(env))
    failure = None
    try:
        expert(ctx)
        # After the expert ends, hold the last action and settle; these rows enter the data too: the
        # success checks look at the state at rest.
        last = ctx.trajectory()["action"][-1] if ctx.steps else ctx.robot.home_qpos
        for _ in range(round(env.cfg.settle_s * env.cfg.control_hz)):
            ctx.step(last, "settle")
    except LayoutInfeasible as error:
        kind = (
            "layout_infeasible" if ctx.steps == 0 else "expert_failure"
        )  # raised after moving: counts as an ordinary failure
        failure = {"kind": kind, "reason": str(error)}
    except ExpertFailure as error:
        failure = {"kind": "expert_failure", "reason": str(error)}
    except EpisodeTimeout as error:
        failure = {"kind": "timeout", "reason": str(error)}
    except CamerasUnavailable:
        raise  # not this episode's problem: every episode would fail like this, so abort the run
    except Exception as error:  # the expert code itself failed: record it, no retry, next episode
        failure = {
            "kind": "expert_error",
            "reason": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
        print(
            f"[physics] {spec.episode_id} expert code failed:\n{failure['traceback']}", flush=True
        )
    report = ctx.success()
    result = {
        "attempt": spec.attempt,
        "success": bool(report.success and failure is None),
        "failure": failure,
        "checks": report.checks,
        "rows": ctx.steps,
        "sim_s": ctx.steps * ctx.control_dt,
        "wall_s": time.monotonic() - started,
        "randomization": env.dr_report,
        "instruction": ctx.instructions,
        "image_steps": ctx.image_steps,
    }
    return ctx.trajectory(), result


def run_episode(
    env,
    store: RunStore,
    spec: EpisodeSpec,
    expert,
    expert_entry: str,
    max_attempts: int,
    max_layout_rejections: int = 20,
) -> dict:
    """Retry with new layouts until success or the attempts are used up, then save. No retry when the
    expert code fails.

    Two counts are kept apart: execution failures (the expert moved but did not succeed, or timed out)
    up to max_attempts; layouts the expert declares infeasible before moving
    (LayoutInfeasible) up to max_layout_rejections. Every retry takes the next layout (attempt + 1).
    """
    folder = store.episode_dir(spec.episode_id)
    attempts, trajectory = [], None
    failures = rejections = 0
    attempt = 0
    while failures < max_attempts and rejections <= max_layout_rejections:
        attempt_spec = replace(spec, attempt=attempt)
        trajectory, result = rollout(env, attempt_spec, expert)
        attempts.append(result)
        attempt += 1
        kind = (result["failure"] or {}).get("kind")
        if result["success"] or kind == "expert_error":
            break
        if kind == "layout_infeasible":
            rejections += 1
        else:
            failures += 1
    final = attempts[-1]
    if final["success"]:
        write_npz(folder / "physics.npz", **trajectory)
    cfg = env.cfg
    summary = {
        "spec": {
            "episode_id": spec.episode_id,
            "task": spec.task,
            "seed": spec.seed,
            "variant": spec.variant,
            "attempt": final["attempt"],
            "config_hash": spec.config_hash,
        },
        "success": final["success"],
        "expert": expert_entry,
        "attempts": attempts,
        "objects": dict(cfg.objects),
        "containers": dict(cfg.containers),
        "replay_entities": list(cfg.rigid_entities()),
        "expert_cameras": expert_cameras(env) is not None,
        "control_hz": cfg.control_hz,
        "physics_hz": cfg.physics_hz,
        "interp_hz": cfg.interp_hz,
    }
    write_json(folder / "physics.json", summary)  # this file marks the physics stage as done
    return summary


def run(
    run_dir: Path,
    task_cls: type,
    shard: tuple[int, int] = (0, 1),
    expert_entry: str | None = None,
    max_attempts: int = 3,
    limit: int | None = None,
    retry_failed: bool = False,
    cameras: bool = False,
    max_layout_rejections: int = 20,
) -> None:
    """cameras: turn cameras on whether or not the expert declares them. Not needed when the expert
    declares needs_cameras: they are turned on automatically."""
    store = RunStore(run_dir)
    plan = store.plan()
    assert_same_config(plan, task_cls)
    todo = []
    for spec in store.shard(*shard):
        done = store.result(spec.episode_id, "physics")
        if done is None or (retry_failed and not done["success"]):
            todo.append(spec)
    todo = todo[:limit] if limit else todo
    if not todo:
        print("[physics] no episode to do in this shard")
        return
    task_cfg = task_cls()
    expert_entry = expert_entry or task_cfg.expert
    expert = load_entry(expert_entry)
    cameras = cameras or wants_cameras(expert)
    # Specs with the same scene composition share an environment; it is rebuilt when the object changes.
    groups: dict[tuple, list[EpisodeSpec]] = {}
    for spec in todo:
        groups.setdefault(task_cfg.scene_key(spec.variant), []).append(spec)
    done_count = success_count = 0
    for _key, specs in groups.items():
        env = build_env(task_cls, specs[0].variant, "physics", cameras=cameras)
        try:
            for spec in specs:
                with store.claim(spec.episode_id, "physics") as folder:
                    if folder is None:
                        continue
                    summary = run_episode(
                        env, store, spec, expert, expert_entry, max_attempts, max_layout_rejections
                    )
                done_count += 1
                success_count += summary["success"]
                last = summary["attempts"][-1]
                reason = (
                    ""
                    if summary["success"]
                    else f" reason: {(last['failure'] or {}).get('reason') or last['checks']}"
                )
                print(
                    f"[physics] {spec.episode_id} {spec.variant} -> {'success' if summary['success'] else 'failure'}"
                    f" ({len(summary['attempts'])} attempts, {last['rows']} rows){reason}",
                    flush=True,
                )
        finally:
            env.close()
    print(f"[physics] done {done_count}, successes {success_count}", flush=True)
