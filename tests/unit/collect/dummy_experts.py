"""Fake experts for interface tests. They do not complete a task; they call ctx in fixed ways."""

import numpy as np

from r2s2r.collect.experts.adapters import OpenLoopPolicy, reactive
from r2s2r.collect.experts.context import ExpertContext, ExpertFailure


def wave_actions(ctx: ExpertContext, rows: int = 40) -> np.ndarray:
    """Swing joint 1 of the given arm back and forth while closing the gripper."""
    side = ctx.spec.variant.get("arm", "left")
    actions = np.tile(ctx.robot.home_qpos, (rows, 1)).astype(np.float32)
    actions[:, ctx.robot.arm_slice(side).start] = 0.3 * np.sin(np.linspace(0, 2 * np.pi, rows))
    actions[:, ctx.robot.gripper_index(side)] = np.linspace(
        ctx.robot.gripper_max_opening_m, 0.0, rows
    )
    return actions


def wave(ctx: ExpertContext) -> None:
    """Active form: calls ctx.step in its own loop."""
    for action in wave_actions(ctx):
        ctx.step(action, "wave")


def wave_reactive(ctx: ExpertContext) -> None:
    """The same actions through the reactive adapter. The record must equal wave row by row."""
    reactive(OpenLoopPolicy(wave_actions(ctx), ["wave"] * 40))(ctx)


def never_stop(ctx: ExpertContext) -> None:
    while True:
        ctx.step(ctx.robot.home_qpos, "hold")


def give_up(ctx: ExpertContext) -> None:
    ctx.step(ctx.robot.home_qpos, "hold")
    raise ExpertFailure("fake expert: failing on purpose")


def look(ctx: ExpertContext, every: int = 10, seen: list | None = None) -> None:
    """The same actions as wave, reading images every few rows. With `seen`, the images go there
    for the checks to read."""
    for index, action in enumerate(wave_actions(ctx)):
        if index % every == 0:
            images = ctx.images()
            if seen is not None:
                seen.append(images)
        ctx.step(action, "wave")


look.needs_cameras = True
