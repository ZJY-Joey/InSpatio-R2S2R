# `src/r2s2r/collect/pipeline/`

The collection pipeline: plan, physics, render and finalize, and the run directory they share.

- **Module:** ② Simulation and data, layer 4

## Purpose

Turns a task and a count into a LeRobot dataset in stages that run, resume and shard separately: plan (a fixed list of episode specs), physics (the expert runs in simulation, without rendering), render (replays the successful trajectories with the three cameras), finalize (writes the accepted episodes as a dataset).

## Put here

- The stages, the run directory they share (`store.py`), their checks and status, and the simulation context that an expert sees.

## Do not put here

- Task definitions and the task registry → `src/r2s2r/tasks/`. The pipeline receives a task config class as an argument and never imports `r2s2r.tasks`.
- The command line → `src/r2s2r/cli/collect.py`.
- Expert building blocks → `src/r2s2r/collect/experts/`; the dataset layout, writer and checks → `src/r2s2r/datasets/`.

## Rules

- A run directory holds one plan; the task config must not change between plan and the later stages (`assert_same_config`).
- physics and render need a running Isaac Sim app; plan, finalize, status and clean do not.
- `physics.rollout(env, spec, expert, stage="physics")` resets with the given stage's config, and `render.replay_videos` writes the three camera videos of a recorded trajectory. Collection uses the defaults; `r2s2r.eval` (layer 5) runs a policy with `stage="render"` and writes its optional videos with `replay_videos`.

## Imports

- May import: Layers 1–3; inside `r2s2r.collect`: `experts`, `export`. Dataset I/O through `r2s2r.datasets` (`schema`, `writer`).
- Must not import: `r2s2r.tasks`, `r2s2r.cli`, other stage modules.
- Dependencies: Isaac Lab, torch or warp at the top of `cameras.py`, `physics.py`, `render.py` and `sim_context.py` (listed in `ISAAC_AT_IMPORT` in `tests/unit/test_imports.py`); the other modules import without a simulator.

## Status

V1.0: Files: `__init__.py`, `plan.py`, `physics.py`, `render.py`, `finalize.py`, `store.py` (the run directory), `status.py`, `clean.py`, `validate.py` (the per-episode checks of finalize), `cameras.py` (the cameras an expert can read), `robot.py` (robot information for experts), `sim_context.py` (the `ExpertContext` on Isaac Lab). The task config is supplied by the CLI. Plan snapshots omit the asset root and record the source revision. Dataset writers live in `r2s2r.datasets`.
