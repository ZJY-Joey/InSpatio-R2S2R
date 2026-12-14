# `src/r2s2r/simulators/isaac/common/`

MDP building blocks any Isaac Lab task can use: state reads, randomization events, and the randomization and timing configs.

- **Module:** Shared, layer 3

## Purpose

Lets tasks, robots and scenes share the same events and state reads: a task picks terms instead of writing them.

## Put here

- MDP terms and configs that do not depend on a task, a robot or a scene.

## Do not put here

- Terms of one robot or one scene → `src/r2s2r/simulators/isaac/assets/robots/<robot>/mdp/` or `src/r2s2r/simulators/isaac/assets/scenes/<scene>/mdp/`.
- Terms of one task → the task's folder.

## Rules

- Runs only in Isaac Sim's Python (AGENTS.md rule 8): the modules that import Isaac Lab, torch or warp at the top are listed in `ISAAC_AT_IMPORT` in `tests/unit/test_imports.py`.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`; Isaac Lab, torch, warp.
- Must not import: `r2s2r.simulators.isaac.assets`, `r2s2r.simulators.isaac.base_cfg`, layers 4 and 5.

## Status

V1.0: Files: `__init__.py`, `randomization_cfg.py` (the base of every randomization config), `timing.py` (control timing), `mdp/` (state reads and randomization events).
