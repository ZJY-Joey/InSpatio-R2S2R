# `src/r2s2r/simulators/isaac/common/mdp/`

MDP terms shared by tasks, robots and scenes: rigid-body state reads and randomization events.

- **Module:** Shared, layer 3

## Purpose

Terms that a task registers in its configs, without knowing which task, robot or scene uses them.

## Put here

- State reads (`state.py`) and the randomization events (`events/`).

## Do not put here

- Terms of one robot, scene or task (see the README one level up).

## Rules

- Runs only in Isaac Sim's Python (AGENTS.md rule 8): the modules that import Isaac Lab, torch or warp at the top are listed in `ISAAC_AT_IMPORT` in `tests/unit/test_imports.py`.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`; Isaac Lab, torch, warp.
- Must not import: `r2s2r.simulators.isaac.assets`, `r2s2r.simulators.isaac.base_cfg`, layers 4 and 5.

## Status

V1.0: Files: `__init__.py`, `state.py`, `events/`.
