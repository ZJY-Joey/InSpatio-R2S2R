# `src/r2s2r/simulators/isaac/common/mdp/events/`

Randomization events and their building blocks: mass, center of mass and friction; placement; random streams, records and USD poses.

- **Module:** Shared, layer 3

## Purpose

The events a task picks for its event config; their ranges are in the task's randomization config.

## Put here

- Events that take entity names as arguments and fit any task, robot or scene.

## Do not put here

- Events of one robot (camera extrinsics and imaging) or one scene (appearance): their folders under `src/r2s2r/simulators/isaac/assets/`.

## Rules

- Runs only in Isaac Sim's Python (AGENTS.md rule 8): the modules that import Isaac Lab, torch or warp at the top are listed in `ISAAC_AT_IMPORT` in `tests/unit/test_imports.py`.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`; Isaac Lab, torch, warp.
- Must not import: `r2s2r.simulators.isaac.assets`, `r2s2r.simulators.isaac.base_cfg`, layers 4 and 5.

## Status

V1.0: Files: `__init__.py` (exports the public terms), `base.py` (random streams, records, USD poses), `physics.py` (mass, center of mass, friction), `placement.py` (building blocks of placement events).
