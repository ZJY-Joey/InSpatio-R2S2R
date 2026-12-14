# `src/r2s2r/collect/experts/`

Expert sampling framework.

- **Module:** ② Simulation and data, layer 4

## Purpose

Runs motion planners and scripted policies in simulation to produce expert trajectories.

## Put here

- Planner and scripted-policy interfaces.
- Rollout and success bookkeeping.

## Do not put here

- Task-specific experts → `src/r2s2r/tasks/<task_id>/expert.py`.

## Rules

- Record commanded and executed actions separately.

## Imports

- May import: Layers 1–3: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators`, `r2s2r.policies`.
- Must not import: Other stage modules (`r2s2r.real2sim`, `r2s2r.train`, `r2s2r.deploy`) and layer 5.
- Inside `r2s2r.collect`: imports no other sub-package.
- Inside this package, from lower to higher: `context.py` and `motion.py`, then `planning/`, then `skills.py` and `adapters.py`.
- Dependencies: numpy and scipy at import time; pinocchio in `planning/kinematics.py` and in the modules that import it (`planning/collision.py`, `planning/trajectory.py`, `skills.py`). No simulator: the collection pipeline loads an expert before it starts Isaac Sim (`test_expert_entry_loads_without_simulator` in `tests/unit/collect/test_offline.py` checks it).

## Status

V1.0: Files: `__init__.py`, `context.py` (every interface between an expert and the simulation: `ExpertContext`, the world state, the failures, `load_entry`), `motion.py` (joins joint-path segments into one smooth motion), `skills.py` (task-agnostic motion primitives that an expert chains), `adapters.py` (wraps policies of other forms, such as reset/act, as `run(ctx)`), `planning/` (kinematics, collision checks and trajectory planning; see its README). `skills.py` and the planners that use pinocchio run only in Isaac Sim's Python for now, because pinocchio is installed only in the isaacsim role: they are in `ISAAC_AT_IMPORT` in `tests/unit/test_imports.py`.
