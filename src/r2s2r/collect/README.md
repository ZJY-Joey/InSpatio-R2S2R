# `src/r2s2r/collect/`

② Simulation and data: expert trajectories in simulation, written as LeRobot v2.1 datasets.

- **Module:** ② Simulation and data, layer 4

## Purpose

Generates training data in simulation from a world package and a task spec, and exports it as LeRobot v2.1.

## Put here

- `experts/`, `pipeline/`, `acceptance/`. Domain randomization lives in `r2s2r.simulators.isaac`, dataset writing and checks in `r2s2r.datasets`.

## Do not put here

- Parallel RL environments, cross-world parallel generation and performance-optimized pipelines (not part of this repository).
- Task-specific code → `src/r2s2r/tasks/<task_id>/`.

## Rules

- Labels come only from simulation. Generated appearance is used only for offline augmentation and stored separately.

## Imports

- May import: Layers 1–3: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators`, `r2s2r.policies`.
- Must not import: Other stage modules (`r2s2r.real2sim`, `r2s2r.train`, `r2s2r.deploy`) and layer 5.
- Inside `r2s2r.collect`, from lower to higher: `experts` → `pipeline` → `acceptance`; Import Linter checks it (contracts `collect-sublayers` and `experts-sublayers`).

## Status

V1.0: Sub-packages: `pipeline/` (plan, physics, render, finalize), `experts/` (the expert framework), and `acceptance/` (the live acceptance probe of a delivered world, moved from `r2s2r.real2sim.qc`). The command line is `python -m r2s2r.cli.collect` (in Isaac Sim's Python: `tools/collect/isaac.sh -m r2s2r.cli.collect ...`; guides in `docs/collect/`). Other files here: `__init__.py`.
