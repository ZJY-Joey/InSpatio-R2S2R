# `src/r2s2r/simulators/isaac/assets/robots/`

Robot packages, one per robot model.

- **Module:** Shared, layer 3

## Purpose

Holds the Isaac Lab config and MDP terms of each robot that tasks mount into a scene.

## Put here

- One sub-package per robot (`piper_dual/`).

## Do not put here

- Scenes → `../scenes/`; the asset files of a robot → `$R2S2R_ASSET_ROOT/assets/robots/`.

## Rules

- A robot package does not import a scene package.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators.isaac.common`; Isaac Lab, torch and warp where the module runs in Isaac Sim.
- Must not import: `r2s2r.simulators.isaac.base_cfg`, layers 4 and 5.

## Status

V1.0: Packages: `piper_dual/`. Other files here: `__init__.py`.
