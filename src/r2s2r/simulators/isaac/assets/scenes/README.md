# `src/r2s2r/simulators/isaac/assets/scenes/`

Scene packages, one per workcell.

- **Module:** Shared, layer 3

## Purpose

Holds the Isaac Lab config and MDP terms of each scene that a robot is mounted into.

## Put here

- One sub-package per scene (`workcell_sh/`).

## Do not put here

- Robots → `../robots/`; the asset files of a scene → `$R2S2R_ASSET_ROOT/assets/scenes/`.

## Rules

- A scene package does not import a robot package.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators.isaac.common`; Isaac Lab, torch and warp where the module runs in Isaac Sim.
- Must not import: `r2s2r.simulators.isaac.base_cfg`, layers 4 and 5.

## Status

V1.0: Packages: `workcell_sh/`. Other files here: `__init__.py`.
