# `src/r2s2r/simulators/isaac/assets/`

The asset registry and the robots and scenes that tasks are built from.

- **Module:** Shared, layer 3

## Purpose

Names every robot, scene, object and container a task can use, reads their data from the asset manifest, and mounts a robot into a scene.

## Put here

- `registry.py`: look-up by name; the only source of data is `$R2S2R_ASSET_ROOT/assets/asset_manifest.json`.
- `mounting.py`: one robot mounted into one scene, as a scene config for a task.
- One package per robot under `robots/`, one per scene under `scenes/`.

## Do not put here

- Asset data (USD, textures, `asset_manifest.json`) → `$R2S2R_ASSET_ROOT/assets/`, outside the repository.
- Task-specific configs → `src/r2s2r/tasks/<task_id>/`.

## Rules

- `registry.py` imports no simulator, so tests can use it without Isaac Sim.
- This directory is a code package although it is named `assets`: `tools/repo_checks.py` checks every `assets` directory that has an `__init__.py`.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators.isaac.common`; Isaac Lab, torch and warp where the module runs in Isaac Sim.
- Must not import: `r2s2r.simulators.isaac.base_cfg`, layers 4 and 5.

## Status

V1.0: Files: `__init__.py`, `registry.py`, `mounting.py`; packages `robots/`, `scenes/`. `registry.py` reads `R2S2R_ASSET_ROOT` on every call through `asset_root()` and `manifest_path()` (the manifest is cached per path); `ROOT` and `MANIFEST_PATH` are the values at import, kept for callers that import them.
