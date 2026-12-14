# `src/r2s2r/simulators/isaac/`

Isaac Lab environment base classes and world loading.

- **Module:** Shared, layer 3

## Purpose

Common base for the Isaac environments that task folders define.

## Put here

- Base configs for manager-based Isaac Lab environments.
- World package (OpenUSD) loading.
- Shared observation and action terms.

## Do not put here

- [Task registration](../../tasks/README.md#add-a-task-or-variant) belongs in the task package. Decorate configuration classes in `task_cfg.py` with `@register_task("...")`.
- Isaac Sim itself: users install it; it is never bundled.

## Rules

- Import only inside the Isaac Sim / Isaac Lab Python.
- Inside, from lower to higher: `common` → `assets` → `base_cfg`. Import Linter checks it (`isaac-sublayers`); register new sub-packages in `pyproject.toml` before adding code.
- No Omniverse Kit extension in V1.0; runs are launched from the command line.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`.
- Dependency: Isaac Lab, installed by the user.

## Status

V1.0: Inside, from lower to higher: `common/` (MDP terms, randomization and timing configs any task can use), `assets/` (the asset registry, mounting a robot in a scene, the PiPER dual-arm robot and the workcell scene), `base_cfg.py` (the base task config). `assets/` here is a code package, not a resource directory: `tools/repo_checks.py` checks its README, `__init__.py` and names like any package, because an `assets` directory with an `__init__.py` is not treated as resources. The asset data (USD files, textures, `asset_manifest.json`) is not here: it is under `$R2S2R_ASSET_ROOT/assets/`, and `assets/robots/piper_dual/robot_cfg.py` and `assets/scenes/workcell_sh/scene_cfg.py` read that manifest when they are imported, so set `R2S2R_ASSET_ROOT` first (`tools/collect/isaac.sh` does). `registry.asset_root()` and `registry.manifest_path()` read the variable on every call; the module-level `ROOT` and `MANIFEST_PATH` are computed once at import and kept for existing importers. A missing manifest raises an error that points to `tools/collect/fetch_assets.py`. Other files here: `__init__.py`.
