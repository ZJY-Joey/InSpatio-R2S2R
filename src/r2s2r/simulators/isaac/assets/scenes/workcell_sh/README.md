# `src/r2s2r/simulators/isaac/assets/scenes/workcell_sh/`

The reference workcell: table, left board, backdrop, two lights and the bystander camera, without the robot.

- **Module:** Shared, layer 3

## Purpose

The Isaac Lab scene config of `scene.usdc`, its appearance randomization and the contact material of its table.

## Put here

- `scene_cfg.py`: the scene, its fixed geometry and the contact material of the table.
- `mdp/`: appearance randomization and the event that binds the table's contact material.

## Do not put here

- The robot → `../../robots/piper_dual/`.

## Rules

- `scene_cfg.py` reads the asset manifest when it is imported; set `R2S2R_ASSET_ROOT` first.
- Table textures and wall images live in the asset root's `table_textures/` (with `catalog.json`), never in git. The six collection textures come with the fetched asset data; the appearance OOD table and basket textures and wall images (`wall_<room>_back`, `wall_<room>_left`) are prepared with `tools/collect/import_ood_textures.py`. The PBR textures of `pick_place_basket_train_rich_dr` (`table_textures/pbr/<name>/`) are named in `rich_textures_lock.json` and prepared with `tools/collect/import_rich_textures.py`.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators.isaac.common`; Isaac Lab, torch and warp where the module runs in Isaac Sim.
- Must not import: `r2s2r.simulators.isaac.base_cfg`, layers 4 and 5.

## Status

V1.0: Files: `__init__.py`, `scene_cfg.py`, `rich_textures_lock.json` (names, roles and categories of the Poly Haven textures of the rich visual randomization; the images are imported into the asset root); package `mdp/`. The name is the asset manifest's key for this scene.
