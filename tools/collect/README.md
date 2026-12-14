# `tools/collect/`

Tools for the expert data collection in Isaac Lab, run by hand when needed.

## Purpose

Fetch and check the asset data, run code in Isaac Lab's Python, rebuild and check the scene and robot assets, review domain randomization, evaluate experts and verify datasets with the official LeRobot library. The collection itself is `python -m r2s2r.cli.collect`; the guide to these tools is [`docs/collect/tools.md`](../../docs/collect/tools.md).

## Put here

- `isaac.sh`: runs a script or module with Isaac Lab's Python from the repository root, with `src/`, the root and `.local-deps/` on `PYTHONPATH` and `R2S2R_ASSET_ROOT` defaulting to `~/.cache/r2s2r/collect2-assets`.
- [`stage_paper_objects.py`](stage_paper_objects.py) builds an isolated [expert workcell](../../manifests/README.md#run-the-basket-expert-in-isaac-sim) from verified public objects and the bundled PiPER workcell or a custom station export.
- `fetch_assets.py` and `assets.sha256`: copy the original collection bundle into `R2S2R_ASSET_ROOT` and check every file.
- `import_object_ood.py`: verify and import the held-out basket products from an authorized local release. See [Object OOD](../../src/r2s2r/eval/README.md#object-ood).
- Asset authoring: `export_kinematics.py`, `export_gripper_collision.py`, `build_mount.py`, `split_workcell.py`, `patch_workcell_lab_look.py`, `patch_workcell_gripper.py`, `patch_basket_dynamic.py`, `import_ood_textures.py` (simulation Environment OOD for `r2s2r eval`, downloads table and basket textures and imports wall images or uses a local mirror with `--from-dir`), `import_rich_textures.py` (the Poly Haven CC0 1K PBR tabletop, wall and basket textures named in `rich_textures_lock.json`, for `pick_place_basket_train_rich_dr`; downloads them or copies them from a local mirror with `--from-dir`).
- Checks: `compare_stages.py`, `compare_scene_with_upstream.py`, `verify_lerobot.py`, `dr_review/` (domain randomization review), `expert_eval/` (expert evaluation).

## Do not put here

- Library code → `src/r2s2r/` (the collection pipeline is `src/r2s2r/collect/`).
- Tests → `tests/unit/collect/`.
- Asset data, renders or datasets: they stay outside git (`runs/` and `output/` are ignored).

## Rules

- Never write the address of the private asset source into the repository.
- Tools that change asset files are idempotent and update the hashes in `asset_manifest.json`.
- Run tools that need Isaac Sim through `isaac.sh` after the [license and environment setup](../../docs/collect/getting_started.md#environment-setup). The launcher checks the caller's `OMNI_KIT_ACCEPT_EULA` setting. Import other tools here through `tools.collect.<name>`.

## Imports

- Tools may import `r2s2r`; `r2s2r` never imports tools.

## Status

V1.0: `isaac.sh` runs from the repository root. `fetch_assets.py` reads the adjacent lock file. `dr_review/` reviews domain randomization and `expert_eval/` evaluates expert collection.
