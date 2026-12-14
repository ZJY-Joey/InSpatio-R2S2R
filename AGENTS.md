# AGENTS.md

## Read first

These rules apply to contributors and coding agents. Before adding, moving, renaming, deleting or reviewing files, read the [directory conventions](skills/r2s2r-directory-conventions/SKILL.md). Follow the *Do not put here*, *Rules* and *Imports* sections in every affected directory README. See [Contributing](.github/CONTRIBUTING.md) for style, checks, review and release requirements.

## Choose a workflow

Start with the [workflow index](skills/README.md) and read the relevant `SKILL.md`. Run commands from the repository root unless directed otherwise. See [architecture](docs/architecture.md) for stages, machine roles and entry points. Verify the requested module, command and files exist before describing them as available. Hardware acceptance requires an operator.

- For a printed product, give the author the ordered photos and the [brief instructions](docs/asset_reconstruction.md#write-the-printed-product-brief) before `r2s2r world reconstruct prepare`. For a rigid product, [freeze the state and dimensions](docs/asset_reconstruction.md#freeze-and-approve-the-design) before image generation. Check registered board measurements before review or correction.
- For setup, station acceptance, collection, training or serving, follow the relevant [role guide](skills/r2s2r-setup-and-deploy/SKILL.md).
- For `r2s2r piper` and `r2s2r world`, use [station calibration](skills/r2s2r-station-calibration/SKILL.md) and [world building](skills/r2s2r-world-building/SKILL.md).
- Only for a MuJoCo code-policy task, read [Code-policy forge](skills/r2s2r-code-policy-forge/SKILL.md) and both files under `rules/`. See the [task guide](docs/code_policy/README.md) and [card index](src/r2s2r/code_policy/assets/cards/INDEX.md).

## Hard rules

### Layout

1. Put every file where the directory conventions say (SKILL.md §4 and §5). If nothing fits, stop and ask.
2. Do not create, remove, rename or move directories unless you follow SKILL.md §10: update SKILL.md, `README.md`, this file (if a hard rule changes) and the affected directory READMEs in the same commit.
3. Task-specific code lives in `src/r2s2r/tasks/<task_id>/`. Engines (`real2sim`, `collect`, `train`, `serve`, `deploy`, `code_policy`) never hard-code task names.
4. Robot drivers live in `src/r2s2r/hardware/<robot>/` (device I/O shared by the stages; the ROS 2 PiPER driver is `src/r2s2r/hardware/piper/ros2/`). Deploy-only robot code (robot models, fake nodes, start-up checks) stays in `src/r2s2r/deploy/robots/`. Robot description files live in `stations/<station>/`, or are registered in `manifests/`.

### Imports

5. Layers, from bottom to top: `contracts` (1) → `datasets` (2) → `simulators`, `policies`, `hardware` (3) → `real2sim`, `collect`, `train`, `serve`, `deploy`, `code_policy` (4) → `tasks`, `eval`, `cli` (5; in that order inside layer 5). Import only from lower layers. Inside `real2sim`, from bottom to top: `importers` → `calibration` | `capture` → `assembly` → `qc` (`calibration` and `capture` do not import each other).
6. Layer-4 modules never import each other or `r2s2r.tasks`. They exchange contract objects on disk. Tasks are wired to engines only in layer 5 (`r2s2r.tasks`, `r2s2r.eval`, `r2s2r.cli`).
7. The entire `r2s2r.deploy` and `r2s2r.hardware` packages must stay free of `torch`, `r2s2r.policies`, `r2s2r.train`, `r2s2r.serve`, `r2s2r.code_policy` and `r2s2r.eval`.
8. Import heavy or optional dependencies (Isaac, MuJoCo, torch, StarVLA, robot SDKs) lazily, inside the function or module that needs them. The exception is code that runs only in Isaac Sim's Python (Isaac Lab configs and MDP terms, the experts' planners, the simulation steps of `r2s2r.collect`): it imports Isaac Lab, torch, warp or pinocchio at the top and is listed in `ISAAC_AT_IMPORT` in `tests/unit/test_imports.py`; other code imports it only inside functions.

### Data and artifacts

9. Keep datasets, weights, world packages, videos and other large binaries out of Git. Upload them to Hugging Face / ModelScope and register them in `manifests/` with revision, sha256 and license. Exceptions are tiny fixtures in `tests/fixtures/`, the technical report at `docs/InSpatio-R2S2R.pdf` (25 MiB maximum) and the exact PiPER workcell pinned by `tools/repo_checks.py` (27 MiB for its robot and 9 MiB per approved table texture). Keep product models and their textures external.
10. Never commit or upload `.pkl` files, and never unpickle data that was downloaded.
11. Never write into a downloaded dataset. StarVLA-specific files (`meta/modality.json`, `meta/stats_gr00t.json`, `meta/steps_data_index.pkl`) are generated only in a local view, by `src/r2s2r/train/starvla/`.
12. Store weights as safetensors. Services and published files never use pickle.
13. Follow the contract rules in `src/r2s2r/contracts/README.md` and SKILL.md §7: every object carries version, source and parents; each transform has one owner; observation t → action t → observation t+1 with per-frame timestamps; splits are made by whole scene, object and placement.

### Upstreams and licenses

14. Do not fork or vendor upstream frameworks (such as StarVLA or Isaac Lab). Pin upstream commits in `requirements/upstreams.yaml` (currently StarVLA) and contribute changes upstream when possible.
15. Do not reimplement ACT or π0.5. Use StarVLA's registered frameworks `ACT` and `PI05`.
16. Register every new third-party dependency, weight, dataset or asset in `third_party.yaml` with its license, version and source, then regenerate `THIRD_PARTY.md` with `python tools/repo_checks.py third-party --write-md`. CI fails on unregistered dependencies. Default configurations use only components whose licenses allow commercial use and redistribution; everything else becomes an optional plugin that users install themselves.
17. Never bundle or redistribute Isaac Sim.

### Public-repository hygiene

18. Never commit internal file paths, host names, IP addresses, account names, credentials or keys, customer material, personal information, unreleased model names or proprietary code. When unsure, leave it out and ask.

### Real-robot safety

19. Station-side protection (joint limits, speed and tracking-error limits, disconnect watchdog, e-stop and re-enable) works without the policy and without the policy server. Never weaken or bypass it, including for demos. There is no inter-arm collision or workspace guard yet: never claim or rely on one.
20. New policies go through staged release: shadow (compute only) → low-speed supervised → normal.
21. The station rejects stale, duplicate and cross-reset actions, and stops safely on timeout.

### Results

22. Every success rate states successes, attempts and test conditions (placements; in-distribution or out-of-distribution). Real-robot results go to `docs/results/`.
23. Never present expected or simulated results as real-robot results.

### CI

24. A change is done only when every CI job passes on its pull request (SKILL.md §9.5). Run the same checks before you push; if you could not run one, say which.
25. Never weaken a gate to get a green run: do not skip, delete, `xfail` or re-mark tests; do not add `# noqa`, per-file ignores or Import Linter exceptions; do not commit with `--no-verify`. Changes to `.github/workflows/`, the Import Linter, Ruff and pytest settings in `pyproject.toml` or `tools/repo_checks.py` go in their own pull request, reviewed by the integration owner.
26. When CI fails, read the failing log (`gh run view <run-id> --log-failed`), reproduce it locally, fix the cause and push again. Rerun without changes only for infrastructure failures, and say so.
27. Never report a check or a CI run as passing unless you ran it or saw it pass.

## Tests and review

Before each commit, follow [the contributor checks](.github/CONTRIBUTING.md#run-the-checks) and the directory checklist (section 11). Run `pre-commit run --all-files`, `lint-imports` and `python -m pytest -m "fast or mujoco"`. Include the full local result in each pull request. CI runs a subset of CPU tests and must pass before merging (sections 9.4–9.5). Mark tests by environment and import optional dependencies lazily. See the [worked examples](skills/r2s2r-directory-conventions/SKILL.md#13-worked-examples) for common changes.

## Language

Write documentation, code, identifiers and code comments in English. Use the [project glossary](skills/r2s2r-directory-conventions/SKILL.md#15-glossary) for consistent terminology.
