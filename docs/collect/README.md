# `docs/collect/`

Guides for expert data collection in Isaac Lab (② Simulation and data).

## Purpose

How to collect expert demonstrations on the dual-arm PiPER station with `r2s2r.collect`: setup, commands, randomization, experts, tasks and assets, the dataset it writes, maintenance and tools. Start with the [step-by-step guide](getting_started.md).

### First collection run

On a Linux host with a supported NVIDIA GPU, activate the Isaac Lab environment (reference setup: Python 3.12, Isaac Sim 6.2 and Isaac Lab 3.0). From the repository root, install the collection dependencies:

```sh
uv pip install "pydantic>=2.10,<3" "pin>=3.0" "imageio-ffmpeg>=0.5" pyarrow
uv pip install --no-deps -e .
```

- Set `ISAACLAB_SH` to the executable `isaaclab.sh`. Run `export OMNI_KIT_ACCEPT_EULA=YES` only after reviewing and accepting the [NVIDIA Omniverse license](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/NVIDIA_Omniverse_License_Agreement.html).
- Set `R2S2R_ASSET_ROOT` to the directory containing `assets/asset_manifest.json` and the files it lists. For the bundled PiPER workcell and public objects, follow the [basket expert guide](../../manifests/README.md#run-the-basket-expert-in-isaac-sim). See [environment setup](getting_started.md#environment-setup).

For objects staged from Hugging Face or ModelScope, use `--task pick_place_basket_workspace` in the plan command. The [basket training task](../../src/r2s2r/tasks/pick_place_basket/README.md#task-configs) shown below expects the original training SKU keys. Start with unused `runs/first` and `output/first` paths. The example plans 12 episodes in total.

```sh
tools/collect/isaac.sh -m r2s2r.cli collect plan --run runs/first --task pick_place_basket_train --count 12
tools/collect/isaac.sh -m r2s2r.cli collect physics --run runs/first
tools/collect/isaac.sh -m r2s2r.cli collect render --run runs/first
tools/collect/isaac.sh -m r2s2r.cli collect finalize --run runs/first
tools/collect/isaac.sh -m r2s2r.cli dataset validate output/first
```

To resume an interrupted `physics` or `render` stage, repeat that command with the same run directory. Skip `plan` when a plan already exists. Only accepted episodes reach the LeRobot v2.1 dataset in `output/first`, so it may contain fewer than 12 episodes.

## Put here

- [Getting started](getting_started.md) covers setup, assets, the first collection run and [common issues](getting_started.md#faq).
- [Architecture](architecture.md), [collection commands](collecting.md) and [dataset format](dataset.md) describe the pipeline from planning to export.
- [Domain randomization](randomization.md), [expert policies](experts.md) and [tasks and assets](tasks_and_assets.md) explain how to customize a run.
- [Single-object pick-and-place](pick_place_basket.md) describes the basket tasks and reports simulation results.
- [Maintenance](maintenance.md) and the [tool reference](tools.md) cover validation and the scripts in `tools/collect/`.

## Do not put here

- Code or tool scripts → `src/r2s2r/collect/`, `tools/collect/`.
- Results presented as real-robot results (AGENTS.md rule 23); simulation numbers stay labelled as such.
- Keep downloaded object packages, generated workcells, renders and datasets outside the repository.

## Rules

- Commands run from the repository root through `tools/collect/isaac.sh`; the asset data lives under `R2S2R_ASSET_ROOT` (default `~/.cache/r2s2r/collect2-assets`).
- Every success rate states successes, attempts and conditions (AGENTS.md rule 22).
- Link to code by its path under `src/`; keep links relative.

## Imports

- Not applicable: this directory holds no Python code.

## Status

V1.0: the guides cover collection, dataset output and known simulation issues.
