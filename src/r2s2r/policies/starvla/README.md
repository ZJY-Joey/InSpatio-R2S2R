# `src/r2s2r/policies/starvla/`

StarVLA policies on the dual-arm PiPER: the data configuration and the policy package.

- **Module:** Shared, layer 3

## Purpose

What both training (`r2s2r.train.starvla`) and the policy server (`r2s2r.serve.starvla`) need to agree on: how StarVLA slices the 14-value state and action of a dual-PiPER LeRobot v2.1 dataset, and what a StarVLA policy package holds.

## Put here

- `data_config.py`: the StarVLA data config `piper_dual_qpos_20hz_h30` (three cameras, q99-normalised absolute joint positions, 30-step chunks at 20 Hz) and `register()`, which adds it to StarVLA's registries in the process that trains or serves.
- `package.py`: the package layout (`card.json`, `config.yaml`, `dataset_statistics.json`, `checkpoints/model.safetensors`, and the optional `config.full.yaml` and `tokenizer.model`), the card (`r2s2r.contracts.policy.PolicyCard`, `policy_type` `starvla`), `load_package` and `request_layout`. How packages are written and served: [`src/r2s2r/train/starvla/README.md`](../../train/starvla/README.md), *Export and serve*.

## Do not put here

- Training loops, dataset views and export → `src/r2s2r/train/starvla/`.
- The server → `src/r2s2r/serve/starvla.py`.
- Copies of StarVLA code or models (AGENTS.md rules 14 and 15).

## Rules

- Import StarVLA and torch only inside functions; importing this package needs neither.
- Weights only as safetensors; `load_package` refuses a package that holds a pickle file.
- The weights' SHA-256 in the card is optional. `load_package` checks the weights against it when it is there, and loads a package without it with a warning; add it before a package is passed on or registered in `manifests/`. The weights file is often a hard link to the training checkpoint: never change it in place.
- The state and action splits match `meta/modality.json` of the existing InSpatio datasets.
- The card's `starvla` section records how the training examples were built: `image_size` (`width`, `height`) and `include_state`. `request_layout` returns them for the server, or `None` for a card written before they existed; `load_package` refuses a malformed record.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`.
- Must not import: layers 4 and 5.
- Dependencies: StarVLA at the commit pinned in `requirements/upstreams.yaml` plus our patches, imported lazily.

## Status

Offline checks with the pinned StarVLA revision cover PiPER data configuration, preprocessing, saved q99 normalization and eager server replies with a deterministic policy. The built-in training and serving recipe uses 20 Hz and 30-step chunks.
