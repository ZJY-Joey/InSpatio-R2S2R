# `src/r2s2r/policies/`

Policy packages and everything needed to run them outside training.

- **Module:** Shared, layer 3

## Purpose

Training uses this code to write policy packages for the policy server and offline inference.

## Put here

- Read, write and validate policy packages: safetensors weights + JSON card.
- Dual-arm observation and action mapping; normalization.
- Offline inference entry point.
- Generic loading of external policy packages.
- [`starvla/`](starvla/README.md) defines the data configuration and policy package shared by StarVLA training and serving.
- `code_policy/`: interfaces and reusable primitives for policies written as plain Python (code-as-policy); no torch.

## Do not put here

- Model re-implementations: ACT and π0.5 come from StarVLA's registered frameworks `ACT` and `PI05`.
- Training loops → `src/r2s2r/train/`.
- Partner-specific code.

## Rules

- Weights only as safetensors; never pickle.
- The card states policy type, action semantics and chunk length, training history and license.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`.
- Must never be imported by `r2s2r.deploy.runtime`, `r2s2r.deploy.robots` or `r2s2r.deploy.ui`.
- For StarVLA, follow the [pinned environment setup](../train/starvla/README.md).

## Status

V1.0: `code_policy/` contains reusable Python policy primitives. `starvla/` defines the StarVLA data configuration and package loader. The inference server lives in [`serve/starvla.py`](../serve/starvla.py). Other files here: `__init__.py`.
