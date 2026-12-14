# `src/r2s2r/train/`

③ Train policies: StarVLA (imitation learning); reinforcement learning is on the roadmap.

- **Module:** ③ Train policies, layer 4

## Purpose

Trains policies on exported datasets and writes policy packages through `r2s2r.policies`.

## Put here

- `starvla/`: imitation-learning integration.
- `sharing.py`: validation for review copies of policy packages.

## Do not put here

- Model definitions (they live upstream in StarVLA).
- Policy loading for deployment → `src/r2s2r/policies/`.
- Task-specific training configs → the task's `configs/`.

## Rules

- Pin upstream commits in `requirements/`; do not fork or vendor upstreams.
- Policies trained with RL go through the same real-robot tests as any other policy.

## Imports

- May import: Layers 1–3: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators`, `r2s2r.policies`.
- Must not import: Sibling stage engines (`r2s2r.real2sim`, `r2s2r.collect`, `r2s2r.serve`, `r2s2r.deploy`, `r2s2r.code_policy`) or the task and CLI wiring.

## Status

Use the [StarVLA guide](starvla/README.md) for V1.0 training and export. [Review copies](starvla/README.md#preparing-an-export-for-external-review) are validated by `sharing.py`.
