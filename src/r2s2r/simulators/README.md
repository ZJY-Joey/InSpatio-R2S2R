# `src/r2s2r/simulators/`

Simulator layer shared by world QC, data generation and tasks.

- **Module:** Shared, layer 3

## Purpose

Keeps simulator loading in one place, so `real2sim` (QC) and `collect` never import each other to reach a simulator.

## Put here

- `isaac/`: Isaac Lab base classes and world loading.

## Do not put here

- Task-specific environments → `src/r2s2r/tasks/<task_id>/`.
- Data generation logic → `src/r2s2r/collect/`.

## Rules

- Import simulators lazily.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`.
- Must not import: layer 4 or 5.

## Status

V1.0 uses [Isaac Lab](isaac/README.md) for collection. The [MuJoCo code-policy workflow](../code_policy/README.md) has a separate entry point.
