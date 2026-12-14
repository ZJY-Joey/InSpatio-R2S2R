# `docs/`

Documentation: architecture, data contracts, safety, extension guides.

## Purpose

Explains how the system works and how to extend it.

## Put here

- Architecture and module guides.
- [InSpatio-R2S2R technical report (PDF)](InSpatio-R2S2R.pdf) and its [citation metadata](../CITATION.cff). Only `docs/InSpatio-R2S2R.pdf` has a 25 MiB limit.
- Data contract reference.
- Safety guide for real-robot deployment.
- Guides for adding tasks, robots and policies; links to optional partner plugins.
- `deploy/`: guides to the station software.
- `code_policy/`: how to produce a code policy with your own coding agent (`r2s2r code-policy`).
- [Real-robot and simulation demos](demos.md).
- `assets/`: images used by the README and docs.
- `collect/`: guides for simulation data collection.
- `results/` (create on demand): real-robot evaluation records once published.

## Do not put here

- Runnable tutorials → `examples/`.
- The directory conventions → `skills/r2s2r-directory-conventions/SKILL.md`.

## Rules

- Keep the [project overview](../README.md) and its links current when moving guides or previews.

## Imports

- Not applicable: this directory holds no Python code.

## Status

V1.0: This directory holds the technical report, [architecture guide](architecture.md) and module documentation, including the [collection guides](collect/README.md).
