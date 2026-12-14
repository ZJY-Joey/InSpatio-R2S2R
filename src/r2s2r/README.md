# `src/r2s2r/`

Root of the single installable Python package `r2s2r`.

## Purpose

Install the extras for your [machine role](../../README.md#choose-your-machine-role). Subpackages follow the five-layer dependency rule.

## Put here

- The subpackages in the [repository layout](../../skills/r2s2r-directory-conventions/SKILL.md#3-canonical-layout).
- Package metadata in `__init__.py`.

## Do not put here

- Scripts and notebooks → `examples/` or `tools/`.
- Datasets, weights, world packages → Hugging Face / ModelScope, registered in `manifests/`.

## Rules

- Layers from bottom to top: `contracts` → `datasets` → `simulators`, `policies`, `hardware` → `real2sim`, `collect`, `train`, `serve`, `deploy`, `code_policy` → `tasks`, `eval`, `cli`.
- Names: distribution `inspatio-r2s2r`, import package `r2s2r`, command `r2s2r`.
- Tasks are wired to engines only in layer 5 (`tasks`, `eval`, `cli`); engines never import `r2s2r.tasks`.

## Imports

- Each subpackage README states what it may import.

## Status

The [CLI](cli/README.md) exposes the V1.0 commands. Run `r2s2r --version` to check which version is active.
