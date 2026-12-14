# `src/r2s2r/deploy/core/cfg/`

Config and registry classes.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Loads `.py` configuration files with `_base_` inheritance and deep merge, and provides the `Registry` class behind the robot, transport, strategy and policy registries. A pruned copy of the MMEngine config system (see `third_party.yaml`).

## Put here

- `config.py`, `registry.py`, `_utils.py`.

## Do not put here

- The typed registry base class → `core/registry.py`; the registries themselves → `robots/registry.py` (`ROBOT_REGISTRY`) and `runtime/registry.py`.
- Configuration files → `runtime/configs/`.

## Rules

- The loader executes the config files it is given: load only files from this repository or from the station's own disk.

## Imports

- May import: Nothing from `r2s2r`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
