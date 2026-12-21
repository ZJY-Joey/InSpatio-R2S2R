# `tests/unit/`

Fast unit tests.

## Purpose

Checks that run on any CPU machine.

## Put here

- `test_imports.py`: every module imports without heavy dependencies.
- `test_upstreams.py`: `tools/upstreams.py` against local Git repositories, and the pinned upstreams with their patches.
- `deploy/test_station_purity.py`: station modules import without torch, `r2s2r.policies` or `r2s2r.serve`.
- [UR10e insertion](tasks/ur10e_insertion/README.md) checks placement, contact motion, seating and dataset metadata with synthetic inputs.
- Contract round trips.
- Safety guards: admission, limits, watchdog.
- `code_policy/`: the code-policy harness: contract, evaluation, gate, freeze, hardware worker and the PiPER transport against a fake bridge.

## Do not put here

- Tests that need Isaac, a GPU or a robot: mark them `isaac`, `gpu` or `real`.

## Rules

- Mirror the source tree: tests for `src/r2s2r/<pkg>/<module>.py` go in `tests/unit/<pkg>/test_<module>.py`; package-wide checks sit directly here.
- Mark every test `fast` or `mujoco`.

## Imports

- Tests may import anything in `r2s2r`.

## Status

The [CI workflow](../../.github/workflows/ci.yml) selects CPU regressions for repository checks, assets, evaluation records and serving. Shared synthetic LeRobot fixtures live in `conftest.py`.
