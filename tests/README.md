# `tests/`

Test suite.

## Purpose

Unit and end-to-end tests with small fixtures. See the [contributor checks](../.github/CONTRIBUTING.md#run-the-checks) for environment setup.

## Put here

- `conftest.py`: fails collection for any test without an environment marker.
- `unit/`, `e2e/`, `fixtures/`.

## Do not put here

- Large data: fixtures stay tiny.

## Rules

- Mark each test with its environment (`fast`, `mujoco`, `isaac`, `gpu` or `real`). Run `python -m pytest -m "fast or mujoco"` locally before each pull request and report the result.
- `unit/` mirrors the source tree: `tests/unit/<pkg>/test_<module>.py`; package-wide checks sit directly in `tests/unit/`.
- [CI](../.github/workflows/ci.yml) checks repository conventions, linting, formatting, import boundaries, StarVLA entry points and a clean station install without torch. The `cpu-regressions` job runs selected pytest modules and cases with synthetic inputs and a mock policy server.
- The golden LeRobot round trip, station stop on server disconnect and desktop quickstart commands are [planned CI checks](../skills/r2s2r-directory-conventions/SKILL.md#94-quality-gates).

## Imports

- Tests may import anything in `r2s2r`.

## Status

See [unit tests](unit/README.md) and [end-to-end tests](e2e/README.md) for coverage. `conftest.py` enforces environment markers.
