# `src/r2s2r/code_policy/`

Code-as-policy harness: the engine a coding agent drives to develop, gate and freeze a policy.

- **Module:** ③′ Code-as-Policy (Sim2Real), layer 4

## Purpose

A user describes a task in `task_contract.yaml` (robot model, assets, cameras, acceptance criteria). Any coding agent then iterates a Python policy against the MuJoCo evaluation here until the development split and the sealed held-out split pass, and freezes a bundle that runs the same policy file on the robot. The commands are `r2s2r code-policy <command>`; the agent workflow is `skills/r2s2r-code-policy-forge/SKILL.md`.

## Put here

- `contract.py`: load and validate the task contract; SHA-256 binding against tampering.
- `asset_audit.py`: STL normal audit and MJCF load check, run before evaluation.
- `evaluate.py`: deterministic evaluation on `dev` and `sealed` regimes, single-episode diagnosis, hash-linked campaign ledger.
- `gate.py`: acceptance gate over a scorecard.
- `freeze.py`: frozen deliverable and supervised trial bundles.
- `real_worker.py`: runs a bundle on hardware (`--check-only`, `--execute`, `--home`).
- `sim_helpers.py`: fidelity helpers for task backends.
- `commands.py`: implementation of the `r2s2r code-policy` commands.
- `transports/`: hardware transports.
- `assets/`: the new-task template, the know-how cards and the PiPER site-config example.

## Do not put here

- Policy interfaces and reusable primitives → `src/r2s2r/policies/code_policy/`.
- The bridge process on the robot host → `src/r2s2r/deploy/robots/<robot>/`.
- Task-specific backends and policies: they live in the user's task directory.

## Rules

- Never change a contract's thresholds, sealed seeds or judge to raise a score; the binding and the ledger exist to detect it.
- Nothing here runs `--execute` or `--home` on its own: a person starts hardware motion, after `--check-only`.
- Import MuJoCo inside the function that needs it.

## Imports

- May import: `r2s2r.policies.code_policy`, layers 1–3.
- Must not import: `r2s2r.deploy.runtime`, `r2s2r.deploy.robots`, `r2s2r.deploy.ui`, other layer-4 modules, layer 5.
- Must never be imported by `r2s2r.deploy.runtime`, `r2s2r.deploy.robots` or `r2s2r.deploy.ui`.
- Dependencies: numpy, scipy, PyYAML; MuJoCo for evaluation.

## Status

V1.0: brought over from the InSpatio sim2real policy station (v0.2.0). Other files here: `__init__.py`.
