# `src/r2s2r/deploy/robots/models/kinematics/`

Inverse and forward kinematics shared by all robot models.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Converts end-effector action chunks to joint chunks, frame by frame and continuous with the measured state.

## Put here

- `pyroki.py`: the PyRoki (JAX + jaxls) backend.
- `solver.py`: backend-independent orchestration over whole chunks.

## Do not put here

- Robot-specific constants → the robot's folder in `zoo/`.

## Rules

- Import `jax`, `jaxls` and `pyroki` only inside this package; robot models guard the import so that they load without them.

## Imports

- May import: `r2s2r.deploy.robots.models`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
