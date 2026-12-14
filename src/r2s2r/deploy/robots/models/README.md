# `src/r2s2r/deploy/robots/models/`

Robot models: what each supported robot looks like to the runtime.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Describes a robot as data and kinematics: actuator groups, cameras, observation layout, home pose, URDF and the solver that converts end-effector poses to joints. Importing this package registers every robot in `zoo/` under `ROBOT_REGISTRY`.

## Put here

- `base.py`: the `Robot` base class and the structs it holds.
- `utils.py`: visualization structs and the scene helper used by the console.
- `kinematics/`, `zoo/`.

## Do not put here

- Code that talks to hardware → `src/r2s2r/deploy/robots/<robot>/`.
- Mesh files: they are fetched next to the URDFs and are ignored by git.

## Rules

- A robot model never opens a device.
- Importing this package loads the kinematics backend; hardware drivers must not import it.

## Imports

- May import: `r2s2r.deploy.robots.registry`, `r2s2r.deploy.core` (`math`, `registry`).
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
