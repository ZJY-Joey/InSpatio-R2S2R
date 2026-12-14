# `src/r2s2r/deploy/robots/models/zoo/ur5e/`

Robot model: Universal Robots UR5e.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

One 6-DoF arm with a gripper. Registers the model as `ur5e` under `ROBOT_REGISTRY`.

## Put here

- `__init__.py`: the `Robot` subclass.
- `assets/`: the upstream notices and provenance of the URDF.

## Do not put here

- Driver code → `src/r2s2r/deploy/robots/`.
- Robot descriptions or mesh files in git.

## Rules

- Carried over unverified: not run on a real robot from this repository.
- The URDF's source and license are registered in `third_party.yaml`.
- Follow the [robot installation instructions](../README.md#rules) to place and check
  `assets/ur5e_description/urdf/ur5e.urdf`. Both the kinematics solver and preview use this
  description. Obtain visual meshes separately from the [upstreams](assets/ur5e_description/README.md).

## Imports

- May import: `r2s2r.deploy.robots.models`, `r2s2r.deploy.robots.registry`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
