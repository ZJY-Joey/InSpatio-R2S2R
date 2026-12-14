# `src/r2s2r/deploy/runtime/teleop_client/`

Teleoperation input sources.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Defines the contract between an input source and the application, so that every source produces the same joint or end-effector commands.

## Put here

- `base.py`: the contract.
- `vr/`: the VR implementation.

## Do not put here

- Leader-arm teleoperation of a robot: that is part of the robot's driver.

## Rules

- A client produces commands; the application decides whether they are sent.

## Imports

- May import: Nothing from `r2s2r` outside this package.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
