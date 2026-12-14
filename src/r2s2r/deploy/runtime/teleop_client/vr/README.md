# `src/r2s2r/deploy/runtime/teleop_client/vr/`

VR controller teleoperation.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Receives normalized controller frames over ZeroMQ and retargets them to end-effector targets.

## Put here

- `client.py`, `retarget.py`.

## Do not put here

- The process that reads the headset: it is not part of this repository yet.

## Rules

- Frames are validated by session and sequence; stale frames are dropped.

## Imports

- May import: `r2s2r.deploy.runtime.teleop_client`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
