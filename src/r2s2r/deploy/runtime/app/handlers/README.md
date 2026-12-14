# `src/r2s2r/deploy/runtime/app/handlers/`

Command handlers of the station application.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Implements what the commands do: connect a policy, build observations, publish actions, record, drive a device adapter, run teleoperation.

## Put here

- `control.py`, `device.py`, `io.py`, `recording.py`, `teleop.py`, `imaging.py`, `space.py`, `utils.py`.

## Do not put here

- Command parsing and dispatch → `src/r2s2r/deploy/station/run.py`.

## Rules

- Handlers take the session and runtime state as arguments and keep no state of their own.

## Imports

- May import: The rest of `r2s2r.deploy.runtime`, `r2s2r.deploy.robots.models`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
