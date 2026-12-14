# `src/r2s2r/deploy/runtime/app/`

The station application: main loop, commands and session state.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

The command handlers and session state behind the loop that reads observations, asks the policy for actions and publishes them, and executes every operator command from the console or the control channel.

## Put here

- `state.py`: session and runtime state.
- `command_catalog.py`, `command_access.py`: the commands and who may issue them when.
- `collection_capture.py`, `operator_control.py`, `rl.py`, `cli.py`, `handlers/`.

## Do not put here

- Console pages and HTTP handling → `src/r2s2r/deploy/ui/console/`.
- The main loop and command dispatch (`run.py`) and the ZeroMQ control channel → `src/r2s2r/deploy/station/`.
- Device access: go through `r2s2r.deploy.runtime.transport`.

## Rules

- Every command is listed in `command_catalog.py`; the console and the control channel share it.

## Imports

- May import: The rest of `r2s2r.deploy.runtime`, `r2s2r.deploy.core`, `r2s2r.deploy.robots`.
- Must not import: `r2s2r.deploy.ui`, `r2s2r.deploy.station`, torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
