# `src/r2s2r/deploy/`

⑤ Deploy to real robots (Sim2Real).

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Run the robot station, communicate with inference services, and record teleoperation and policy episodes.

## Put here

- `core/` holds shared station configuration, registry, math and message encoding.
- `robots/` holds robot models and station adapters, including the PiPER code-policy bridge.
- `runtime/` holds policy clients, transports, execution, recording and conversion.
- `ui/` holds the console. `station/` owns startup and checks.

## Do not put here

- GPU inference services belong in `r2s2r.serve`; code-policy evaluation and freezing belong in `r2s2r.code_policy`.
- Station configuration templates and setup guides belong under `stations/`.

## Rules

Deadlines use the station clock. Hardware safety checks run on the station independently of the policy service.

## Imports

Station dependencies run from `core` through `robots`, `runtime`, `ui` and `station`. The entire package forbids imports of torch, policy implementations, training, serving and the code-policy harness.

## Status

V1.0 includes the station check and run commands. See the station setup guide for hardware prerequisites.
