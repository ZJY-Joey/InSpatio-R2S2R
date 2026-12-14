# `src/r2s2r/deploy/runtime/`

Station-side runtime on the robot PC.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Executes accepted actions on the station. Read the [robot safety requirements](../../../../.github/SECURITY.md#safety-boundaries-for-real-robots) before connecting hardware.

## Put here

- Synchronous or RTC asynchronous execution of action chunks.
- Action admission: reject stale, duplicate or cross-reset actions; time out to a safe stop.
- Protection: joint limits, inter-arm collision and workspace guard (not implemented yet), disconnect watchdog, e-stop and re-enable, stopping while holding an object.
- Staged release: shadow (compute only) → low-speed supervised → normal.
- Calibration capture mode: moves the robot through calibration poses and records images and joint states for `src/r2s2r/real2sim/calibration/`.
- Run logs and teleoperation recording (LeRobot v2.1 through `r2s2r.datasets`).
- `registry.py`, `config.py`, `types.py`: the registries (all but `ROBOT_REGISTRY`), config loading and shared types.
- Subpackages: `app/`, `transport/`, `strategy/`, `policy_client/`, `critic_client/`, `teleop_client/`, `recorder/`, `conversion/`, `utils/`, and the configurations in `configs/`.

## Do not put here

- Policy or model code.
- Robot drivers → `robots/`.
- The entry point and main loop (`python -m r2s2r.deploy.station.run --config <file>`) and the control channel → `src/r2s2r/deploy/station/`.
- Config loading, the registry base class, math and the ZeroMQ wire format → `src/r2s2r/deploy/core/`.

## Rules

- Report the executed step back to the server so slow inference can be told apart from execution lag.
- Known limitations today: inter-arm collision and workspace protection, staged release, the calibration capture mode and writing through `r2s2r.datasets` are not implemented. Motion bounds, holds and the stop latch of the PiPER station live in its driver (`src/r2s2r/hardware/piper/ros2/`).
- Start the runtime as a module, never as a file: its directory holds `types.py` and `config.py`, which would shadow the standard library on `sys.path`.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.deploy.core`, `r2s2r.deploy.robots` (today: `r2s2r.deploy.robots.models`, `r2s2r.deploy.robots.registry`).
- Must not import: `r2s2r.deploy.ui`, `r2s2r.deploy.station` (higher layers), torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0 adapts the [EVA-Client runtime](../../../../NOTICE). The [rules](#rules) describe the remaining limitations.
