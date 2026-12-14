# `src/r2s2r/deploy/robots/`

Robot driver interface and implementations.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Everything the station knows about a robot: its model (`models/`) and, per robot, the driver that talks to its hardware.

## Put here

- `models/`: robot models (structure, kinematics, URDF), one folder per robot in `models/zoo/`.
- `piper/` and future robots: one driver folder per robot.
- `registry.py`: `ROBOT_REGISTRY`, which every robot model registers into.
- `fake_common.py`: the simulated ZeroMQ hardware node shared by the per-robot fake nodes.

## Do not put here

- Calibration results → the robot package under `stations/`.
- Mesh files: they are fetched next to the URDFs and never committed.
- Start-up checks of a station → `src/r2s2r/deploy/station/`.

## Rules

- Drivers never decide whether an action is safe; the runtime does.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.deploy.core` (registry base class, config, math, ZeroMQ wire format).
- Must not import: `r2s2r.deploy.runtime`, `r2s2r.deploy.ui`, `r2s2r.deploy.station` (higher layers), torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: Other files here: `__init__.py`, `registry.py`, `fake_common.py`.
