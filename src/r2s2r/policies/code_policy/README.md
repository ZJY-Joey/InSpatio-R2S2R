# `src/r2s2r/policies/code_policy/`

Interfaces and building blocks for code-as-policy: policies written as plain Python.

- **Module:** Shared, layer 3

## Purpose

A coding agent writes a policy as a Python file against one contract (`PolicyBase`: `reset`, `act`). The same file runs in the MuJoCo evaluation of `r2s2r.code_policy` and on the robot, and it sees only calibrated sensor observations.

## Put here

- `interfaces.py`: `Observation`, `Action`, `CameraFrame`, `LazyCameraMap`, `PolicyBase`, and the two adapter interfaces a policy is run through, `TaskBackend` (simulation) and `HardwareTransport` (robot), with `EpisodeResult`.
- `audit.py`: static check that a policy file does not read privileged simulator state.
- `classical/`: reusable RGB-D perception, kinematics, planning, placement, trajectory and execution primitives.

## Do not put here

- Evaluation, gates, freezing and the hardware worker → `src/r2s2r/code_policy/`.
- Task-specific policies → the task directory that the evaluation is pointed at.
- Learned policies → the parent package (StarVLA policy packages).

## Rules

- `Observation` never carries simulator ground truth (object poses, contact flags, judge state).
- No torch. MuJoCo is imported inside the functions that need it.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`.
- Must not import: `r2s2r.simulators`, layer 4 or 5.
- Dependencies: numpy, scipy; MuJoCo only for `classical/kinematics.py`.

## Status

V1.0: brought over from the InSpatio sim2real policy station (v0.2.0). Other files here: `__init__.py`.
