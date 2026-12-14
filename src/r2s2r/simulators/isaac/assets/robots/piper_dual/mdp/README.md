# `src/r2s2r/simulators/isaac/assets/robots/piper_dual/mdp/`

MDP terms of the PiPER dual-arm robot: actions, observations, state reads and two camera randomization events.

- **Module:** Shared, layer 3

## Purpose

What a task needs from the robot at every step: the 14-D joint action, the policy observation and the state an expert or a success check reads.

## Put here

- `actions.py` (14-D action: left arm 6 joints, left gripper opening, right arm 6 joints, right gripper opening), `observations.py`, `state.py`, `camera.py` (camera intrinsics and extrinsics perturbation), `sensor.py` (exposure, white balance, noise, blur, JPEG).

## Do not put here

- Terms any robot can use → `src/r2s2r/simulators/isaac/common/mdp/`.

## Rules

- Actions and observations use the same 14-D order.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators.isaac.common`; Isaac Lab, torch and warp where the module runs in Isaac Sim.
- Must not import: `r2s2r.simulators.isaac.base_cfg`, layers 4 and 5.

## Status

V1.0: Files: `__init__.py`, `actions.py`, `observations.py`, `state.py`, `camera.py`, `sensor.py`.
