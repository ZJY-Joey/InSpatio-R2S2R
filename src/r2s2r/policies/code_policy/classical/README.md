# `src/r2s2r/policies/code_policy/classical/`

Classical RGB-D manipulation primitives for code policies.

- **Module:** Shared, layer 3

## Purpose

Tested building blocks, so a coding agent composes a policy instead of rewriting perception and kinematics for every task. Nothing here calls a model at run time.

## Put here

- `perception.py`: RGB-D unprojection, tilted table-plane fit, robot-point masking, container and item detection.
- `kinematics.py`: `MuJoCoArmKinematics` (FK, damped least-squares IK, wrist-branch selection, collision sweep) on the robot's own model file. `build_topdown_grasp_rotation` and `make_radial_grasp_rotation` build the tool orientation of a top-down or a forward-tilted grasp.
- `planning.py`: collision-free grasp yaw, behind-container approach.
- `placement.py`: empty-slot search inside a container, release clearance check.
- `trajectory.py`: smooth resampling, dual-arm overlap scheduling.
- `execution.py`: joint-arrival monitor, gripper gate, container-wait tracker, empty-table guard.

## Do not put here

- Robot-specific constants: read them from the task contract.
- Code that reads simulator state.

## Rules

- `kinematics.py` loads a model file for FK and IK only; it never reads the simulation's data.
- Import MuJoCo inside the function that needs it.

## Imports

- May import: `r2s2r.policies.code_policy`.
- Dependencies: numpy, scipy; MuJoCo for `kinematics.py`.

## Status

V1.0: brought over from the InSpatio sim2real policy station (v0.2.0). Other files here: `__init__.py`.
