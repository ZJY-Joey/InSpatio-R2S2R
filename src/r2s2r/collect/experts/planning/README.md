# `src/r2s2r/collect/experts/planning/`

Arm kinematics, collision checks and trajectory planning for the experts.

- **Module:** ② Simulation and data, layer 4

## Purpose

The geometry an expert plans with, outside the simulator: forward and inverse kinematics of one arm, the gripper's collision shape, collision checks of the arms, grippers and held objects against the workcell, and smooth trajectories through waypoints.

## Put here

- Kinematics, collision checks and trajectory planners that experts of any task can use.

## Do not put here

- Motion primitives that drive the simulation through `ctx` → `src/r2s2r/collect/experts/skills.py`.
- Planning for one task only → that task's `expert.py`.
- Simulation code → `src/r2s2r/simulators/isaac/`.

## Rules

- No simulator imports: experts plan without the simulator, and the collection pipeline loads an expert before it starts Isaac Sim.
- Poses are 4×4 homogeneous matrices in world coordinates, in metres (the convention of `context.py` in the parent package).

## Imports

- May import: `r2s2r.collect.experts.context`; layers 1–3: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators`, `r2s2r.policies`.
- Must not import: The rest of `r2s2r.collect.experts` (`skills`, `motion`, `adapters`), other sub-packages of `r2s2r.collect`, other stage modules and layer 5.
- Dependencies: numpy and scipy; pinocchio in `kinematics.py` and in the modules that import it (`collision.py`, `trajectory.py`). `collision.py` reads the asset manifest through `r2s2r.simulators.isaac.assets.registry` when it is imported, so set `R2S2R_ASSET_ROOT` first (`tools/collect/isaac.sh` does).

## Status

V1.0: Files: `__init__.py`, `kinematics.py` (forward and inverse kinematics of one arm with pinocchio, from the kinematic URDF in the assets), `gripper_geometry.py` (NumPy gripper, wrist camera and axisymmetric `RadialProfile` clearance checks), `gripper.py` (the gripper's collision shape and the grasp collision checks; numpy and scipy only), `collision.py` (lightweight 3D collision checks for the workcell: table, side board, backdrop, basket, the other arm, palm, wrist camera and held object), `trajectory.py` (smooth trajectories without stops: PCHIP splines, S-curve timing, Cartesian straight lines). `kinematics.py`, `collision.py` and `trajectory.py` run only in Isaac Sim's Python for now, because pinocchio is installed only in the isaacsim role: they are in `ISAAC_AT_IMPORT` in `tests/unit/test_imports.py`.
