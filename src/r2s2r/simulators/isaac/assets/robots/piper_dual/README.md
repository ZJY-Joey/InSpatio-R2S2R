# `src/r2s2r/simulators/isaac/assets/robots/piper_dual/`

The PiPER dual-arm robot: two arms with grippers and wrist cameras, plus the head camera and its pole.

- **Module:** Shared, layer 3

## Purpose

The Isaac Lab articulation config of the robot in `robot.usdc` and its MDP terms.

## Put here

- `robot_cfg.py`: the articulation, cameras and their prim paths.
- `mdp/`: actions, observations, state reads and camera randomization.

## Do not put here

- The workcell around the robot → `../../scenes/workcell_sh/`.

## Rules

- `robot_cfg.py` reads the asset manifest when it is imported; set `R2S2R_ASSET_ROOT` first.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators.isaac.common`; Isaac Lab, torch and warp where the module runs in Isaac Sim.
- Must not import: `r2s2r.simulators.isaac.base_cfg`, layers 4 and 5.

## Status

V1.0: Files: `__init__.py`, `robot_cfg.py`; package `mdp/`.
