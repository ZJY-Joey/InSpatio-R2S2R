# `src/r2s2r/hardware/piper/direct/`

PiPER over CAN and the station cameras, read directly without ROS.

- **Module:** Shared, layer 3

## Purpose

Moves one PiPER arm through pyAgxArm and reads the three D435 colour streams directly. Calibration capture (`r2s2r piper`) uses these drivers until it runs through the ROS 2 station node.

## Put here

- Direct PiPER and camera I/O that needs no ROS.

## Do not put here

- Anything that has to run while the ROS 2 station node holds the CAN interfaces and the cameras: the two cannot run at the same time.

## Rules

- While a run uses these drivers it holds the CAN interfaces and the cameras; `r2s2r.real2sim.capture.preflight` refuses to start when another program holds them.
- No emergency stop, reset, enable or disable call.

## Imports

- May import: `r2s2r.hardware`.
- Must not import: stage modules, torch.

## Status

V1.0: required; retired once calibration capture runs through the ROS 2 station node. Other files here: `__init__.py`, `js_arm.py` (one arm over CAN through pyAgxArm, the reference `StreamingArm`: JS streaming and MOVE J holds; no emergency stop, reset, enable or disable), `can_log.py` (independent CAN bus log with a deep receive queue), `cameras.py` (the three D435 colour streams after a cold-start warm-up, their factory intrinsics, the live-view mosaic and non-blocking frame captures as PNG files).
