# `src/r2s2r/hardware/piper/`

AgileX PiPER drivers.

- **Module:** Shared, layer 3

## Purpose

Drivers for the arms and cameras of the PiPER dual-arm reference station.

## Put here

- `ros2/`: the ROS 2 Jazzy node of the four-arm station (two leaders, two followers) and its camera publisher; the station runtime uses it, and calibration capture moves onto it.
- `direct/`: one arm over CAN through pyAgxArm and the station's RealSense cameras read directly, as calibration capture uses them today.

## Do not put here

- The station runtime and the deployment console → `src/r2s2r/deploy/`.
- Calibration tours and recordings → `src/r2s2r/real2sim/capture/`.
- Station documents and local settings → `stations/piper_dual/`.

## Rules

- Importing this package opens no device. rclpy, piper_sdk, pyAgxArm, python-can and pyrealsense2 are imported lazily.
- `ros2/` and `direct/` both hold the CAN interfaces and the cameras while they run; never run them at the same time. Both take the same CAN lock file (`_can_lock.py`) before opening a CAN interface, so the second one is refused.

## Imports

- May import: `r2s2r.hardware`.
- Must not import: stage modules, torch.

## Status

V1.0: Other files here: `__init__.py`, `_can_lock.py` (the CAN lock shared by `ros2/` and `direct/`).
