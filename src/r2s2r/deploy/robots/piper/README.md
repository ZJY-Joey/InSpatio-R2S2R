# `src/r2s2r/deploy/robots/piper/`

AgileX PiPER driver.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Driver for the arms of the PiPER dual-arm reference station.

## Put here

- `fake_node.py`: a simulated PiPER hardware node for trying the runtime without a robot.
- `code_policy_bridge.py`: HTTP bridge on the robot host between the ROS 2 driver and the code-policy transport (`src/r2s2r/code_policy/transports/piper.py`). Read-only unless started with `--allow-command`. Run it as a script; it imports nothing from `r2s2r`.

## Do not put here

- Calibration data → `stations/piper_dual/`. The robot model → `src/r2s2r/deploy/robots/models/zoo/agilex_piper/`.
- The ROS 2 driver (four-arm node and camera publisher) → `src/r2s2r/hardware/piper/ros2/`; the checks `stations/piper_dual/start_station_ros2.sh` runs before it starts anything → `src/r2s2r/deploy/station/station_check.py`.

## Rules

- Import the vendor SDK lazily.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.deploy.core`, `r2s2r.deploy.robots`.
- Must not import: `r2s2r.deploy.runtime`, `r2s2r.deploy.ui`, `r2s2r.deploy.station` (higher layers), torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: Other files here: `__init__.py`, `fake_node.py`, `code_policy_bridge.py`.
