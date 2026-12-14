# `src/r2s2r/deploy/station/`

The top station-side layer: the processes the station PC starts.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Wires the robot model, the runtime and the console into the running station: the entry point and main loop, the headless ZeroMQ control channel, and the checks `stations/piper_dual/start_station_ros2.sh` runs before it starts anything.

## Put here

- `run.py`: the entry point (`python -m r2s2r.deploy.station.run --config <file>`, `main()`), the main loop (`run()`) and command dispatch.
- `control_channel.py`: the console commands over ZeroMQ, for headless use.
- `station_check.py`: the start-up checks of the ROS 2 PiPER station (`python -m r2s2r.deploy.station.station_check SESSION_CONFIG ...`): session config, collection directory and disk space, saved grid rate, the inference server and the numpy ABI of the compiled modules the station loads. They open no device.

## Do not put here

- Command handlers and session state → `src/r2s2r/deploy/runtime/app/`.
- Console pages and HTTP handling → `src/r2s2r/deploy/ui/console/`.
- The ROS 2 driver (four-arm node and camera publisher) → `src/r2s2r/hardware/piper/ros2/`.

## Rules

- Nothing in `r2s2r.deploy` imports this package; it is started as a module, never as a file.
- Layer order inside `r2s2r.deploy` (lowest first): `core` → `robots` → `runtime` → `ui` → `station`.

## Imports

- May import: `r2s2r.deploy.core`, `r2s2r.deploy.robots`, `r2s2r.deploy.runtime`, `r2s2r.deploy.ui`, `r2s2r.hardware.piper.ros2.config` (in `station_check.py`).
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`, `r2s2r.code_policy`.

## Status

V1.0: Moved from `runtime/main.py`, `runtime/app/run.py`, `runtime/app/control_channel.py` and `robots/piper/ros2/station_check.py` without behaviour changes. Other files here: `__init__.py`.
