# `src/r2s2r/hardware/`

Device I/O shared by the stages: arm and camera drivers of the reference station.

- **Module:** Shared, layer 3

## Purpose

Talks to the robots and cameras of a station. Stages that move a robot or read its cameras (① calibration capture, ⑤ deployment) use this package instead of importing each other.

## Put here

- `arm.py`: the arm interface `StreamingArm` and its `JointSample`.
- `sim_arm.py`: a simulated `StreamingArm` and a simulated clock for dry runs and tests.
- `<robot>/`: drivers of one robot family, for example `piper/`.

## Do not put here

- Stage logic: calibration tours and recordings (`r2s2r.real2sim.capture`), the station runtime, policy clients and recording (`r2s2r.deploy`).
- Robot descriptions, calibration results and station settings → `stations/<station>/` or `manifests/`.

## Rules

- Importing a driver opens no device; vendor SDKs are imported lazily.
- A driver does I/O. Which motion is safe is decided in one place per driver stack and never by a policy: the ROS 2 node (`piper/ros2/`) decides it for all its clients; for the direct drivers (`piper/direct/`) their caller does.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`.
- Must not import: stage modules (`r2s2r.real2sim`, `r2s2r.collect`, `r2s2r.train`, `r2s2r.deploy`), `r2s2r.tasks`, `r2s2r.cli`, torch.

## Status

V1.0: Other files here: `__init__.py`, `arm.py` (the driver interface `StreamingArm` and its `JointSample`: connect, feedback, joint limits, readiness, position control, enter/send/leave streaming, hold; no emergency stop, reset, enable or disable; the number of joints is the number of limits, matching the arm's URDF), `sim_arm.py` (simulated arm of any number of joints and a simulated clock for dry runs and tests).
