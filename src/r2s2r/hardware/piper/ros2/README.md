# `src/r2s2r/hardware/piper/ros2/`

Four-arm PiPER driver for ROS 2 Jazzy.

- **Module:** Shared, layer 3

## Purpose

The hardware node of the PiPER reference station. It owns the four SocketCAN buses (two leader/follower pairs) and the cameras, and makes every motion-safety decision: it accepts leader input only after FOLLOW and policy targets only after POLICY CONTROL, bounds every position batch, and holds the arms on stop. A station with only the two follower arms sets `followers_only: true` (and lists only the followers' adapters): it connects, runs POLICY CONTROL and stops, and refuses leader FOLLOW and HOME ALL. Its clients (the deploy runtime, and calibration capture with `r2s2r piper home|run --live --backend ros2`) talk to it only through ROS 2 topics and services.

## Put here

- `node.py`: ROS 2 services and telemetry. `worker.py`, `controller.py`: the process that owns the CAN buses and its state machine.
- `following.py`, `position.py`, `takeover.py`, `hold.py`, `homing.py`, `teaching.py`: the motion steps.
- `io.py`, `protocol.py`: device I/O, the wire-level simulator and frame decoding.
- `cameras.py`: the RealSense publisher. `config.py`: every setting and its default.
- `client.py`: the node's clients for other stages, over the same topics and services: `PiperRosArm`, one follower as a `r2s2r.hardware.arm.StreamingArm` (policy commands under POLICY CONTROL), and `PiperRosCameras`, the colour topics as a calibration frame source. They decide nothing about safety: the node still bounds and holds every motion.
- `four_arm.yaml`, `camera_bindings.yaml`: templates with placeholder serials. A station's own values, including the CAN adapter and camera serials, go in `four_arm.local.yaml` and `camera_bindings.local.yaml` next to them, which git ignores; the node and the camera publisher read those when they exist.

## Do not put here

- The robot model (URDF, kinematics) → `src/r2s2r/deploy/robots/models/zoo/agilex_piper/`.
- The checks the start script runs before it starts anything → `src/r2s2r/deploy/station/station_check.py` (they read the deploy runtime's configuration).
- Station documents and start scripts → `stations/piper_dual/`.

## Rules

- Importing this package opens no device. Starting the node leaves the arms disconnected until `connect` is called.
- The node, the worker and the camera publisher never import `r2s2r.deploy.robots.models` or the runtime: they stay small processes without the kinematics backend.
- Import `rclpy`, `piper_sdk`, `can` and `pyrealsense2` lazily.
- Never weaken a bound or a hold to make a policy run look better.

## Imports

- May import: `r2s2r.hardware`.
- Must not import: stage modules (`r2s2r.real2sim`, `r2s2r.deploy`, ...), torch, `r2s2r.policies`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`); verified on the PiPER reference station before it was moved into this repository.
`client.py` (calibration capture through the node) is verified against the simulated backend and on the PiPER reference station (2026-12-05: probes, staged runs and a full calibration capture of both arms).

## Environment

Ubuntu 24.04, ROS2 Jazzy, system Python 3.12:

```bash
bash stations/piper_dual/setup_ros2_env.sh --with-cameras
```

This creates `stations/piper_dual/.venv-ros2` (with system site
packages), installs InSpatio and the adapter's dependencies, and checks the ROS and
SDK imports. It does not touch CAN interfaces or start nodes.

## Run the simulation

Start the node; it remains disconnected until a service call:

```bash
source /opt/ros/jazzy/setup.bash
ROS_DOMAIN_ID=198 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST PYTHONPATH=src:. \
  stations/piper_dual/.venv-ros2/bin/python \
  -m r2s2r.hardware.piper.ros2.node --backend sim
```

In another terminal use the same domain/discovery scope:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=198
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

ros2 service call /inspatio/piper/connect std_srvs/srv/Trigger '{}'
ros2 service call /inspatio/piper/prepare std_srvs/srv/Trigger '{}'
ros2 topic echo /inspatio/piper/status std_msgs/msg/String --field data
```

`prepare` acknowledges that preparation has **started**; wait for the status phase
`ready`, then start follow:

```bash
ros2 service call /inspatio/piper/set_following std_srvs/srv/SetBool '{data: true}'
ros2 topic echo /inspatio/piper/left_follower/forwarded_target sensor_msgs/msg/JointState
```

Stop follow and disconnect:

```bash
ros2 service call /inspatio/piper/set_following std_srvs/srv/SetBool '{data: false}'
ros2 service call /inspatio/piper/disconnect std_srvs/srv/Trigger '{}'
```

The complete automated check runs actual ROS2 services and messages with the
spawned simulator in isolated localhost domain 198 and a unique namespace:

```bash
source /opt/ros/jazzy/setup.bash
stations/piper_dual/.venv-ros2/bin/python tests/unit/deploy/manual/verify_piper_ros2.py
```

It verifies disconnected startup, connect/prepare/start/stop, seven-dimensional
telemetry, target publication ending after stop, fresh authorization on restart
and disconnect. It never uses the SocketCAN backend.

## Calibration capture through the node

`r2s2r piper home|run --live --backend ros2` drives the followers through `client.py` while the
station runs (`stations/piper_dual/start_station_ros2.sh`, or the node and the camera publisher
alone); usage and its rules are in the
[station calibration skill](../../../../../skills/r2s2r-station-calibration/SKILL.md).
Two checks run it against the simulator, in an isolated localhost domain (199) with namespaces
of their own, and open no CAN, camera or GPU device:

```bash
source /opt/ros/jazzy/setup.bash
# The client against the node: one capture stop on the left arm, a stand-in camera publisher.
stations/piper_dual/.venv-ros2/bin/python tests/unit/hardware/piper/ros2/manual/verify_ros2_capture.py
# The commands an operator runs (plan, home, probe, capture tour), with synthetic board images;
# then observe and solve OUT in the calibration environment (OpenCV 4.14):
stations/piper_dual/.venv-ros2/bin/python tests/unit/hardware/piper/ros2/manual/verify_ros2_calibration.py capture OUT
python tests/unit/hardware/piper/ros2/manual/verify_ros2_calibration.py solve OUT
```

## ROS2 interface

Default namespace is `/inspatio/piper`. State/target `JointState` QoS is best-effort,
volatile, depth 10 (compatible with InSpatio's ROS2 subscriptions). Status is reliable,
transient-local, depth 1. All services use standard installed message types.

| Relative name | Type | Meaning |
|---|---|---|
| `connect` | `std_srvs/Trigger` | Spawn owner and explicitly open read-only telemetry connection |
| `prepare` | `std_srvs/Trigger` | Clear old authorization and check fresh feedback and control mode; never transmit |
| `home_all` | `std_srvs/Trigger` | Start one four-arm homing job when enabled; `/status` reports completion or failure |
| `check_home` | `std_srvs/Trigger` | Optional read-only snapshot of actual home position feedback, by role |
| `set_following` | `std_srvs/SetBool` | Authorize following when ready; false revokes the session |
| `stop` | `std_srvs/Trigger` | Revoke follow and request a frozen joint hold if following |
| `stop_motion` | `std_srvs/Trigger` | Latch the global stop and request a frozen joint hold during motion |
| `hold` | `std_srvs/Trigger` | Explicit frozen joint hold; requires healthy enabled CAN/MOVE_J, no mode/enable change |
| `disconnect` | `std_srvs/Trigger` | Stop, close sockets, release process lock and reap owner |
| `status` | `std_msgs/String` JSON | Phase, reason, session, states, accepted targets, timestamps, sequences |
| `<role>/state` | `sensor_msgs/JointState` | Actual feedback where available for each of four roles |
| `left_follower/forwarded_target` | `sensor_msgs/JointState` | Complete position batch accepted by the active backend |
| `right_follower/forwarded_target` | `sensor_msgs/JointState` | Same for right pair |
| `set_commanding` | `std_srvs/SetBool` | Authorize following of policy targets (POLICY CONTROL); false revokes |
| `<side>_follower/command` | `sensor_msgs/JointState` | Policy target; used only during POLICY CONTROL. Its age is judged on the monotonic clock when `frame_id` is `monotonic_ns=<sender's time.monotonic_ns()>` (same host, as `client.py` sends it), else on the wall-clock header stamp; older than `source_max_age_s` or from the future: dropped |
| `<side>_follower/collection_target` | `sensor_msgs/JointState` | Per-side training action label; `frame_id` ends in `label.<origin>` |
