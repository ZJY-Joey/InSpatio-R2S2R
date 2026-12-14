# `src/r2s2r/deploy/runtime/transport/`

Transports: where observations come from and where actions go.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Abstracts the link to a robot behind one interface: ROS 2 topics, a ZeroMQ hardware node, or a recorded LeRobot dataset for offline replay.

## Put here

- `base.py`: the `TransportBridge` interface and the shared collection mechanism.
- `ros2.py`, `zmq.py`, `dataset.py`: one backend each. The ZeroMQ wire format that `zmq.py` speaks is in `src/r2s2r/deploy/core/wire.py`.
- `device_contract.py`: the status and service contract with a device adapter.
- `utils.py`.

## Do not put here

- Robot SDK calls → the robot's driver in `src/r2s2r/deploy/robots/<robot>/`.
- A ROS 1 backend: it is not maintained in this repository.

## Rules

- Each backend registers itself under `TRANSPORT_REGISTRY` on import.
- Import `rclpy` and `zmq` lazily; without ROS the ROS backend degrades to an offline link.

## Imports

- May import: `r2s2r.deploy.core` (wire format, msgpack-numpy), `r2s2r.deploy.runtime` (config, registry, types, utils), `r2s2r.deploy.robots.models.base`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
