# `src/r2s2r/deploy/core/`

The lowest station-side layer: what every other station-side layer shares.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Holds the pieces that the robot models, the runtime, the console and the station entry point all build on and that depend on nothing else in `r2s2r.deploy`: config loading, the registry base class, rotation math and the ZeroMQ wire format between the station client and an execution-layer node.

## Put here

- `cfg/`: config loading and the MMEngine-derived `Registry` (see `third_party.yaml`).
- `registry.py`: the typed `Registry` base class. The registry instances live with their domain: `ROBOT_REGISTRY` in `r2s2r.deploy.robots.registry`, the others in `r2s2r.deploy.runtime.registry`.
- `math.py`: rotation and quaternion conversions (Euler, wxyz, matrix).
- `wire.py`: the ZeroMQ observation and action messages, their msgpack-numpy encoding and the control targets an action can carry.
- `msgpack_numpy.py` contains the unchanged codec from [openpi-client 0.1.2](https://pypi.org/project/openpi-client/0.1.2/)
  with a local source header. The station avoids the client's NumPy version cap by using this copy.
  See the [Apache-2.0 license](../LICENSE-APACHE-2.0) and [NOTICE](../../../../NOTICE)
  for the upstream adaptation from msgpack-numpy and its BSD-3-Clause terms.

## Do not put here

- Registry instances → `src/r2s2r/deploy/robots/registry.py` or `src/r2s2r/deploy/runtime/registry.py`.
- The ZeroMQ transport itself (sockets, readers) → `src/r2s2r/deploy/runtime/transport/zmq.py`.
- Anything that keeps session state or talks to a device.

## Rules

- Layer order inside `r2s2r.deploy` (lowest first): `core` → `robots` → `runtime` → `ui` → `station`. A layer imports only the layers below it.
- Keep it light: numpy, scipy, msgpack and the config dependencies only; import `zmq` nowhere here.

## Imports

- May import: Nothing from `r2s2r`.
- Must not import: `r2s2r.deploy.robots`, `r2s2r.deploy.runtime`, `r2s2r.deploy.ui`, `r2s2r.deploy.station`, `r2s2r.code_policy`, torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: Moved out of `runtime/` (and the wire format out of `runtime/transport/zmq.py`) without behaviour changes. Other files here: `__init__.py`.
