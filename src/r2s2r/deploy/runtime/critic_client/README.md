# `src/r2s2r/deploy/runtime/critic_client/`

Clients for value (critic) servers.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Requests a scalar value for an observation and an action chunk from a critic server, without blocking the control loop.

## Put here

- `base.py`: interface and the server-free mock.
- `websocket.py`: msgpack over WebSocket.
- `runner.py`: non-blocking request runner.

## Do not put here

- Critic models: they run on the server side.

## Rules

- Each backend registers itself under `CRITIC_REGISTRY` on import.
- Msgpack only; never pickle.

## Imports

- May import: `r2s2r.deploy.runtime.config`, `r2s2r.deploy.runtime.registry`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
