# `src/r2s2r/deploy/runtime/policy_client/`

Clients for policy servers.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Sends observations to a policy server and returns action chunks. One module per server protocol; importing the package registers all of them under `POLICY_REGISTRY`.

## Put here

- `base.py`: interface, errors, the mock and replay backends.
- `openpi.py` and `starvla.py`: one backend each.
- `_ws.py`: shared WebSocket code.

## Do not put here

- Policy or model code → `src/r2s2r/policies/`, on the server side.

## Rules

- Msgpack only; never pickle.
- A backend never imports torch: inference happens on the server.
- When both rates are provided, `starvla` compares the server handshake’s `control_hz` with `backend_options.expected_control_hz` and rejects differences greater than 0.01 Hz.

## Imports

- May import: `r2s2r.deploy.runtime.config`, `r2s2r.deploy.runtime.registry`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
