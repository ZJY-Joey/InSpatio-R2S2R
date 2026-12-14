# `src/r2s2r/deploy/runtime/strategy/`

Inference strategies: how action chunks are fetched and played.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Decides when to ask the policy for a new chunk and how to hand over from the old one: `sync`, `async`, `naive`, `act` and `rtc`.

## Put here

- `base_strategy.py`: the synchronous base strategy.
- `async_strategy.py`, `naive_strategy.py`, `act_strategy.py`, `rtc_strategy.py`.
- `action_buffer.py`: the buffers they share.

## Do not put here

- Policy protocols → `runtime/policy_client/`.

## Rules

- Each strategy registers itself under `STRATEGY_REGISTRY` on import.

## Imports

- May import: `r2s2r.deploy.runtime.registry`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
