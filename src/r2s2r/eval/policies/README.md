# `src/r2s2r/eval/policies/`

Policy adapters that `r2s2r eval` runs in the collection simulation.

- **Module:** Evaluation, layer 5

## Purpose

Turns a policy into the reset/act form of `r2s2r.collect.experts.adapters.ReactivePolicy`, so it executes through the same physics-stage path as an expert (`r2s2r.collect.pipeline.physics.rollout`).

## Put here

- `__init__.py`: `POLICIES` (name → `module:Class`) and `make_policy`.
- `r2s2r_client.py`: `R2s2rPolicy`, a model behind a policy server reached through the station's client and model file (`Config.fromfile`, `POLICY_REGISTRY`, `PolicyBuildContext`); executes the synchronous strategy's `execute_horizon` rows per chunk and applies each camera's imaging recipe with the render stage's `transform_rgb`.
- One module per further adapter, registered in `POLICIES`.

## Do not put here

- Station clients, wire protocols or model files → `src/r2s2r/deploy/runtime/`.
- Model code or inference → `src/r2s2r/policies/` and `src/r2s2r/serve/`.
- Task-specific logic → `src/r2s2r/tasks/<task_id>/`.

## Rules

- An adapter has `reset(ctx)` and `act(obs, state)`, and reads only what the robot provides (cameras, joint positions, instruction), not the privileged `state`.
- An adapter exposes `handshake`, `config_rates` and `deployment()` for the rate check and the experiment record, and keeps a client error in `fatal`, so the shard stops instead of counting a policy failure.
- Simulation-only modules (Isaac Lab, the robot's imaging recipe) are imported inside functions.

## Imports

- May import: as `src/r2s2r/eval/`.

## Status

V1.0: `r2s2r` (StarVLA π0.5 through its policy server). Code-as-policy controllers are not wired in yet.
