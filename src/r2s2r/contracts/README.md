# `src/r2s2r/contracts/`

Schemas, versions and validation for the seven contract objects.

- **Module:** Shared, layer 1

## Purpose

Defines the seven objects that modules hand over, and the rules every object follows.

## Put here

- Versioned JSON Schemas, one per object, with schema ids `<object>/v<major>`:
  - Robot package: one physical robot: model; joint order, offsets and units; wrist camera intrinsics, extrinsics and mounts; controller parameters, control period, action type (absolute or delta), gripper mapping; identified latency and gains. Format: URDF / USD / MJCF + JSON.
  - Task spec: frozen success criteria; training reward, versioned separately; initial state distribution in relative poses, also used for resets; observations, split into policy-visible and privileged. Format: JSON.
  - World package: scene layer (objects, scene, physical parameters with provenance, allowed variation ranges), station layer (robot base pose, external cameras), QC results. Format: OpenUSD, aligned with SimReady.
  - Dataset sidecar: what LeRobot v2.1 does not carry: commanded vs executed actions, contacts, data card, links to parent trajectories and appearance variants. Format: JSON.
  - Policy package card: policy type, action semantics and chunk length, training history, license. Format: JSON next to safetensors weights.
  - Evaluation record: robot, world, task and policy used; per-trial results with denominators. Format: JSON.
  - Failure record: symptom and evidence, suspected cause, proposed change, retest result. Format: JSON.
- Lightweight typed models and validators.
- Provenance helpers: version, source, parent objects.

## Do not put here

- Readers and writers for heavy formats → `src/r2s2r/datasets/`.
- Simulator, ML or hardware code.

## Rules

- Traceable: every object carries a version, a source and its parent objects.
- One owner per transform: robot-body transforms in the robot package; robot base pose and external cameras in the world package's station layer.
- One timing convention: observation at frame t → action at row t → observation at frame t+1, with per-frame timestamps.
- No leakage: splits by whole scene, object and placement; appearance variants of one trajectory stay in the same split.
- Round trips are tested: every export must read back and verify.
- Bump the schema's major version on every incompatible change, keep older versions readable, and document the migration here and in the [release notes](../../../CHANGELOG.md) (directory conventions §9.3).
- Must import on the station PC without torch.

## Imports

- May import: nothing inside `r2s2r`.
- Dependencies: standard library and pydantic v2 (`pydantic>=2.10,<3`, a core dependency) only.

## Status

V1.0: The evaluation-record and failure-record schemas may ship as drafts. Typed models (pydantic v2, `extra="allow"` so the `v0` files written today validate unchanged): `station.py` (`r2s2r.piper_dual_station/v0`, `r2s2r.piper_station_calibration/v0`, `r2s2r.station_simulation/v0`), `world.py` (`r2s2r.world_station/v0`, `r2s2r.object_asset/v0`), `dataset.py` (LeRobot v2.1 `info.json`, `episodes.jsonl`, `tasks.jsonl`; sidecar `alignment.json` as a draft), `policy.py` (`PolicyCard`: policy type, model id, weights and sha256, observation/action dimensions, control rate). Each has `validate_*` functions; the modules that write these files do not use them yet. Other files here: `__init__.py`, `collect_assets.py` (Stage-1 to Stage-2 split collect asset schemas: `inspatio.assets/v2`, `inspatio.mounts/v1`, and `kinematics/robot.json`).
