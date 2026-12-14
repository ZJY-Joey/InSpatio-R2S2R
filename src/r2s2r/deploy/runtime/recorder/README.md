# `src/r2s2r/deploy/runtime/recorder/`

Episode recording in LeRobot v2.1.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Writes each policy run and each teleoperation collection as one LeRobot v2.1 episode: parquet table, mp4 videos, quality flags and alignment records.

## Put here

- `episode.py`: the episode logger.
- `collection.py`, `collection_alignment.py`, `collection_recovery.py`: teleoperation collection.
- `lerobot_meta.py`: shared metadata helpers.

## Do not put here

- Offline export and conversion → `runtime/conversion/`.

## Rules

- Every saved row holds real samples; nothing is interpolated.
- A capture that cannot be aligned is kept apart from training episodes.

## Imports

- May import: `r2s2r.deploy.runtime` (config, types, utils, transport.device_contract), `r2s2r.deploy.robots.models.base`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
