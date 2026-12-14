# `src/r2s2r/deploy/runtime/conversion/`

Offline conversion of collected datasets.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Exports recorded LeRobot v2.1 collections by quality, resamples them to a lower rate, recovers archived captures, and converts to LeRobot v3.0, MCAP and HDF5.

## Put here

- `pipeline.py`, `native.py`, `source.py`, `resample.py`, `recover.py`, `lerobot_v3.py`, `mcap.py`, `hdf5.py`, `_publish.py`.

## Do not put here

- Recording during a session → `runtime/recorder/`.

## Rules

- Never write into the source dataset; write a new directory and publish it when complete.

## Imports

- May import: `r2s2r.deploy.runtime` (config, registry, recorder, types), `r2s2r.deploy.robots.models`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
