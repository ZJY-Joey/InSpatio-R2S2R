# `src/r2s2r/deploy/ui/console/`

The web console.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Serves the operator's browser console: device control, teleoperation collection, replay, policy runs, evaluation and results. It turns clicks into commands for the runtime.

## Put here

- `server.py`: the HTTP server.
- `dashboard.py`, `episode_preview.py`, `transform_worker.py`: data for the pages.
- `static/`: the pages, scripts and styles.

## Do not put here

- Hardware control: the console sends commands to `runtime/` and never drives the robot directly.

## Rules

- Serve the console only on trusted networks.
- `static/vendor/` holds unmodified third-party files registered in `third_party.yaml`.

## Imports

- May import: `r2s2r.deploy.runtime`, `r2s2r.deploy.robots` (`models`, `registry`), `r2s2r.deploy.core`.
- Must not import: `r2s2r.deploy.station` (the layer above), torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
