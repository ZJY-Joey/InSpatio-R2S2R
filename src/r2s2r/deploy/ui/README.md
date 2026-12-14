# `src/r2s2r/deploy/ui/`

Slim deployment UI.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Lets an operator connect a policy, start and stop runs and record teleoperation. The operator manages [staged release](../../../../.github/SECURITY.md#safety-boundaries-for-real-robots).

## Put here

- UI code that talks to the runtime.
- `console/`: the web console (Python HTTP server and its static pages).

## Do not put here

- Hardware control: the UI sends requests to `runtime/` and never drives the robot directly.

## Rules

- If the UI is not written in Python, move it to a top-level `apps/` directory and update the layout docs.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.deploy.core`, `r2s2r.deploy.robots`, `r2s2r.deploy.runtime` (client side).
- Must not import: `r2s2r.deploy.station` (the layer above), torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: `console/` is working code. Other files here: `__init__.py`.
