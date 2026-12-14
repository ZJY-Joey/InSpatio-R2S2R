# `src/r2s2r/collect/acceptance/`

Live acceptance of a delivered dual-arm world through the collection pipeline.

- **Module:** ② Simulation and data, layer 4

## Purpose

Checks that a delivered world works where it is used: the collection pipeline builds the task's environment with the delivered mount and product, and a probe drives both arms (reset, measured unloaded motion, gripper openings, live camera mounts and RGB, target contact) and writes a receipt. Entry: `r2s2r.collect.acceptance.runtime:run_acceptance`.

## Put here

- `binding.py`: `source_receipt` (copy only the Python files of a pinned Git tree) and `bind_assets` (link only the digest-verified files of a delivery into `<source>/assets/`).
- `probe.py`: the probe that runs in Isaac Sim's Python, and its camera and contact gates.
- `runtime.py`: `run_acceptance(python, source, run, out, task)`, which starts the probe in Isaac Sim's Python with `source` as the asset root and refuses to start next to another GPU process.

## Do not put here

- Asset import, assembly and offline QC → `src/r2s2r/real2sim/` (this package imports nothing from it).
- Task definitions → `src/r2s2r/tasks/`; the task config class is passed in by layer 5 (D1).

## Rules

- The probe gates on the live mount pose and RGB change; the camera pose cache is only recorded as a diagnostic.
- For each arm, the probe tries up to eight deterministic layouts from the episode's starting attempt. It records infeasible layouts and scores the first reachable one with an approach that clears the item. Camera, motion and contact results are not retried.
- Forward kinematics comes from `r2s2r.collect.experts.planning.kinematics`, the planners the experts use.
- Never start the probe while another process computes on the GPU.

## Imports

- May import: Layers 1–3 and, inside `r2s2r.collect`, `pipeline` and `experts`.
- Must not import: `r2s2r.real2sim`, `r2s2r.train`, `r2s2r.deploy`, `r2s2r.tasks`, `r2s2r.cli`.
- Dependencies: numpy at import time; Isaac Lab, OpenCV, SciPy and the collection pipeline inside the functions that need them.

## Status

V1.0: moved from `src/r2s2r/real2sim/qc/{collect_consumer,consumer_probe,consumer_runtime}.py`, where it ran the probe against an external consumer checkout. It now runs the in-repo `r2s2r.collect` pipeline, takes the task config class, uses the experts' kinematics instead of `real2sim`'s robot description, and defines the optical-to-USD axes and the angle of a rotation locally. The gates are tested without Isaac; the live probe has not been run since the move. Other files here: `__init__.py`.
