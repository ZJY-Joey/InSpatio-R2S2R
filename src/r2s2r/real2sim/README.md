# `src/r2s2r/real2sim/`

① Build worlds (Real2Sim): station calibration, world QC and world assembly.

- **Module:** ① Build worlds (Real2Sim), layer 4

## Purpose

Turns real workcells into quality-checked simulation worlds. The package supports station calibration, world QC and world assembly. The [single-asset workflow](../../../docs/asset_reconstruction.md) binds source measurements and design approval to an authored product and its engineering evidence. External reconstruction pipelines can also supply assets.

## Put here

- `capture/`: calibration tours on the real station and their recordings.
- `calibration/`: cameras, hand-eye, joint offsets, latency and gains.
- `qc/`: world QC.
- `assembly/`: world assembly, station binding, pre-checks.
- `importers/`: import from recommended external pipelines.

## Do not put here

- Generative backend implementations (planned after V1.0).
- Proprietary pipelines.

## Rules

- A world is used only after it passes QC.
- Physical parameters are frozen per world version; changing them creates a new world version.

## Imports

- May import: Layers 1–3: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators`, `r2s2r.policies`.
- Must not import: Other stage modules (`r2s2r.collect`, `r2s2r.train`, `r2s2r.deploy`) and layer 5.
- Inside: the sub-packages are layers, from lower to higher: `importers` → `calibration` | `capture` → `assembly` → `qc`. `calibration` and `capture` do not import each other. Import Linter checks this (`real2sim-sublayers`); register new sub-packages in `pyproject.toml` before adding code.

## Status

V1.0: Implemented here: `capture/` and `calibration/` (`r2s2r piper`, see [station calibration](../../../skills/r2s2r-station-calibration/SKILL.md)), `importers/`, `assembly/` and `qc/` (`r2s2r world`, see [world building](../../../skills/r2s2r-world-building/SKILL.md)). Other files here: `__init__.py`.
