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

## Single-arm UR snapshot

Use `r2s2r world ur-snapshot` for offline inspection of a stationary six-axis UR with a fixed
RGB camera and a wrist RGB camera. The authoring interpreter needs the `real2sim` extra,
OpenUSD Python bindings (`usd-core`) and `pycollada` for DAE visuals. The optional headless
render worker runs in a separate Isaac Sim interpreter. Static rendering has been exercised
on Isaac Sim 5.1. It requires neither a robot connection nor Isaac Lab.

```sh
r2s2r world ur-snapshot --handoff "$SNAPSHOT" --urdf "$URDF" \
  --handeye "$HAND_EYE_JSON" --layout "$PROP_LAYOUT_JSON" \
  --out "$OUTPUT" --isaac-python "$ISAAC_PYTHON"
```

Use `--prepare-only` to run the CPU projections and prepare a render job without starting Kit.
Use a different output folder for each version. Inputs remain external to the repository.

- The handoff contains `geometry.json`, `factory_kinematics.json`, `parameters.json` and the
  original optical RGB pairs under each observation's `source` directory. Supply the four
  standard DH rows (zero, a, d, alpha), synchronized six-joint RTDE samples, a zero TCP,
  per-pair table-to-camera registrations and matched held-out grid pixels. All distances are
  metres and joint angles are radians. The grid and tag detection border lie at table z = 0.
  Camera streams must have zero distortion at their recorded resolutions.
- The hand-eye file contains `source` and `T_flange_wrist`, a 4×4 matrix mapping wrist color
  optical coordinates into the ROS flange. The description supplies the fixed transforms
  from the root to the controller base and from the wrist carrier through flange to tool0.
  The builder reads the original URDF and its mesh files. Supply a bare arm with six moving
  joints in RTDE order and no movable fingers.
- The layout uses table axes with the origin at the near corner. This synthetic example
  illustrates the format. Yaw is in degrees about +z. Rows advance along local x and
  columns along local y. Replace dimensions, positions and the target index with measurements.

```json
{
  "source": "Synthetic example",
  "block": {"center_xy_m": [0.5, 0.4], "size_m": [0.03, 0.03, 0.05], "yaw_deg": 0, "rgb": [1.0, 0.6, 0.0]},
  "tray": {"near_corner_xy_m": [0.7, 0.4], "size_m": [0.2, 0.2, 0.05], "yaw_deg": 0, "wall_m": 0.005, "bottom_m": 0.005, "rows": 3, "columns": 3, "rgb": [0.1, 0.1, 0.1]},
  "goal_cell_zero_based": [0, 1]
}
```

Results are confined to `provisional/`. The [registration](calibration/ur_snapshot.py)
stores the URDF hash and both base conventions. `registration.json` uses the controller
base. In the reader-compatible `calibration.json`, the arm base is the URDF root named
in `simulation.json`. The [scene](assembly/static_station.py) freezes the nominal arm
visuals at the first sample and places the wrist carrier from factory FK. The static
configuration leaves drives and fingers empty. Keep these files out of deployment,
training, dynamic replay and hardware acceptance.

The [projection report](qc/static_projection.py) compares each fit with the first registration
held fixed, in both transfer directions. Inspect `metrics.json`, `holdout.csv` and the two-view
comparison sheets. The USD numerical tolerance only checks transform serialization. Repeated
captures at one pose cannot independently validate hand-eye or base registration. The
`empty.usdc`, `start.usdc` and `goal.usdc` stages show a bare table, the prop layout and an
illustrative seated pose. They contain no robot commands, dynamics or success judgement.
