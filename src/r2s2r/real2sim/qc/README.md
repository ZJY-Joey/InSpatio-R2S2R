# `src/r2s2r/real2sim/qc/`

World QC: projection, collision, asset acceptance and replay.

- **Module:** ① Build worlds (Real2Sim), layer 4

## Purpose

Checks that a world looks right and moves right before anyone uses it. The checks do not depend on any policy, so they separate "the world is wrong" from "the policy is weak". Results are written into the world package.

## Put here

- Projection QC: project point clouds and simulator renders into real camera views; measure reprojection error.
- Collision QC: penetration and collision geometry; objects at rest must not drift, sink or bounce.
- Asset acceptance: each asset alone in a standard test scene: scale and origin, collision geometry, mass and friction.
- Replay QC: replay the same open-loop actions on the real robot and in simulation and compare trajectories; the errors feed system identification in `calibration/`.
- The headless Isaac Sim job runner these checks use.

## Do not put here

- Dataset checks → `src/r2s2r/datasets/` (`inspect.py`).
- Robot control code: replay QC reads versioned real-robot logs (LeRobot v2.1); it never drives the robot.

## Rules

- Report every metric with its threshold and the data it was computed on.

## Imports

- May import: Layers 1–3: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators`, `r2s2r.policies`.
- Must not import: `r2s2r.deploy` (consume logs instead) or other layer-4 modules.
- Inside `r2s2r.real2sim`: the highest sub-package; may import `importers`, `calibration`, `capture` and `assembly`.

## Status

[Static projections](static_projection.py) compare held-out grid pixels, frozen camera poses and the authored USD frusta. See the [input and output conventions](../README.md#single-arm-ur-snapshot).

For product-level checks, see [Reconstruct and qualify tabletop products](product_harness.md). These checks do not establish whole-workcell projection or collision acceptance.

Replay uses `replay.py` (the recorded commands in the world's physics, in Isaac Sim; writes a trace), `reference.py` (the real final state from one front-camera frame), `audit.py` (the trace against the recording: holds, lifts, the final stack, tracking; thresholds from the task file; the robustness matrix), `compare.py` (real against rendered: the single-frame check, with the robots' pixels reported on their own, and the whole-episode video with metrics), `isaac_process.py` (runs a job in Isaac Sim's Python, headless, with time limits, one retry and no start next to another GPU job).

The phone workcell harness provides read-only bundle inspection, four-second free settling, semantic silhouette and photometric comparisons and independent full-video and Parquet readback. The pinned consumer binding and the live camera/contact probe moved to [`r2s2r.collect.acceptance`](../../collect/acceptance/README.md), which runs them through the in-repo collection pipeline. Run the [phone workcell workflow](../../../../skills/r2s2r-world-building/SKILL.md#phone-only-workcell-and-consumer-acceptance) on an idle simulation host.

### Bundle inspection

`world inspect-bundle` counts resolved articulation roots, including roots inside instances.
If an arm declares an `*ArticulationRootAPI` schema that OpenUSD cannot resolve, the receipt
lists the prim and schema under `unverified`. Confirmed structural errors take precedence.
Both direct inspection and `world run` on a prepared inspection job exit successfully only
for `PASS`. Retry an `UNVERIFIED` result with the schema plugins used by the consumer.

The verified PiPER environment used Isaac Sim 6.2.0-rc.14, Kit 110.4.0 build 386251,
OpenUSD 25.11, `omni.usd.schema.physx` 110.4.4 and `omni.usd.schema.newton` 1.5.0.
In that environment `NewtonArticulationRootAPI` contributes `PhysicsArticulationRootAPI`.

## Container support

For standalone products, use the [product contact and grip checks](#product-contact-and-grip-checks).

This offline check evaluates an existing capture of a payload released into a container on a horizontal table. Supply your own physics trajectory and the four evidence files below. The [regression tests](../../../../tests/unit/real2sim/qc/test_container_support.py) generate synthetic inputs in a temporary directory.

```sh
r2s2r world container-support --physics "$RUN/episode/episodes/ep_000000/physics.npz" \
  --evidence "$RUN/receipts" --table-collider "$TABLE_COLLIDER" --out "$RUN/review/support.json"
```

Set `TABLE_COLLIDER` to the external table collider's absolute prim path. The trajectory's `phase` array has one entry per control action. The check starts at the first `release` action.

| File under `--evidence` | Required contents |
| --- | --- |
| `contact-acquisition.json` | `source_trajectory_sha256` of the NPZ, `physics_dt` and `control_dt` in seconds, `number_of_actions`, `actual_physics_steps`, `poststeps`, `record_count` for the full capture, and an empty `callback_errors` list. |
| `runtime.json` | `prim_paths` in payload, container order, `floor_path` for the inner floor collider, and `native_masses_after_reset_kg` in the same order. |
| `native-contact-points.jsonl.gz` | One array `[control_row, physics_step, actor0, actor1, collider0, collider1, separation_m, normal, impulse_Ns, position_m]` per native point. The impulse vector acts on actor 0. |
| `post-release.csv` | One row per physics step from release to the end with columns `physics_step`, `control_row`, `phase`, `box_floor_gap_mm`, `box_table_gap_mm`, `floor_point_count`, `table_point_count`, and `table_abs_impulse_Ns`. |

Episode physics steps start at 1 and control rows at 0. Compute both signed gaps from the lowest payload hull point relative to each surface. Count payload–floor points whose absolute vertical normal exceeds 0.9. For the payload–table pair, count all points and sum their impulse magnitudes per step.

- **FAIL** requires measured table penetration, inner-floor penetration over 2 mm, an upward table impulse on the payload, or measured mean floor support outside 90–110% of payload weight over the final 0.5 s (gravity 9.81 m/s²).
- **UNVERIFIED** applies when there is no confirmed failure and another table contact remains unexplained or floor-force reports are missing in the final 0.5 s.
- **PASS** applies when geometry and loads meet those limits with complete evidence. Table points with positive separation and exactly zero impulse are retained as diagnostics.

For a single-asset tabletop drop, the table itself is the intended support. Use this check for container placement. Choose a new path for the JSON receipt. For valid inputs, all three statuses produce a receipt and only `PASS` exits successfully.

## Reconstruction stations

The engineering station mounts a reviewed GLB on a dedicated visual branch of a rigid USD base. Local workcell trials exercise placement, drop and angular response. The impact station measures contact with a declared striker. The appearance station reopens both formats and captures six views of each. Submission verifies the asset's authored collision budget, native receipts, images and human appearance decision. [Single-asset reconstruction workflow](../../../../docs/asset_reconstruction.md).

## Product contact and grip checks

The [product Harness](product_harness.md) runs the combined photo, cross-format, native contact, motion, repair and handoff workflow.

Use a fresh output directory for each asset revision. Run on an idle simulation host.

```sh
r2s2r world asset-surface --usd "$PRODUCT/model.usda" --out "$RUN/surface" --isaac-python "$ISAAC_PYTHON"
r2s2r world asset-motion --layout "$RUN/layout.json" --out "$RUN/motion.json"
```

`asset-surface` loads the exported product as a single enabled rigid body. Supply a Z-up, metre
USD with a rigid default prim, polygonal render meshes, and separate or shared contact geometry.
Triangulate concave or non-planar faces before running. The worker compares nearest visual depths
with real PhysX closest hits along six axis directions in an isolated zero-gravity query scene.
The 48 × 48 centre grid and four quarter-cell phases produce 69,120 rays per asset. Each phase
must meet P95 ≤ 2 mm, maximum ≤ 5 mm and one-sided hits ≤ 2% of the union of hits. The actual
actor must contain 1–20 shapes. Inspect `contact_surface.result.json` for the worst reference
point, ray side and signed displacement in each phase. `contact-rays.npz` contains both sets of
depths and the sampled bounds. A failed gate exits nonzero and records that the asset needs repair.
Compare the collision representation with the frozen appearance at the reported points, then
re-export and repeat the same tests. The reference depth is relative to reconstructed geometry.
Pass `--heldout VIEW.json` to compare the cooked silhouette with an independently traced mask.
The file uses the same `photo`, `mask`, `K` and `T_optical_asset` fields as a single
[atlas view](../assembly/README.md#registered-photos-on-a-fitted-surface).
The receipt records intersection-over-union and both error pixel counts. The overlay shows
the photo outline in white and the native collider in green, with no per-product realignment.

`asset-motion` uses the project's `mujoco` extra and the built-in instrumented fixture.
Supply `--fixture PATH` to reproduce the original v3 protocol using the operator's unchanged
`contact_fixture.py`. The CLI checks its digest; the operator-supplied code has no
supplied redistribution license. A layout accepts one
or more free, standalone MJCF products and paths relative to the layout file:

```json
{"objects": {
  "item": {"mjcf": "item/model.xml", "dimensions_m": [0.15, 0.04, 0.03],
           "pose_xy_yaw_rad": [0.2, 0, 0], "required_grips": [[1, 0.6, 0, 14]]}
}}
```

Record whether gauge dimensions, mass and inertia are measured or estimated in the asset
provenance. Keep the gauge, physics and declared sites fixed for paired comparisons. The
fixture drops each free product from 30 mm at 0°, 7° and 15°. It runs each target at 8 and
14 N with other products free on the table. For long X-aligned packages it probes five
longitudinal offsets at two heights; other products use two closing directions at three
heights. Record same-site open-jaw controls to diagnose spontaneous neighbor motion.

Each required site is `[closing_axis, height_fraction, lateral_fraction, force_N]`.
The reference grip requires both jaws, >50 mm lift, clearance from the bench, <10° tilt
and no solver warnings. The joint check also requires ≤1 mm neighbor drift and no loaded
or penetrating interference. Positive separation with zero force does not trigger repair.
All probes remain in the receipt. A failed required site returns `FAIL` and a nonzero exit;
layouts without required sites for every product yield `DIAGNOSTIC` unless a declared site
fails. A grip receipt does not certify the independent native surface or robot-episode gates.
