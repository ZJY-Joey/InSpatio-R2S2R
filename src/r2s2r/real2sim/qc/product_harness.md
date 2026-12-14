# Reconstruct and qualify tabletop products

Run one product order for all free objects that will share the table. The output contains the original photo evidence, textured product models, a tabletop USD and the physical trials used to decide whether the set can advance to station assembly.

```sh
r2s2r world product-harness --order capture/order.json --out runs/product-01 \
  --isaac-python "$ISAAC_PYTHON"
```

Use a new output path. The command's Python needs OpenUSD, MuJoCo and the project's `real2sim,mujoco` extras. The launcher supplied to `--isaac-python` runs native Isaac Sim with its registered PhysX schemas and renderer. The built-in jaw fixture is part of the repository. To additionally reproduce the original v3 motion protocol, supply the operator's unmodified `contact_fixture.py` with `--reference-fixture`. The two receipts identify their protocols.

## Prepare one order

The v3 capture work order supplies the multiformat checks, shifted ray grids, convex budget and gripper test sites. Stage-1 supplies the calibrated camera convention, photographed-texel attribution, native PhysX measurements and the object record consumed by station assembly. The integrated workflow also records bilateral jaw loads throughout the hold, compares complete groups and tests one collision-only revision.

Copy the [complete example order](../../../../skills/r2s2r-world-building/product_order.example.json). Its numeric values describe a synthetic spool. The [native end-to-end test](../../../../tests/e2e/test_product_harness.py) creates the example images and runs this order through repair and relocation.

1. Identify each product across the photographs. Trace foreground masks on the original oriented pixels. Register the undistorted views using a known board or fixed workcell anchors when available. Store the intrinsic matrix `K` and metre transform `T_optical_asset` from the product to optical coordinates, with X right, Y down and Z forward. A shared photograph must lead to the same world camera from every registered product. Report the basis for metric scale. A dimension inferred from a photograph or a nominal product height carries the source `prior`.
2. Fit the exterior against the declared geometry views. For a sealed axial product, enter the fitted sections in the example's `profile.sections_m`. Each row contains an axial position and two perpendicular half-widths, in metres. Use the visible shoulder, waist, crimp and support transitions as stations. The exponent controls section roundness. For an open bin use the [open-bin and support checks](README.md#container-support).
3. For an already modelled rigid product, replace `profile` with `source_dir`, `mesh` and `texture`. Provide one `model.usda` or `model.usdc`, an embedded `model.glb`, a flat free-body `model.xml` and relative resources. An example mesh path is `/Part/Appearance`. The selected visual mesh needs a nonoverlapping UV atlas. Its bound photograph is a packaged PNG, for example `textures/base_color.png`, shared with MJCF and the embedded GLB. Material subsets with different roughness or opacity can share that photograph. The contact probes support convex meshes and boxes.
4. For each object declare `dimensions_m`, `mass_kg`, the table pose `pose_xy_yaw_rad`, and the sources of scale, mass, inertia and contact properties. Each source includes `measured` or `prior` and a concrete basis. For a new fitted profile also supply principal inertia about its centre of mass, USD friction and restitution, and the MuJoCo sliding, torsional and rolling coefficients. The fitted profile uses body-aligned principal axes. An existing model can supply rotated principal axes. A printed net quantity provides no measurement of total packaged mass.
5. Freeze the task criteria before testing. Number views from one. Declare which views fitted the geometry and reserve a different photograph for `geometry_holdout`. Set `min_holdout_iou` using the intended task and annotation uncertainty. A geometry holdout can also supply texture pixels; it provides no independent photometric validation in that case. Optional `min_photo_area_fraction` limits how much of the visible model can rely on a colour prior. Record any unresolved task-critical print, interface or geometry in `blocking_evidence`. Declare one or more `required_grips` per product from the intended manipulation task.
6. Select `optics.scope = rigid_exterior` for sealed products where the task uses exterior appearance and contact. To check a modelled internal fill, choose `liquid_volume` and supply `shell_node`, `liquid_node`, `target_ml` and `volume_basis`. The volume probe uses the transformed glTF meshes, a closed positive liquid volume, a 0.05 mL tolerance against the stated target and a check for coincident shell/liquid patches. Report real optical transmission, fill measurement and cross-light appearance separately when claiming those properties.

The fitted-profile route starts from registered views and fitted section measurements. A single uncalibrated JPEG with unknown scale cannot determine this input. The three-format route preserves an operator's model and rebakes its declared colour atlas. Both routes save the exact ordered photos, masks, source hashes and a replayable `order.json`.

## Registered tabletop and an independent view

Add an optional `tabletop` to the same order when qualifying the layout of the original desk.
Its four rectangular `corners_m` run counter-clockwise in the same world XY coordinates as
every `pose_xy_yaw_rad`, with the support at z=0. Record how the footprint was obtained.
Declare each calibrated camera once. A product appearance view can refer to a camera by name
with `{"camera": "fit", "photo": "group.jpg", "mask": "item.png"}`. The Harness derives
`T_optical_asset = T_optical_world @ T_world_asset` for the existing appearance pipeline.

```json
{
  "tabletop": {
    "corners_m": [[-0.3, -0.2], [0.3, -0.2], [0.3, 0.2], [-0.3, 0.2]],
    "source": "prior", "basis": "Rectangular footprint fitted in the input views",
    "cameras": {
      "fit": {"K": [[600,0,320],[0,600,240],[0,0,1]],
        "T_optical_world": [[1,0,0,0],[0,-1,0,0],[0,0,-1,0.8],[0,0,0,1]],
        "basis": "Board registration in the table world frame"},
      "check": {"K": [[500,0,320],[0,500,240],[0,0,1]],
        "T_optical_world": [[1,0,0,0],[0,-1,0,0],[0,0,-1,1],[0,0,0,1]],
        "basis": "Separate fixed-camera calibration"}
    },
    "holdout": {
      "camera": "check", "photo": "desk-check.jpg", "masks": {"spool": "check-spool.png"},
      "table_edges_px": [[[170,140],[470,140]], [[470,140],[470,340]]],
      "limits": {"min_object_iou": 0.85, "max_table_edge_p95_px": 3, "max_pair_error_px": 4}
    }
  }
}
```

These numbers illustrate the fields. Freeze limits suitable for the task before evaluation.
Register the check camera independently of the test object outlines and desk edges. Reserve its
RGB photograph for evaluation. Intake rejects repeated files and identical decoded pixels.
Supply one visible-instance mask for every
product, and mark only visible physical top edges. Masks use the original undistorted, oriented
pixel grid (8-bit grayscale, foreground 1 or 255). Each variant writes
both the group result and the original per-product checks. A product can set
`"geometry_holdout": "tabletop"` to use this same photograph for its native collider and
rendered-silhouette checks with its own `min_holdout_iou`. Use a fully visible silhouette
for the single-object collider check. The group photograph stays outside the texture atlas.
The group outputs are
`review/renders/tabletop.json` and `tabletop-overlay.png` from the actual USD render.
White/green outlines show observed/rendered objects. Yellow/cyan edges show the observed
segments/rendered support top. The receipt reports per-object IoU, every pair's visible-centroid
distance error in pixels and the P95 distance from the marked edges to the visible native rim.

For RGB-D, also supply `holdout.depth_mm` (registered 16-bit single-channel axial depth PNG in
millimetres), `holdout.table_depth_mask` (independently identified clear tabletop pixels or
patches) and `holdout.limits.max_median_depth_error_mm`. The Harness compares sensor depth
to native optical-axis depth on common visible pixels of each instance and the support.
The receipt gives both valid sensor and common-pixel counts. Zero and saturated sensor values
are invalid. RGB-only orders can pass the layout gate with
`depth_status: UNVERIFIED`. Supplying sensor depth or a depth limit requests a depth verdict.
Missing coverage or an undeclared applicable limit yields `UNVERIFIED`; a failed declared
check yields `REWORK`. A registered table without a holdout also stays `UNVERIFIED`. Both
outcomes block promotion. The original per-product physical and appearance gates still apply.

## Build, inspect and repair

| Step | Evidence and decision |
| --- | --- |
| Photo appearance | Project only visible foreground pixels. Preserve ICC conversion, source view per texel, unobserved prior fill and estimated photographed area. Keep source and lighting uncertainty attached to the asset. |
| Actual export readback | Open the USD and embedded GLB, compile the MJCF, resolve dependencies within the package and compare bounds, base colour, mass, centre and body-frame inertia. Compare registered appearance and contact surfaces in all three formats on the six-direction grids. Dimension tolerance is 0.25 mm against the order, mass tolerance is 0.05 g. These are export consistency tolerances. |
| Native collision | Query the live PhysX body along 69,120 rays. Every grid phase needs P95 ≤2 mm, peak ≤5 mm and one-sided hits ≤2%. Count the actual shapes against the order's 1–20 limit. Record the worst point and which side hit first, and retrieve native cooked hulls to localize cooking errors. |
| Table and grip | Drop each product 30 mm at 0°, 7° and 15° for 4 s. Check final-second drift ≤1 mm, peak speed ≤0.01 m/s, support height within 1 mm and mean normal load within 90–110% of weight. Probe 8 N and 14 N with all neighbors free, including open-jaw controls. A required grip needs >50 mm lift, <10° tilt, bilateral normal force and zero table load over the final 0.25 s, no solver warnings, and no interfering neighbor load, penetration or drift over 1 mm. Keep all trial results. |
| Physical and visual agreement | Render the actual tabletop from each registered phone camera under two lights. Inspect per-product semantic masks, real/render overlap, colour errors and the photo/render/relit crops. The independent view must meet the declared silhouette threshold for both the visible and cooked geometry. |
| One collision-only proposal | Opt in with `repair_axis` for a sealed object. If the exported visual and contact surfaces disagree, fit a bounded chain of convex sections to the frozen mesh by minimizing added volume. If the authored geometry passes and cooking fails, split the most altered cooked pieces with spare budget while preserving the authored convex union. Cross-format visual disagreements and unsupported cavity/heterogeneous contacts go back to modelling. |

Baseline and candidate use the same order, physics, textures, layout and required sites. The fitting objective uses geometry independently of the acceptance rays. A new candidate must pass the full tabletop and preserve the frozen appearance, physical fields and holdout silhouette score. The harness retains all failed sites and both variant receipts. Reaching the shape budget alone does not qualify a product.

## Read the decision

- `result.json` records `PASS`, `REWORK` or `UNVERIFIED`. Only `PASS` exits successfully and creates `approved/`. A confirmed failure takes priority over missing evidence. Engine or input errors are recorded with the available evidence.
- `baseline/scene.usda` and, when proposed, `repair/scene.usda` open the actual grouped candidates. The three standalone formats live under each variant's `assets/<id>/`. Native rays and hull diagnostics are in `review/<id>/`. Motion traces and independent reference comparisons are in `review/`. The `review/renders/` directory contains the registered images, segmentations and comparison crops. Source photos and masks stay in the private run.
- A successful handoff contains the selected group and ordinary Stage‑1 `object.json` records with file hashes. Feed these objects into the existing calibrated station export, then test the original downstream collector. Product qualification covers the declared simulated tabletop. Robot L1/L2, real grasp success and Sim2Real each require their own evidence.

To revise a failed product, freeze a new order pointing at the corrected fit or source. Preserve the original output and run the same command into a new directory. The standalone [appearance](../assembly/README.md#registered-photos-on-a-fitted-surface), [native surface and jaw probes](README.md#product-contact-and-grip-checks) remain available for diagnosis.

The built-in motion receipt indexes SHA-256-identified NPZ arrays for every drop, jaw trial and zero-force control. They contain per-physics-step load, pose or gap, and interference measurements at 480 Hz. The optional reference fixture reports its own trial summaries.
