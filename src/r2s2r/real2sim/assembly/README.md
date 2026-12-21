# `src/r2s2r/real2sim/assembly/`

Assemble world packages and bind them to stations.

- **Module:** ① Build worlds (Real2Sim), layer 4

## Purpose

Builds a world package from a scene layer, a station layer and QC results, and binds it to a station.

## Put here

- World package assembly (OpenUSD, aligned with SimReady).
- Station binding.
- Pre-checks: scale, table registration, dual-arm reachability, initial penetration.
- Object start poses registered from RGB through the calibrated cameras.
- Built-in object assets from simple geometry.

## Do not put here

- Robot-body transforms (joints, wrist cameras) → the robot package under `stations/`.

## Rules

- Each transform is defined in exactly one place: robot body in the robot package; robot base and external cameras in the station layer.

## Imports

- May import: Layers 1–3: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators`, `r2s2r.policies`.
- Must not import: Other stage modules (`r2s2r.collect`, `r2s2r.train`, `r2s2r.deploy`) and layer 5.
- Inside `r2s2r.real2sim`: may import `importers`, `calibration` and `capture`; must not import `qc`.

## Status

[Static station](static_station.py) authors frozen inspection scenes with a measured wrist carrier and optional Isaac rendering. See the [input and output conventions](../README.md#single-arm-ur-snapshot).

[`mujoco_catalog.py`](mujoco_catalog.py) verifies the selected download before [`mujoco_object.py`](mujoco_object.py) exports rigid USD products as MuJoCo free bodies. The exporter checks the compiled mass, inertia and mesh bounds. See [object conversion](../../../../manifests/README.md#convert-objects-to-mujoco) for usage and material limits.

V1.0: required; reachability and penetration pre-checks are not written yet. Other files here: `__init__.py`, `station_layer.py` (the station record `r2s2r.world_station/v0` from a calibration, the robot descriptions and the simulation config, and its OpenUSD layer: robots at their calibrated bases with drive gains as the only physical values written, the config's overrides of how their visual materials look, calibrated cameras, the table with its outline, the floor and the panels around it), `primitives.py` (a built-in box asset with rounded edges), `silhouette.py` (hull silhouettes of objects standing on a support, object masks, and the two NumPy optimizers of the pose fits), `registration.py` (object start poses from RGB: the front camera's fit, then static wrist close-ups from before anything touches the object; the rules are its docstring), `camera_sync.py` (a wrist camera's time offset to the joint feedback, from the table's texture), `world.py` (the task file `r2s2r.world_task/v0`; the episode's world composed from station, assets and start poses; the robustness variants), `collect_export.py` (exports split robot, scene, mount and standalone object/container assets into the `inspatio.assets/v2` + `inspatio.mounts/v1` layout for Stage-2 collection), `collect_robot.py` (the arms of a rigid station calibration as an existing collection checkout's robot files, in its layout and robot frame: kinematics URDFs in its link and joint names, `robot.json`, `camera_rig.json`, its tool frames checked against the description, and its manifest's digests; the checkout's robot USD is left as it is).

The phone workflow fits two or more annotated views to calibrated anchors in `photo_station.py`. `photo_assets.py` builds textured cartons and rigid open bins with segmented walls and handle openings. The exporter packages source attribution and data-only constructor aliases. It remaps joint endpoints and preserves their world-space rest frames when it moves rigid bodies.

### Single-product authoring

The [inspection script](reconstruction_studio.py) runs inside Blender. You may use this script
under either [Apache-2.0](../../../../LICENSE) or [GPL-3.0-or-later](LICENSE-GPL-3.0).
This choice applies only to the script. Install Blender separately.

The [asset reconstruction guide](../../../../docs/asset_reconstruction.md) describes the input
brief, design approval and Blender inspection workflow. Each stage publishes a checkpoint
with the preceding record's digest and a manifest of its own files. A design board uses
six color views in row-major order (front, right, back, left, top, bottom). An optional
full-width third row carries flat print artwork. Design review binds these source views to
the exact approved board. Blender model inspections use four separate renders (front, side,
top and beauty). Both the whitebox and
the material pass use the same measured dimensions and camera width. The material pass
checks that the rendered mesh preserves the reviewed whitebox geometry.

### Registered photos on a fitted surface

Use the [complete product Harness](../qc/product_harness.md) to turn a fitted section profile or an existing model and registered photos into a tested product set. The standalone baker below supports individual appearance investigations.

`r2s2r world photo-atlas --spec "$SPEC" --out "$RUN/texture" --isaac-python "$USD_PYTHON"`
projects operator-supplied foreground masks and pinhole-registered JPEGs onto a fitted USD mesh.
Use a Python with OpenUSD and the project's `real2sim` extra. Paths in this JSON are relative to the spec.

```json
{
  "usd": "product.usda",
  "mesh": "/Product/Appearance",
  "size_px": 1024,
  "prior_srgb": [80, 57, 44],
  "views": [
    {
      "photo": "view.jpg", "mask": "foreground.png",
      "K": [[900, 0, 320], [0, 900, 240], [0, 0, 1]],
      "T_optical_asset": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0.5], [0, 0, 0, 1]]
    }
  ],
  "panels": [{"view": 1, "normal": [0, 0, 1], "min_cos": 0.5}]
}
```

Supply undistorted images, an oriented metric asset, and nonoverlapping vertex or face-varying
`st` charts in the unit square. Intrinsics and masks use the oriented JPEG's native pixels.
`T_optical_asset` maps the default prim's metric frame to camera coordinates (X right, Y down,
Z forward). Optional `panels` prefer a single visible source over a signed normal region so
adjacent letters can come from one photo. The baker checks front-facing geometry, depth and the
foreground mask before sampling. It uses ICC-managed colour, discounts broad glare when an
overlapping view supports an alternative, and fills unobserved texels with the declared prior.
For a fully visible elongated product, a view may supply a unit `texture_axis` in the asset
frame. This aligns the projected silhouette widths to the mask for texture sampling. The
receipt records the P95 offset in pixels. Use the original camera registration for geometry QC.

Open `atlas/appearance.usda` beside the job. This overlay depends on the source USD and changes
only the selected mesh's appearance bindings. The source can have a bare UV mesh or material-local
`UsdPreviewSurface` shaders, including material subsets. Keep the overlay and its source together
when moving them, or package them with OpenUSD. The receipt hashes the JPEGs, masks, USD,
configuration and PNGs. The source map uses 0 for a prior, 1-based view indices for observed
texels and 255 for padding. The receipt gives both observed UV fraction and estimates weighted by
triangle area. Keep independent geometry views identified separately from photos used in the atlas.
Residual illumination, unseen print, transparent internals and absolute scale need independent
evidence. See [physical product checks](../qc/README.md#product-contact-and-grip-checks).
