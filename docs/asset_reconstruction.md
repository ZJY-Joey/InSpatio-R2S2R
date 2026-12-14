# Reconstruct a single product

`r2s2r world reconstruct` records how one set of source images and measurements became a reviewed GLB and a tested engineering USD. The image tool and modeler can vary between orders. A reviewer approves the design board before modeling and the whitebox before the material pass.

For tabletop sets with registered photographs, collision surfaces and grasp criteria, see the [product harness](../src/r2s2r/real2sim/qc/product_harness.md).

For a batch, give each product its own order directory and one modeler responsible for its revisions. Separate orders can run in parallel. The coordinator supplies the source brief, routes design and whitebox outputs to a reviewer, and schedules native tests once the engineering inputs are ready. The CLI records each decision against the files reviewed. At handoff, retain the approved shipment or the failed trial with its reason. Record human appearance sign-off separately when it is part of the delivery agreement.

## Model selection and traceability

The CLI does not select or require a particular language model, image model or provider.
It exports an image request and a modeling assignment. The operator chooses the tools.
Design registration requires a call ID. It compares the submitted prompt and the ordered
reference digests with the frozen request. Modeling records identify the worker,
run and event. These checks cannot establish which backend model served a request.

For a reproducible comparison, keep the requested model and settings with the order.
Record the model and version reported by each tool alongside the original call log.
If the tool does not report a version, mark it unknown. A tool name alone does not identify
its backend model. These notes are optional and do not affect the technical verdict.

## Set up the authoring environment

From a source checkout, use Python 3.12 for the reference authoring environment. Install Blender separately for the whitebox and material passes. The native stations use an Isaac Sim installation on a simulation host.

```sh
uv venv --python 3.12
. .venv/bin/activate
uv pip install -e ".[real2sim]" usd-core==26.11 -c requirements/real2sim.txt
r2s2r world reconstruct --help
```

Set `BLENDER_BIN` to the Blender executable if it is outside your PATH. Set `R2S2R_ISAAC_PYTHON` to the simulator's Python launcher on the native host. Keep source material, orders and results in your working directory. Record the repository commit alongside the job when handing it to another operator.

## Measure the object

Report width, depth and height in that order, in millimetres. Each measurement needs a source and a working tolerance.

| Intake route | Required evidence files in the brief |
| --- | --- |
| `web` | `page` contains the product listing or its saved citation. `dimensions` records dimensions and their source for this exact model and edition. |
| `ply` | `scan` is the original PLY. `selection` identifies the reviewed points. `dimensions` contains the resulting measurement. Include a projection of the selected instance among the references. |
| `capture` | `measurements` records the physical measurements or their calculation from photographs. Keep original views, orientation and scale evidence. |
| `repair` | `prior` identifies the previous asset revision. `feedback` identifies the defects and requested changes. `dimensions` records the scale used for the revision. Open a new job directory. |

For measured capture, save a plan such as the following in `measure-plan.json` and run `r2s2r world reconstruct measure capture measure-plan.json > measurements.json`. Here the three axes were measured directly.

```json
{
  "tolerance_mm": 1,
  "axes": {
    "W": {"basis": "direct_measurement", "source": "caliper, across front", "mm": 80},
    "D": {"basis": "direct_measurement", "source": "caliper, front to back", "mm": 45},
    "H": {"basis": "direct_measurement", "source": "ruler, base to top", "mm": 120}
  }
}
```

A photographed axis uses `basis: scaled_photo`, a named `view`, two `endpoints_px` and the height `above_board_mm` of their common measurement plane. The corresponding entry in `views` supplies `photo`, `focal_px`, `board_size_mm` and four `board_corners_px` in the order (0,0), (width,0), (width,height), (0,height) on the oriented photo. Inspect the reported reprojection error before using the result. An inferred axis needs `basis: inferred`, a `reason` and either a value in `mm` or a measured `from_axis`.

For scans, run `r2s2r world reconstruct measure ply object.ply selection.json > dimensions.json`. The selection supplies the original `scan_sha256`, `mm_per_unit`, `tolerance_mm`, three orthonormal `axes` for width, depth and height, and either `vertex_indices` or a pair of XYZ `bounds` in the original PLY frame. Check that the selected scan covers both ends of each reported dimension.

## Freeze and approve the design

For each new order, select the physical state and freeze the overall width, depth and height in that state before image generation. For each axis name the source photograph, measurement record or specification, its `source_type` (`measured`, `manufacturer`, `photo_estimate` or `inferred`), and the working tolerance in millimetres. Specify either `target_mm` or an inclusive `range_mm` with lower and upper bounds. Cite the reasoning for estimates and inferred dimensions. If a handle, seal or other feature projects beyond the body, name it in `protrusions` and supply a separate `body` with the same three axis records as `overall`.

For the carton below, place the brief beside the named input files. Order the references by their intended use. The harness freezes that order and generates a six-view template from the overall envelope. Front and back use W × H, left and right D × H, top and bottom W × D. All six use one pixel scale with space for margins. For an overall interval the template uses its midpoint, or the corresponding nominal value in `dimensions_mm` if supplied. When a part projects beyond the body, each view gives both overall and body pixel spans at that same scale. For a body interval it uses the midpoint of the portion that fits the overall span. Each interval and its tolerance remain available during review and model inspection. Orders already frozen by previous releases retain their original request and references.

```json
{
  "asset_id": "sample-carton",
  "route": "capture",
  "body_type": "rigid",
  "print_layout": "none",
  "dimension_basis": {
    "state": "closed with both end flaps seated",
    "protrusions": null,
    "overall": {
      "W": {"target_mm": 80, "source_type": "measured", "source": "caliper across front", "tolerance_mm": 1},
      "D": {"target_mm": 45, "source_type": "measured", "source": "caliper across side", "tolerance_mm": 1},
      "H": {"target_mm": 120, "source_type": "measured", "source": "ruler at standing edge", "tolerance_mm": 1}
    }
  },
  "references": ["front.png", "side.png"],
  "evidence": {"measurements": "measurements.json"},
  "prompt": "Preserve the folds and the unprinted finish of the carton."
}
```

### Transparent shells and liquid

For a product that requires Isaac glass, add `glass_parts` to the brief before `prepare`.
The modeler receives this declaration with the assignment. Agree on the geometry paths
and units first. Each key names one visible geometry prim or nonempty material face
subset in the finished USD. For an engineered GLB, append the converted prim path
below the visual default prim to `/<rigid root>/NativeAppearance/Visual`. Check the
converter's actual paths if the source uses duplicate names or multiple materials.
For an existing authored USD use the paths under its default prim.

This example uses illustrative optical priors for a bottle and a separate liquid volume.
Record the source of the values with the order evidence.

```json
{
  "glass_parts": {
    "/Bottle/NativeAppearance/Visual/Shell": {
      "glass_ior": 1.57, "glass_color": [0.96, 0.99, 1.0], "depth": 0.035,
      "frosting_roughness": 0.07, "thin_walled": false, "preview_opacity": 0.2
    },
    "/Bottle/NativeAppearance/Visual/Liquid": {
      "glass_ior": 1.333, "glass_color": [0.80, 0.35, 0.12], "depth": 0.024,
      "frosting_roughness": 0.05, "thin_walled": false, "preview_opacity": 0.55
    }
  }
}
```

Use a refractive index above one, positive attenuation depth in metres, RGB channels,
roughness and preview opacity in [0, 1], and a boolean thin-wall flag. Separate labels
from the shell by mesh or material subset. A GLB's alpha mode alone never selects a glass
part. `engineer` binds a dedicated OmniGlass shader and a UsdPreviewSurface to each
declared part. It refuses to replace an existing glass visual without a declaration.
An incorrect path or optical specification needs a new order revision.

Inspect the USD against the photos and the GLB during appearance review. The GLB views
show the original converter output. The USD views include the specified optical materials.
Both submission and delivery verify the effective bindings and optical values. The final
crate carries the declaration and shader connections. Isaac supplies `OmniGlass.mdl` at runtime.

### Check a reconstruction against photographs

For a first bottle trial, photograph the same bottle from the front, back, side and above
at an angle. Keep the liquid level, cap, lighting and camera settings fixed. Record the
dimensions separately and reserve another oblique view for inspection. Keep this view
out of the modeling references and textures. Compare the modeled outline, fill height,
label placement and refraction against the reserved photo at a matched camera pose.
The image and modeling steps require their own tools and reviews. Repacking an existing
USD tests asset transfer only. To isolate a material change, keep the GLB, geometry,
camera and lighting fixed across the two runs.

### Write the printed-product brief

Give the following task to the brief author with the original photos in upload order, the target item, dimensions and any previous revision. Complete it before calling `prepare`.

1. Confirm that the photos show the same item and packaging edition. Set aside conflicting references. Inspect the object's shape, openings, label boundaries and any visible seams. Choose `wrap` for continuous decoration, `carton-net` for a folding box or `labels` for separate patches.
2. Inspect the front, right, back, left, top and bottom. In `face_observations`, record each face's `coverage` as `full`, `partial` or `unseen`. For each visible region record its zero-based `reference` index, `region`, `print_status` and `details`. A single oblique photo may show regions on several faces. A label whose small type is illegible is still `printed`: record its position, extent, colors and visible motifs. Use `blank` only for a region the photo shows to be unprinted. Use `unknown` for an observed region whose print status is unclear, and an empty observations list for an unseen face.
3. For each incomplete face, describe the proposed `completion`, its physical or visual `basis` and the details that remain `unknown`. For proposed print, fill in `inferred_print[face]` with the missing `region`, the `layout` and the intended `content`. For example, a front label that visibly turns around the side of a jar supports continuing its border at the same height. Locate the missing arc and describe what should occupy the space inside that border. Respect exposed windows, openings and confirmed bare regions. With `source-only` artwork, record the missing evidence and leave undocumented print unresolved.
4. Write the observations and proposed artwork in English. Include the following rendering instruction in the existing `prompt` field, alongside any directions for selecting the item:

   > Reproduce photographed regions first. Enhance their clarity while preserving visible lettering, colors, motifs, label boundaries and confirmed unprinted surfaces. Keep unreadable text indistinct. Apply each proposed completion only to the named area outside the photographic coverage. Show that same area in its corresponding object view and in the flat artwork, with matching orientation, extent and neighboring edges.

5. When new photos arrive, open a new revision and combine the same-edition references. Replace or trim earlier proposals wherever the new photos show that region. Carry forward proposals for the remaining gaps. Omit `inferred_print` entries for fully documented faces. Let `prepare` derive `print_face_sources` from photographed regions marked `printed`.

### Prepare the order

```sh
r2s2r world reconstruct prepare brief.json work/carton
r2s2r world reconstruct image-request work/carton > request.json
```

Send the exported prompt and ordered references to the image tool. Keep its call ID, original call log and unedited output. For registration, transcribe the submitted prompt into `prompt` and the paths of the files actually sent, in upload order, into `referenced_image_paths` in `actual-arguments.json`. Relative paths resolve from that file. The harness compares the prompt and each file's digest to the frozen request.

Before opening a new order, confirm the selected physical unit keeps its shape during the intended manipulation. Set `body_type` to `rigid`. Exclude flexible units such as pouches, films and loose textiles. A rigid closed container can be selected as the unit when its contents are outside the order.

Choose `wrap` for continuous surface decoration, `carton-net` for a folding box, `labels` for discrete printed patches, or `none` for an unprinted unit. The layout describes the printable surface. It applies to decoration printed directly on an object as well as its packaging.

### Printed units

Record the areas actually visible in the ordered references. For instance, a brief with a single photograph of the front can contain the following fields:

```json
{
  "print_layout": "wrap",
  "face_observations": {
    "front": {
      "coverage": "full",
      "observations": [
        {"reference": 0, "region": "front label", "print_status": "printed", "details": "A white label with a yellow border and a dark wordmark."}
      ]
    }
  }
}
```

Use `partial` when only part of a face is visible. Each observation names its zero-based photo index, region, print status (`printed`, `blank` or `unknown`) and visible details. One photo can support several faces. Omitted faces remain unseen. Include legible lettering, exposed material and the edges of any printed patches in the observations. The first documented printed region on each face supplies its primary reference for review.

The image request describes one physical object carrying a single complete print design. It places the six orthographic views in a three-column grid, front, right and back in the first row, then left, top and bottom in the second. The third row unfolds the same artwork, preserving the orientation, seams and extent of the printed surfaces. For a new single-photo order, the photos and their observed regions supply the design evidence. The brief author can specify a supported continuation for each missing area using the task above.

The default `artwork_policy: plausible` permits inferred artwork on missing portions. Legible product claims and values must come from the references. For exact source artwork, choose `source-only` and obtain additional same-edition views as needed. Open a new revision when the evidence changes.

Send the exported request to the image tool once and register its original output:

```sh
r2s2r world reconstruct register-design work/carton CALL_ID actual-arguments.json board.png
```

### Review and release to modeling

For a scaled order, inspect `board_check` in the design record before sending the board for approval. Panel and foreground boxes use absolute pixels with an exclusive right and bottom edge. The check compares the visible envelope with the frozen overall dimensions and compares repeated projections of each physical axis. Each foreground span allows at least two pixels of edge uncertainty. The drawing allowance is 3% for measured or manufacturer dimensions and 6% for photo estimates or inferred dimensions. An absolute span also allows its declared physical tolerance. Comparing two views includes both contour errors. A connected region that crosses a crop by more than two pixels at both foreground thresholds requires repair. The report records both overflow measurements. A weak edge alone, a canvas-edge contact or an unstable silhouette calls for a visual check.

The pixel check measures visible extents. Compare the source and board for small parts such as a foil seal and for the contents of the flat print. A clean measured envelope can still contain a missing detail.

If the sheet needs another full generation, open the correction from the failed job:

```sh
r2s2r world reconstruct retry-design work/carton
r2s2r world reconstruct image-request work/carton/correction > retry-request.json
```

Register the new call in the returned job. The correction inherits the ordered evidence and measurements. A reviewer can attach a semantic finding with `--review finding.json` containing the exact `board_sha256`, a `code` (`missing_part`, `wrong_state`, `orientation` or `artwork`) and a concrete `detail`. Each defect can prompt one further full-board call after the first board. Reopening the correction returns the same job. Only the first worker exporting its corrective image request receives a dispatch. On interruption, check the image tool's call log. Recover its output if sent, or use the saved `image-dispatch/request.json` if the call never started. If that defect persists, inspect the source or calibrate only the affected views.

```sh
r2s2r world reconstruct calibrate-design work/carton/correction edits.json
```

The edits file identifies the source `board_sha256` and maps each affected face under `views` to an absolute `source_box_px` and `target_box_px` in the same panel. Boxes use exclusive right and bottom edges. Select the complete silhouette including any protrusions. The command saves a child job with the source board hash and edit coordinates, measures the derived PNG again and leaves its approval to the reviewer. For missing source pixels or a missing printed seal, obtain source-backed detail before approval.

Read the design registration result for the required checks, panel bounds, asset ID and hashes. Inspect the original photographs, the six object views and, for printed units, the flat artwork. Check the same physical unit, orientation, scale, seams, openings and exposed material. Look for corresponding interior details across each missing printed span, including continuity at the joins. Resolve artwork that only repeats the front, leaves an intended printed area empty, adds unsupported factual copy, or fails to match across views.

Record `decision: approved` and the actual review's `user_message_ref`, `asset_id`, `board_sha256`, `design_record_sha256` and required `checks`. For photographed print, supply a distinct `print_regions_px[face]` box in the review board's flat-art row. For each face listed in `print_review_faces`, supply `inferred_print_regions_px[face]` with a `view` box and a `flat` box around the same identifiable detail. Each box is `[left, top, right, bottom]` in board pixels, measured from the top left with exclusive right and bottom edges. The pixel check detects visible detail. The reviewer determines whether it matches and whether the artwork fits the physical surface.

```sh
r2s2r world reconstruct approve-design work/carton approval.json
r2s2r world reconstruct modeler work/carton > assignment.json
```

Use the assignment's approved board and source references when fitting the artwork to the model.

## Model in Blender

At the start of modeling, copy the assignment's complete `binding` into a receipt with `schema: asset.modeling-receipt/v1`, `event: modeling.started` and the actual `worker_id`, `run_id` and `event_id`. Use the approved board and original photos to build the model at measured scale. Export each stage as a self-contained GLB with embedded buffers and images.

```sh
r2s2r world reconstruct modeler work/carton --receipt start.json
r2s2r world reconstruct preflight work/carton
r2s2r world reconstruct whitebox work/carton whitebox.glb
r2s2r world reconstruct accept-whitebox work/carton whitebox-review.json
r2s2r world reconstruct material work/carton colored.glb
```

Inspect the front, side, top and beauty renders in the job's `whitebox` directory against the approved board. Record `asset_id`, `decision: approved`, the review reference in `user_message_ref` and the whitebox record digest in `whitebox_sha256`. The material pass checks the measured dimensions and the reviewed geometry. Use `status JOB` to inspect progress. A changed board, geometry or approval belongs in a new revision.

## Exercise and deliver the engineering USD

The engineering asset needs a rigid default prim, measured or justified mass and inertia, and contact geometry for the intended task. Author the physics base and any custom fixture in metres, Z up and kilograms. The engineering and physics stations check these units when mounting the source. Given a rigid physics base with a dedicated visual prim, the engineering command mounts the accepted material model and writes `engineering/candidate/model.usdc`. Substitute the actual prim path from the base. An existing authored USD can also be tested directly. Before submitting an engineering job to a GPU queue, run the OpenUSD collider check on the same base and dependencies the worker will use.

```sh
r2s2r world reconstruct check-colliders base.usda /Carton/Visual
r2s2r world reconstruct engineer work/carton base.usda /Carton/Visual --out engineering
candidate=engineering/candidate/model.usdc
r2s2r world reconstruct station local --asset-id sample-carton --usd "$candidate" --workcell workcell.json --out trials
r2s2r world reconstruct station appearance --asset-id sample-carton --model work/carton/material/model.glb --usd "$candidate" --out views
r2s2r world reconstruct submit work/carton --usd "$candidate" --local trials/result.json --appearance views/result.json --review visual-review.json
r2s2r world reconstruct deliver usd "$candidate" shipment --job work/carton
```

- For the standard tabletop, omit `scene` from the workcell JSON and set `table_top_z_m` to zero. Supply the asset's 4×4 `default_pose` in world coordinates and its local support points in `hull_m`. The station uses metres and Z up. For a custom fixture, set `scene` to the USD path relative to the JSON and `support_prim` to the mounted collision prim, for example `/Workcell/Support`. Set `table_top_z_m` to its surface height.
- The local station tests placement, tilted drop and angular response. Use `--container` when the task calls for enclosing the standard 30 mm sphere with 5 mm clearance below the rim. The receipt's `containment_probe_fit` reports which outer spans make that criterion impossible, including the 1 mm enclosure tolerance. A large enough outer span still requires a usable cavity and both simulation trials. If the probe conflicts with the intended use of a shallow vessel, retain the failed trial and agree a task-specific test for a new revision.
- The local v2 receipt records the maximum absolute support gap over the last 60 steps and the minimum enclosure and rim clearances for each probe trial. The station and `submit` check the contact pairs and measured limits, including at most 1 mm of drift, 1 degree of rotation and 2 mm of support gap in the final window. Each axis must have less than 2% relative angular velocity error and less than 2 µm of centre-of-mass displacement error.
- `submit` saves the original local receipt as `local-evidence.json` in the order. Keep it with `submission.json`. Both `status` and `deliver usd --job` verify its SHA-256 and recheck the measurements. For an older order that stored only the digest, repeat `submit` with the original inputs. A v1 non-container receipt can be checked using the final gap and recorded tail verdict, but the full window cannot be reconstructed. A v1 container receipt lacks measured clearances. Rerun `station local --container` and use a new revision if the order already has a submission.
- When the task specifies a collision trial, run `station impact --scene scene.json --assets ASSET_DIRECTORY --out impact` and pass `--impact impact/result.json` to `submit`. The scene freezes the body prims, positions, rotations, simulation timing, striker trajectory and file digests. Each body uses `ASSET_DIRECTORY/<asset_id>/asset.usdc` and its local dependencies.
  Supply a three-component position and a proper 3×3 rotation for each body. For a push, the horizontal unit vector `striker_direction_xy` sets both the face orientation and the direction of travel. It defaults to `[1, 0]`. The impact verdict records contact with a target. Inspect the trajectory separately for any task-specific displacement requirement.
- Inspect the six matching GLB and USD views in `views`. In `visual-review.json`, identify the `asset_id`, `reviewer`, review `reference`, `decision: approved` and `appearance_sha256` (SHA-256 of the reviewed `views/result.json`).
- Compare each face against the Blender material views or the source photographs as well. Both RTX views use the same glTF converter. For plain triangles without UVs the converter adds per-corner coordinates to prevent black faces in Kit's glTF shader. Textured meshes need their original UVs. If a previous conversion lacks `st` for that shader, run `engineer` again in a new output directory and repeat the trials and review for the new USD.
- For a separate visual-to-contact-surface inspection, run `r2s2r world asset-surface --usd "$candidate" --out surface --isaac-python "$R2S2R_ISAAC_PYTHON"`.
- The approved shipment contains `model.usdc`, its asset-specific resources and `usd-merge.json`. Move the directory as a unit. Materials that use built-in Kit MDL shaders resolve those shaders from the Isaac Sim installation. To register the delivered object for world assembly, use the existing `r2s2r world object --usd` command. See the [object importer](../src/r2s2r/real2sim/importers/README.md).
- The object record stores one contact material. All enabled colliders must share its binding, which can be inherited or point to a dedicated material scope outside the object. If an older registration used prior friction values despite an authored binding, register the shipment again before composing the world or exporting collection assets.
- Keep shader networks inside the model or in a dedicated top-level material scope. For a custom MDL file, use a self-contained text module with supported standard-library imports and literal paths relative to the module for textures, light profiles and measured scattering data. Delivery copies these files and checks their contents after relocation. Dynamic resource paths, tiled filename patterns, third-party module imports and unrecognized string expressions require a different export.
- Using `deliver usd` on its own creates a portable USD package. Include `--job` when shipping a reviewed order so the command verifies the submitted USD and all its dependencies.
- To merge an existing product overlay, pass its `isaac.usda` or the product directory as the source. Explicitly selecting a base `model.usdc` used by a sibling overlay is rejected. If textures are shared across products, pass their common asset root with `--root`. The command writes one USDC layer and copies the required resources to a new product directory, rebasing texture paths for relocation. It removes only the unshared legacy PET MaterialX fallback that duplicates the preview inputs alongside OmniGlass. The receipt lists removed paths in `removed_legacy_dielectrics`. Other MaterialX networks remain intact. A collection-wide manifest and checksum lock belong to the collection release.

Keep the order, native station directories and original review records together for audit. On a host with the authoring dependencies, pytest, Blender and Isaac Sim, run `python -m pytest -q tests/e2e/test_reconstruction.py` to exercise the documented commands on a generated carton with test approvals.
