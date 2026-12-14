# Collection tools

Run the utilities in `tools/collect/` manually as needed. Use `python -m r2s2r.cli.collect` for collection itself. Tests live in `tests/unit/collect/`.

| Tool | Purpose | When to use it |
|---|---|---|
| [`tools/collect/isaac.sh`](../../tools/collect/isaac.sh) | Runs a script or module from this repository with Isaac Lab's Python. | For every command that starts simulation. |
| [`tools/collect/fetch_assets.py`](../../tools/collect/fetch_assets.py) | Copies the original scenes, objects and textures from a private source into `assets/` under the asset root. Verifies each hash against `assets.sha256`. Use `--check` for verification only. | After the first checkout or a change to `assets.sha256`. |
| [`tools/collect/export_kinematics.py`](../../tools/collect/export_kinematics.py) | Exports both arms' kinematics from the robot USD for the expert's forward and inverse kinematics. | After changing `robot.usdc`. |
| [`tools/collect/build_mount.py`](../../tools/collect/build_mount.py) | Builds the composed USD layer for the scene and mounted robot from `mounts.json` and updates manifest hashes. | After changing `mounts.json`, the scene or the robot. |
| [`tools/collect/split_workcell.py`](../../tools/collect/split_workcell.py) | Splits a flattened workcell USD into separate robot and scene files. | After reimporting an upstream model. |
| [`tools/collect/compare_stages.py`](../../tools/collect/compare_stages.py) | Compares two USD files by prim and attribute without modifying either file. | To verify that splitting and recomposing a stage preserved its contents. |
| [`tools/collect/verify_lerobot.py`](../../tools/collect/verify_lerobot.py) | Loads the dataset with the official LeRobot library to check compatibility. | After changing the dataset writer or before delivering a dataset. |
| [`tools/collect/expert_eval/`](../../tools/collect/expert_eval/) | `offline` runs planning without simulation. `physics` makes one attempt per episode in simulation, categorizes failures and checks for basket movement and pauses. `summarize` merges shard results. `diagnose` inspects one episode. Results go to `runs/expert_eval/`. | To check planning and execution success rates after changing the expert, placement ranges or assets. |
| [`tools/collect/dr_review/`](../../tools/collect/dr_review/) | Enables each randomization term in turn, renders images, reads back physics parameters and compares the results with a reference. | After changing randomization code, ranges, scene assets or the Isaac version. |
| [`tools/collect/compare_scene_with_upstream.py`](../../tools/collect/compare_scene_with_upstream.py) | Compares the scene and mounted robot with the reference workcell one prim at a time. Read-only. | After an upstream model update or after reimporting or editing the scene or robot. |
| [`tools/collect/patch_workcell_lab_look.py`](../../tools/collect/patch_workcell_lab_look.py) | Sets the left baffle to white and adds colliders to the left baffle and black curtain. | After reimporting the upstream scene. |
| [`tools/collect/patch_basket_dynamic.py`](../../tools/collect/patch_basket_dynamic.py) | Makes the basket a rigid body with a mass of 0.25 kg so it can move on contact. | After reimporting the original static basket. |
| [`tools/collect/patch_workcell_gripper.py`](../../tools/collect/patch_workcell_gripper.py) | Applies convex decomposition to palm colliders, assigns finger contact materials and sets the gripper force limit to 20 N in the robot file. | After reimporting the upstream model. |
| [`tools/collect/export_gripper_collision.py`](../../tools/collect/export_gripper_collision.py) | Exports each gripper component's collider hull from the robot USD in the tool center point (TCP) frame. The expert uses these hulls for collision checks during grasp planning. | After changing `robot.usdc`. |
| [`tools/collect/import_ood_textures.py`](../../tools/collect/import_ood_textures.py) | Imports tabletop and basket textures and wall images for appearance OOD evaluation. Updates the texture catalog and manifest hashes. | Before the first appearance OOD evaluation with `r2s2r eval`. |
| [`tools/collect/import_rich_textures.py`](../../tools/collect/import_rich_textures.py) | Downloads the PBR textures listed for `pick_place_basket_train_rich_dr` from Poly Haven or imports a local copy. Updates the texture catalog and manifest hashes. | Before the first `pick_place_basket_train_rich_dr` collection run. |

Run these commands from the repository root in a configured simulation environment. Read the [environment setup and license instructions](getting_started.md#environment-setup) first.

## Download individual object packages

[`r2s2r assets fetch`](../../manifests/README.md#object-packages) downloads the paper's 32 objects from Hugging Face by default. Add `--source ms` for ModelScope. Select individual objects with `--ids obj_000767 obj_000578`, or download the full catalog of 1,218 objects with `--subset all`. Use `--subset train` for the 22 training objects and `--subset ood` for the 10 held-out simulation objects. Keep the original ZIPs and pass the same selection and directory options to `r2s2r assets verify` for offline verification.

Public objects use anonymous IDs. The collection manifest `assets/asset_manifest.json` also describes the workcell and the objects' physical and collision properties. To use public objects with the bundled PiPER workcell, follow the [basket expert guide](../../manifests/README.md#run-the-basket-expert-in-isaac-sim). The `fetch_assets.py` and `import_object_ood.py` tools described below each require their own authorized input format. Neither accepts a directory of standalone object downloads directly.

## isaac.sh

```bash
tools/collect/isaac.sh tools/collect/export_kinematics.py              # Run a script
tools/collect/isaac.sh -m r2s2r.cli.collect status --run runs/demo   # Run a module
tools/collect/isaac.sh -m pytest tests/unit/collect -q -p no:cacheprovider  # Run tests
```

The script checks the caller's `OMNI_KIT_ACCEPT_EULA` setting and leaves it unchanged. Once the check passes, the script calls `isaaclab.sh -p` and adds `src/`, the repository root and `.local-deps/` to `PYTHONPATH`. The launcher defaults to `/workspace/isaaclab/isaaclab.sh`. Set `ISAACLAB_SH` to use a different path.

## export_kinematics.py

```bash
tools/collect/isaac.sh tools/collect/export_kinematics.py
```

This script reads the USD joint frames of both arms in `assets/robots/piper_dual/robot.usdc` and writes the following files.

- `assets/robots/piper_dual/kinematics/left.urdf` and `right.urdf` contain only links, joints and limits. They omit meshes.
- `assets/robots/piper_dual/kinematics/robot.json` contains the root and base poses of both arms in the robot frame, joint limits, the TCP definition and each link's pose at zero joint angles. The tests use those link poses to check forward kinematics. To obtain poses in the scene frame, apply the mounting transform from `mounts.json`.

The expert cannot import simulation libraries, so it uses these static files for inverse kinematics (`collect/experts/planning/kinematics.py`). The robot configuration also reads both arm root poses from `robot.json`. After changing the robot USD, follow these steps.

1. Rerun this tool.
2. Update the hashes of the changed files in `assets/asset_manifest.json`.
3. Run `tests/unit/collect/test_offline.py` to verify the hashes and check that the exported forward kinematics agree with the USD.

## verify_lerobot.py

The dataset writer works independently of `lerobot`. Read the result with the official library to confirm compatibility. Since `lerobot` pulls in a second copy of PyTorch, keep it out of the Isaac environment. Create a dedicated, Git-ignored `.venv-lerobot/` under the repository root before first use.

```bash
uv venv --python 3.12 --python-preference only-managed .venv-lerobot
uv pip install --python .venv-lerobot/bin/python "lerobot==0.3.3" "av>=14.2,<15"
```

Then verify the dataset.

```bash
.venv-lerobot/bin/python tools/collect/verify_lerobot.py output/demo --backend pyav
```

The tool checks metadata, loads frames one at a time, compares states and actions against Parquet and decodes video frames. It lists any problems and exits with a nonzero status on failure.

Use `lerobot` 0.3.x for LeRobot v2.1 datasets. Version 0.4 and later use v3.0. Keep `av` below 15. The `--backend torchcodec` option requires FFmpeg 4 through 7 on the host.

## dr_review/

```bash
tools/collect/isaac.sh tools/collect/dr_review/review.py                  # All cases and 20 camera samples, a few seconds to 20 seconds
tools/collect/isaac.sh tools/collect/dr_review/review.py --quick          # Only baseline, combined and baseline-repeat
tools/collect/isaac.sh tools/collect/dr_review/review.py --only light-warm_left decor-2
tools/collect/isaac.sh tools/collect/dr_review/review.py --sweep 100      # Sample 100 camera settings
tools/collect/isaac.sh tools/collect/dr_review/compare.py runs/dr_review  # Repeat checks without starting simulation
tools/collect/isaac.sh tools/collect/dr_review/review.py --update-reference   # Run all cases and replace the reference after an intentional change
```

Exit status 0 means all checks passed. Each case resets the environment once and renders a static scene without running the expert or stepping physics. The review uses `pick_place_basket_train`, the biscuit box (`Capture_RI_023`) and seed 6900.

### Files

| File | Purpose |
|---|---|
| `cases.py` | Defines 41 base cases covering the baseline, six tabletop textures, four lighting setups, zero to three decorations, strong lighting, enhanced surfaces, imaging, five placement regions per arm, camera extrinsics and intrinsics, blur and JPEG compression, mass, friction, center of mass, combined effects, restoration and four same-seed repeats. The extra `camera-sweep` cases perturb cameras across multiple episode IDs. |
| `review.py` | Starts the simulator, configures each case, resets, renders three cameras, reads back physics parameters, writes `review.json` and calls `compare.py`. |
| `compare.py` | Runs the checks below without starting the simulator. |
| `reference/sampled_values.json` | Stores settings and samples for 61 cases, excluding images and machine-specific paths. Generated by `review.py --update-reference`. |

### Output

The default output directory is `runs/dr_review/`. Use `--out` to change it. Keep the results out of Git.

| File | Contents |
|---|---|
| `sheet.jpg` | Contact sheet for visual review. Each row shows one case through the head, left wrist and right wrist cameras. |
| `images/<case>-<camera>.jpg` | Full-size image with imaging perturbations applied. |
| `review.json` | Settings, sampled randomization values, physics readbacks, image standard deviation and pixel differences from the baseline for each case. |
| `checks.json` | Results for each check. |

### Checks

| Category | Criteria |
|---|---|
| Images | No camera produces a black or uniform image in any case. |
| Physics | Disabled terms retain the original asset values. The mass scale is 0.80–1.25. Static and dynamic friction share one multiplier of 0.70–1.40 across all collision shapes. Restitution is 0–0.15. The center of mass shifts by at most 3 mm per axis. |
| Reproducibility and restoration | Same-seed repeats produce identical samples and readbacks. After all randomization is disabled, the mean pixel difference from the baseline is below 3. RTX denoising alone can contribute 1–2. |
| Appearance | Appearance cases change the image. Decorations have neither rigid bodies nor colliders. |
| Reference comparison | For each case, compare settings and sampled layouts, appearance, cameras and imaging against the reference with a relative tolerance of 1e-5. Include world pose readbacks in camera rows. Exclude local camera prim poses and absolute file paths. Physics terms use Isaac Lab's own random numbers, so check only their ranges. A field present in the reference but missing from the current run counts as a mismatch. The tool flags new cases without a reference. |

**Use the reference to detect unintended sampling changes.** After refactoring or moving code, a match means the same seed produced the same sampled values. Use the range checks and images to judge whether those values are appropriate.

**After intentionally changing ranges, random streams or cases**, expect the comparison to fail. Rerun with `--update-reference`. The tool replaces the reference only after all internal consistency checks pass. Inspect `sheet.jpg`, then commit the updated reference with the code. Follow the same procedure if upgrading Isaac changes the camera readbacks.

After updating the reference, run the review independently without `--update-reference` and inspect `checks.json`. When reviewing camera perturbations, check each full-size image in `images/` for housings that block the lens. Numerical comparisons alone cannot detect every obstruction.

## compare_scene_with_upstream.py

This read-only tool compares the scene and mounted robot against the reference workcell, prim by prim. It prints the differences in a few seconds without modifying files or starting simulation.

**When to run it.** Compare the stages after an upstream model update, after reimporting or editing the scene or robot files, or if you suspect a mismatch in the arms, camera calibration or mounting pose.

```bash
# Compare the entire scene
tools/collect/isaac.sh tools/collect/compare_scene_with_upstream.py /path/to/reference/workcell.usda

# Restrict the comparison to one or more path prefixes
tools/collect/isaac.sh tools/collect/compare_scene_with_upstream.py /path/to/reference/workcell.usda /World/LeftRobot /World/RightRobot
```

Pass the upstream entry file `workcell.usda` as the first argument. Keep the adjacent `model_v1/` directory with it. The local reference is the composed file `assets/scenes/workcell_sh/mount_piper_dual.usda`. The comparison strips the local robot's extra `/World/Robot` level, so supply path prefixes in the upstream namespace.

**Compared attributes.** The tool fully composes both stages and compares world poses, mesh vertices, camera lens attributes (focal length, aperture, aperture offsets and clipping range), joint attributes (frames, axes, limits and drives), mass and inertia, collider settings (enabled state, approximation, contact materials and filtered pairs) and material bindings. The tolerance is 1e-7 for poses and 1e-6 for everything else.

**Reading the output**

- The first lines report the prim counts and the branches containing prims found on only one side.
- Each `differs [field] path: …` line describes a difference. The arrow points from the upstream value to the local value.
- The last six checks report whether each relative pose agrees. They compare the right arm base relative to the left, each wrist camera relative to its `link6`, the head camera relative to the left arm base and the tabletop relative to each arm base.

**Expected result.** The common prims should have exactly 13 intentional task-specific differences. These cover two palm convex decompositions, four finger contact materials, two gripper force limits, three colliders (tabletop, baffle and curtain) and two materials (left baffle and tabletop). All six relative poses should agree. Investigate any other difference.

## patch_workcell_lab_look.py

This tool gives `scene.usdc` the lab's appearance by applying a white material to the left baffle. It adds static colliders to the left baffle and black curtain, then updates the scene hash in `asset_manifest.json`. Repeating the patch leaves the result unchanged.

**When to run it.** Run it after reimporting the upstream scene, which has a blue left baffle and no colliders on the baffle or curtain. The current scene already includes this patch.

```bash
tools/collect/isaac.sh tools/collect/patch_workcell_lab_look.py
```

Changing the asset manifest changes the task configuration hash. You cannot resume runs planned with the old hash.

## patch_workcell_gripper.py

This tool applies three task-specific changes to `robot.usdc`.

| Component | Upstream | Patched | Effect without the patch |
|---|---|---|---|
| Palm colliders on both arms | Convex hull | Convex decomposition into 64 hulls | A single hull fills the palm's recess and triggers contact before the object touches the palm. |
| Four finger colliders | No material, default friction 0.5 | Contact material with static friction 0.7, dynamic friction 0.55 and restitution 0.05 | The object slips more easily. |
| Maximum drive force of each main gripper joint | 10 N | 20 N | With one drive and a mimic joint, each finger gets only about 5 N. |

The tool updates the robot file and its hash in `asset_manifest.json`. Reapplying the same patch leaves the result unchanged. Rerun `tools/collect/build_mount.py` after patching.

**When to run it.** Run it after reimporting the upstream model. The current robot file already includes this patch.

```bash
tools/collect/isaac.sh tools/collect/patch_workcell_gripper.py             # Patch the configured robot file
tools/collect/isaac.sh tools/collect/patch_workcell_gripper.py example.usdc   # Patch only the specified file for testing, leaving the manifest unchanged
```

If the task configuration hash changes, create a new run directory and rerun `plan`.

## build_mount.py

The tool reads the scene's `mounts.json` and generates `mount_<robot>.usda`. This layer includes the scene as a sublayer, references the robot at `/World/Robot`, sets its mounting pose and records the prim pairs that should have collisions disabled after mounting. The tool also updates the hashes of files in the scene and robot directories in `asset_manifest.json`. It takes a few seconds and does not start simulation.

**When to run it.** Rebuild the layer after changing `mounts.json`, the scene or the robot, and when mounting a robot in a new scene.

```bash
tools/collect/isaac.sh tools/collect/build_mount.py --scene workcell_sh --robot piper_dual
```

For a non-identity mounting transform, the tool also moves the world anchors of the fixed joints that hold both arm bases in place. World coordinates do not automatically follow the root prim. This step keeps the anchors and link positions consistent in the file. Isaac Lab places the bases at the configured initial arm poses on reset. In testing, the bases reached the expected positions even without this adjustment. A changed task configuration hash prevents resuming existing runs.

## split_workcell.py

This tool splits a flattened workcell USD into separate robot and scene files. It moves prims without changing their values. The `ROBOT_PRIMS` and `SCENE_PRIMS` lists at the top of the script assign each top-level prim to one file. An unlisted prim raises an error. The only relationship allowed across the split is collision filtering between the table and the bases. The script removes this relationship from the scene and prints it. Record it under `no_collision` in `mounts.json`.

**When to run it.** Run it after reimporting and flattening the upstream workcell. The split files' descriptions omit the source filename.

```bash
tools/collect/isaac.sh tools/collect/split_workcell.py /path/to/flattened/workcell.usdc
tools/collect/isaac.sh tools/collect/build_mount.py
```

## compare_stages.py

This read-only tool compares two fully composed USD stages one prim and attribute at a time. It requires exact equality. Use it to verify that splitting and recomposing the workcell preserved the original values.

```bash
tools/collect/isaac.sh tools/collect/compare_stages.py /path/to/flattened/workcell.usdc "${R2S2R_ASSET_ROOT:-$HOME/.cache/r2s2r/collect2-assets}/assets/scenes/workcell_sh/mount_piper_dual.usda" --moved /World/Robot=/World
```

The option `--moved NEW=OLD` maps prims under `/World/Robot` in the second file to their namesakes under `/World` in the first file. The tool exits with status 1 if it finds differences.

## Offline checks for scene and robot files

The following tests in `tests/unit/collect/test_offline.py` catch missing task-specific patches after a reimport and mismatches between the composed layer and the mount record. These problems can degrade rendering or grasping without raising a runtime error.

| Test | Checks |
|---|---|
| `test_workcell_scene_has_lab_look_and_wall_colliders` | The left baffle is white, the tabletop uses the lab wood grain and the curtain is black. All three have colliders. |
| `test_robot_has_gripper_task_layer` | Both palm colliders use convex decomposition with 64 hulls. All four finger colliders have contact materials with static friction 0.7, dynamic friction 0.55 and restitution 0.05. Both main gripper joints have a maximum force of 20 N. |
| `test_robot_and_scene_files_are_independent` | Neither file references the other or targets prims in the other file through relationships. |
| `test_mount_file_matches_record` | The composed robot root transform and filtered collision pairs match `mounts.json`. Both arm root poses in `robot.json` match the robot file. |

```bash
tools/collect/isaac.sh -m pytest tests/unit/collect -q -p no:cacheprovider                       # All offline tests
tools/collect/isaac.sh -m pytest tests/unit/collect -q -p no:cacheprovider -k "scene or robot or mount"     # Focus on scene, robot and mount tests
```

If the first test fails, run `tools/collect/patch_workcell_lab_look.py`. For the second, run `tools/collect/patch_workcell_gripper.py`. For either of the last two, run `tools/collect/build_mount.py`.

## patch_basket_dynamic.py

```bash
tools/collect/isaac.sh tools/collect/patch_basket_dynamic.py
```

The original unpatched `assets/objects/basket/shallow.usdc` has five collision boxes (a floor and four walls) and no rigid body, so it stays fixed in simulation. This tool applies a rigid body to the basket root prim, sets its measured mass of 0.25 kg and updates the hash and `mass_kg` in the asset manifest. The physics engine derives inertia and center of mass from the collision boxes. The patch preserves their plastic material with static friction 0.5, dynamic friction 0.4 and restitution 0.05.

You can rerun the patch. To change the mass, edit `MASS_KG` at the top of the script and rerun it. Verify the result with `tools/collect/isaac.sh tests/unit/collect/sim_checks.py check_container_dynamic`.

## import_ood_textures.py

The simulation Environment OOD task `pick_place_basket_train_appearance_ood` samples tabletop, wall and basket textures for every episode and draws an RGB color independently for each light. Evaluation uses the training objects and only the `random` mode. The first reset checks all textures and stops with a list of missing names if any are absent.

Choose one of these asset preparation methods before planning episodes.

```bash
# Download eight tabletop and six basket textures and use local wall backgrounds
tools/collect/isaac.sh tools/collect/import_ood_textures.py "$WALLS_DIR"

# Copy an imported table_textures directory from another machine and import it offline
tools/collect/isaac.sh tools/collect/import_ood_textures.py --from-dir "$TABLE_TEXTURES_DIR"

# Use the original two-directory command if you have all the source images
tools/collect/isaac.sh tools/collect/import_ood_textures.py "$SURFACES_DIR" "$WALLS_DIR"
```

- **Online download.** The tool verifies the SHA-256 hashes of 14 color maps. It converts four Poly Haven tabletop textures from 4K diffuse JPEGs to 512×256 PNGs. It preserves the original files for the other four tabletop and six basket textures from ambientCG and 3d.freegameui.net. See [the importer](../../tools/collect/import_ood_textures.py) for each image's source, hash and roughness.
- **Wall backgrounds.** Supply six JPG or PNG images in `WALLS_DIR` with the names `bindery`, `ceramics`, `radio`, `linen`, `tea` and `printshop`. Each image should show the left, rear and right walls unfolded in that order, with widths of 3.15, 3.60 and 3.15 m and a common height of 3.30 m. Use equal horizontal and vertical pixel density. The tool crops the left and rear wall textures to the workcell dimensions. Each episode uses one of the six pairs and leaves the workbench and wall geometry unchanged.
- **Offline mirror.** Use an imported `assets/scenes/workcell_sh/table_textures/` directory containing `catalog.json` and the 26 evaluation textures. The tool reads only the entries for this task. The 10 unchanged color maps must still pass SHA-256 verification. For the four resized tabletop PNGs, the only valid reference hashes are those generated locally from verified originals. Source labels and hashes provided by the mirror cannot establish permission to redistribute the files.
- **Source image directory.** For each of the four Poly Haven tabletops, supply `<name>/albedo.jpg` or `<name>/albedo.png`. Optional inputs are `roughness.jpg` or `roughness.png` in each texture directory and `surfaces.json` at the root. The tool preserves upstream attribution when the original digest matches its records. If verification fails, it records the source and license from `surfaces.json` only as `declared_source` and `declared_license`. Use the names and original extensions listed in `IMAGES` for the remaining 10 files. The tool checks their SHA-256 hashes during import.

The tool marks newly imported local wall images and unverifiable color maps as `NOASSERTION`. Some older mirrors omit `source` and `license` from wall entries, and the importer preserves those omissions. Both cases mean the license is unverified. Check the source and permissions for each file before distributing images.

The tool writes textures to `assets/scenes/workcell_sh/table_textures/` under the asset root and updates `catalog.json` and `asset_manifest.json`. The code repository does not distribute these evaluation images.

The task configuration hash includes the asset manifest hash. Rerun `plan` for any run planned before the import. The command `tools/collect/fetch_assets.py --check` will report changes to `catalog.json` and `asset_manifest.json`. Repeating the import with the same inputs writes the same content.

## import_object_ood.py

Use `fetch_assets.py` to prepare the base assets first. Set `RELEASE_DIR` to an authorized product release directory containing `assets/asset_manifest.json` and `packages/<SKU>.zip`.

```sh
python -m tools.collect.import_object_ood "$RELEASE_DIR"
```

The tool verifies 10 objects against the [Object OOD list](../../src/r2s2r/tasks/pick_place_basket/__init__.py), keeps the base models wherever names overlap and adds the remaining models and textures. The import updates the asset manifest and can be repeated. Use `fetch_assets.py --check` only on the base bundle before importing.

## import_rich_textures.py

Choose one source. For an offline import, set `TEXTURE_DIR` to the local mirror before running the second command.

```bash
tools/collect/isaac.sh tools/collect/import_rich_textures.py                       # Download the listed textures from Poly Haven
tools/collect/isaac.sh tools/collect/import_rich_textures.py --from-dir "$TEXTURE_DIR"  # Import a local copy offline
```

The collection task `pick_place_basket_train_rich_dr` uses 275 Poly Haven PBR textures (CC0) for the tabletop, walls and basket. These textures are absent from the `fetch_assets.py` bundle and are kept out of Git. The repository includes only the list in `src/r2s2r/simulators/isaac/assets/scenes/workcell_sh/rich_textures_lock.json`. It records each texture's name, use and category. The `table` set has 161 textures and the `wall` set has 116, with two used in both. The importer stores the maps in the scene's `table_textures/pbr/<name>/` directory under the asset root.

| Option | Behavior |
|---|---|
| No options | Query the Poly Haven API for each listed texture. Download the 1K color map and any available roughness, OpenGL normal and metallic maps. Skip textures already in the asset directory, so rerunning after an interruption downloads only the missing ones. |
| `--from-dir <dir>` | Copy files offline from a local mirror. The directory or its `pbr/` subdirectory must have one folder per texture, named after that texture. Each folder contains `diffuse.jpg` and optionally `roughness.jpg`, `normal_gl.jpg` and `metallic.jpg`. You can use another machine's imported `table_textures/pbr/` directly. |
| `--workers <N>` | Set the number of concurrent download threads. The default is 12. |
| `--force` | Download textures again even when already present. |
| `--refresh-lock` | Reselect textures from the current Poly Haven catalog and rewrite the list. This changes the texture set used by the task. Commit the updated list with the change. |

The importer performs three steps.

1. Save the maps as JPEGs (`diffuse.jpg`, `roughness.jpg`, `normal_gl.jpg` and `metallic.jpg`). Resize images whose longest side exceeds 1024 pixels to a maximum side of 1024.
2. Write each texture to `table_textures/catalog.json`, including its color map, mean roughness, map paths, use, category, source and license.
3. Update the hashes for this directory in `asset_manifest.json`.

On failure, the tool lists the affected textures and reasons and exits with a nonzero status. Successful entries remain in `catalog.json`. Rerun to fill in the missing textures. At runtime, the first reset reports an error listing any missing tabletop or wall textures from the lock file.

The [Poly Haven asset license](https://polyhaven.com/license) covers the assets, and the [API terms](https://polyhaven.com/our-api) cover API access. The lock file pins only texture names, uses and categories. The importer re-encodes the maps when saving them, so files may differ across machines or import dates. After a direct download, the tool records SHA-256 hashes for the full set of maps in the local catalog. Subsequent runs preserve the Poly Haven and CC0 labels only when every map matches its recorded digest.

Use `--from-dir` to copy the same maps between machines. This option requires an existing local lock file and cannot be combined with `--refresh-lock`. The tool accepts files from mirrors or older caches that lack locally recorded download hashes and marks their license as `NOASSERTION`. A normal rerun keeps these files. Use `--force` to download fresh copies from upstream. When updating an older catalog for the first time or importing on a new machine, changes in provenance records can change the configuration hash even if the images are identical.

The lock file excludes the tabletop and basket textures used for appearance OOD evaluation (`APPEARANCE_OOD_TEXTURES` and `APPEARANCE_OOD_BASKET_TEXTURES`). The selection step excludes them, and `tests/unit/collect/test_rich_dr.py` independently checks for overlap.

The task configuration hash includes the asset manifest hash. Rerun `plan` for runs planned before the import. The command `tools/collect/fetch_assets.py --check` will report changes to both `catalog.json` and `asset_manifest.json`.
