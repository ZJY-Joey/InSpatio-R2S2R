# Collection maintenance

This guide is for contributors maintaining the collection pipeline.

## Before committing

```bash
tools/collect/isaac.sh -m pytest tests/unit/collect -q -p no:cacheprovider     # Always run these offline tests (about 3 s)
tools/collect/isaac.sh tests/unit/collect/sim_checks.py                        # Run in simulation after scene, action, camera or pipeline changes
```

After changing randomization code or ranges, also run `tools/collect/isaac.sh tools/collect/dr_review/review.py`. If a change affects the data, collect a few episodes through all four stages and inspect the contact sheet with `r2s2r.datasets.inspect`.

## Conventions

**Code organization**

- Keep task-specific code in the task's own directory. Put simulation logic shared across tasks in `src/r2s2r/simulators/isaac/common/`.
- Keep task-specific logic out of `collect/` and references to individual tasks out of `experts/`.
<!-- - Limit configuration inheritance to two levels. Use variants for changes in object, arm or appearance. -->
<!-- - Express object-specific differences as explicit settings or parameters. Avoid branching on object names or episode IDs. -->

**Dependencies**

- Avoid dependencies on absolute paths, network storage paths or private code. Register dependencies by role in `pyproject.toml` and `requirements/` and record their licenses in `third_party.yaml`.

**Naming and documentation**

- Use English for directory names, filenames and documentation.
- Document reproducible limitations and workarounds alongside the affected steps. See the [collection FAQ](getting_started.md#faq) for common issues.
- For a substantial change, explain the symptom, cause, options considered, implementation, verification results and outstanding issues in the pull request or the module's documentation.
- Distinguish measurements from inferences and identify anything you have yet to verify.

**Git**

- The [bundled PiPER workcell](../../stations/piper_dual/README.md#simulation-workcell) works with [public object packages](../../manifests/README.md#run-the-basket-expert-in-isaac-sim). Keep the original collection bundle, including scanned products and textures, outside Git. If you have access to that bundle, use `tools/collect/fetch_assets.py` to copy its files into the asset directory and verify them against `tools/collect/assets.sha256`.
- Keep `runs/`, `output/`, `.local-deps/` and `.venv-lerobot/` out of Git.
- Prefer a clean working tree for collection. Each run records the commit and whether the working tree had uncommitted changes. If it did, the commit alone cannot reproduce the code used for collection.

## After changing a configuration or asset

A change to the task configuration or the asset manifest changes the configuration fingerprint. The collector deliberately prevents you from resuming an older run with a different fingerprint. Create a new run directory to collect more data.

## Updating scene or robot files

The scene in `assets/scenes/workcell_sh/scene.usdc` and the robot in `assets/robots/piper_dual/robot.usdc` are independent. The simulator loads `assets/scenes/workcell_sh/mount_piper_dual.usda`, the assembly generated from `mounts.json`.

1. Edit the scene or robot file. For repeatable changes, write a short script using `tools/collect/patch_workcell_lab_look.py` (scene) or `tools/collect/patch_workcell_gripper.py` (robot) as a reference.
2. Regenerate the assembly with `tools/collect/isaac.sh tools/collect/build_mount.py`. This also updates the hashes of the scene and robot files in `assets/asset_manifest.json`. Run this step even if you only changed a mounting pose or collision exclusion pair in `mounts.json`.
3. If the arms or their mounting poses changed, export the kinematic model again with `tools/collect/isaac.sh tools/collect/export_kinematics.py`.
4. Compare the result with the upstream model using `tools/collect/isaac.sh tools/collect/compare_scene_with_upstream.py /path/to/reference/workcell.usda`. The reference workcell has exactly 13 intentional differences. Check for any unexpected changes.
5. Run both test suites above.

**When reimporting the upstream model**, first flatten it into a single file. Run `tools/collect/isaac.sh tools/collect/split_workcell.py <flattened-file>` to separate the robot and scene. The script assigns each top-level prim to one of these files. Regenerate the assembly, then reapply the task-specific changes absent from the upstream model.

| Change | How to apply it | Effect if omitted |
|---|---|---|
| White left partition and colliders for the partition and black backdrop | `tools/collect/patch_workcell_lab_look.py` | The partition is blue and the arms can pass through it |
| Basket rigid body and mass in `assets/objects/basket/shallow.usdc`, separate from the scene file | `tools/collect/patch_basket_dynamic.py` | Environment creation fails because the basket lacks a rigid body |
| Table collider and lab wood grain | No script available yet | Objects fall through the table and the surface looks different |
| Convex decomposition of the palms, finger contact material and a 20 N gripper force limit | `tools/collect/patch_workcell_gripper.py` | Grasp quality drops without an error |
| Removal of display objects from the tabletop | No script available yet | Extra blocks and bottles appear on the table |

The offline tests `test_workcell_scene_has_lab_look_and_wall_colliders` and `test_robot_has_gripper_task_layer` identify missing scene and gripper changes.

## Adding a camera

Register each camera in `CAMERA_RIGS` in `src/r2s2r/simulators/isaac/assets/robots/piper_dual/robot_cfg.py`. Specify whether it is a head or wrist camera, the camera prim used for collection and the prim that moves with it during extrinsic perturbations, including the mount and housing.

The lens sits inside the housing model. The near clipping plane cuts away the housing so the camera can see out. Moving the camera alone can bring the housing into view. Missing rig registrations trigger the occlusion check on the first reset.

## Implementation pitfalls

- **Check crash report upload settings.** Metadata may include machine information such as the working directory. After changing simulation environments, check Kit's `settings.crashreporter` against your local data handling requirements. Redact logs before sharing.
- **Launch simulation through `tools/collect/isaac.sh`.** The environment's Python interpreter alone may fail to find `isaacsim`. Modules that do not need simulation can run directly.
- **Closing the simulation app can terminate the process with exit code 0** before it prints an exception. For new simulation entry points, follow `src/r2s2r/cli/collect.py` and print the exception before calling `os._exit` with the appropriate status.
- **Isaac Lab configuration classes traverse and modify attributes on configuration objects.** Avoid `property` and frozen dataclasses in these classes. Dictionary keys must be strings.
- **The arms are existing prims in the assembly.** Set their initial poses to the base poses in the scene or a reset will move the bases to the origin. `robot_cfg.arm_cfg` already composes the root poses in the robot's `kinematics/robot.json` with the mounting pose in `mounts.json`.
- **Only one gripper joint has a drive.** The other follows through a coupling. The action term converts opening `w` into the joint targets `w/2` and `−w/2`.
- **The basket is a rigid body.** The gripper or object can move it. The collector records and replays its pose every frame, just as it does for the object. An expert that reads the basket pose only at the start can miss the basket after a bump.
- **Changing objects requires rebuilding the environment.** The collector groups episodes by the task's `scene_key`.
- **Copy images when reading them during rendering.** `r2s2r.collect.pipeline.render.capture` already does this. If you read the camera sensor directly, the CPU array shares memory with the sensor buffer and the next render will overwrite it.
- **The renderer ignores changes to lens attributes after camera creation.** Intrinsic randomization is currently unavailable.
- **Avoid reading perturbed camera poses from the sensor.** The reported pose can lag behind a change to the camera's parent prim. The record uses the values written to the scene.
- **Each stage samples the layout independently.** Both stages use the same seed, so placement events must be deterministic.
- **This version of Isaac Lab uses XYZW quaternion order.**

## Runtime environment

- Reference setup with Isaac Sim 6.2.0-rc.14, Isaac Lab 3.0.0 and one RTX 4090.
- Simulation collection uses GPU memory and rendering resources. Run collection and training on separate GPUs when possible.
