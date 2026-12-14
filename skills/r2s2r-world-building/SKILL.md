---
name: r2s2r-world-building
description: Build the simulation world of a recorded episode with `r2s2r world` and check it against the recording. Covers importing a robot description unchanged, object assets (built-in boxes or any external single-object USD), the station layer from the station calibration (`calibration.json`) with its table outline, surroundings and robot looks, registering object start poses from RGB, composing the world, replaying the recorded commands in Isaac Sim, the independent audit against the real final state, the robustness variants, and the real-against-rendered check and video. Use when assembling or reviewing a world, adding a robot, an object or a task to it, tuning how a robot or a station looks in the render, debugging a replay that fails its audit, or reading an audit or robustness report. Also covers authoring and reviewing single-object USDs from uncalibrated photos.
---

# World building (r2s2r world)

Turns a calibrated station, a robot description, object assets and a recorded episode into a simulation world, replays the episode's recorded commands in it, and checks the result against what really happened. A world is used only after that check (the replay audit) passes.

Read [the directory conventions](../r2s2r-directory-conventions/SKILL.md) before changing code. The code lives in `src/r2s2r/real2sim/importers/` (what comes from outside: calibration, robot description, object assets), `src/r2s2r/real2sim/assembly/` (station layer, RGB registration, world), `src/r2s2r/real2sim/qc/` (replay, audit, comparison, the Isaac Sim watchdog) and `src/r2s2r/cli/world.py` (the commands). Every command prints one JSON report on stdout. The station calibration itself is the other skill: [station calibration](../r2s2r-station-calibration/SKILL.md).

## Hard rules

1. **The robot's description and its physics are never modified.** The URDF is imported as it is, and neither it nor the USD made from it is edited. The only physical values written onto the robot are the position-drive stiffness and damping of its joints, from the station's simulation config. No changed kinematics, geometry, colliders or masses, no guessed link masses, no added mimic joints, no changed collider types. A defect in a vendor mesh is reported with a picture, not patched.
2. **Looks are overrides, kept apart from physics.** How the robot's visual materials look may be overridden in the station layer (`station.usda`) from `robot.looks` of the simulation config: diffuse colour, roughness and metallic of the surface shader, nothing else. Nothing is written into the robot's files. Look values are fitted to real pixels, not guessed (see "Robot looks"). The other appearance work touches objects, the table texture, the configured surroundings and the cameras' colour response.
3. **A gripper's recorded motion never places an object.** Object poses come from RGB through the calibrated cameras. Gripper commands only bound time windows.
4. **Untouched frames only.** The wrist-camera refinement uses frames from before anything touches or moves the object, with the camera at rest. The rules and their numbers are the docstring and the constants of `assembly/registration.py`; they were fixed before any result was looked at. Tightening one is allowed; relaxing one to rescue an episode is not.
5. **Never relax an audit threshold to make a replay pass.** A borderline replay is reported as failed, with its numbers. A threshold changes only for a reason that holds for every episode, in the task file, and the report says so.
6. **A failed replay is a finding, not a tuning target.** Stop and report the cause. Do not change drive gains, friction, masses or poses until the audit passes.
7. **Single-frame check before anything long.** Render one frame (`world compare` without `--replay`) and look at it before replaying episodes.
8. **Isaac Sim runs headless, under the watchdog**: a time limit to come up, a limit for the whole job, one retry. Do not start a desktop session for it and do not change the machine's power settings.
9. **Nothing starts next to another GPU job.** The watchdog refuses while any process computes on the GPU: on a shared machine that process may be serving a policy to a real robot. `--allow-busy-gpu` is the operator's explicit decision; never add it on your own.
10. **Physical values carry their source.** Mass and friction are priors unless measured; records say which.
11. **Worlds, traces, renders and videos stay out of git.** Large artifacts go to Hugging Face / ModelScope with a `manifests/` entry.

## Inputs

| Input | Default source | Notes |
|---|---|---|
| Station calibration | `calibration.json` of `r2s2r piper solve` (`r2s2r.piper_station_calibration/v0`) | Only the rigid default model. The diagnostic file with joint offsets is refused, and so is a robot description other than the one the calibration was solved with (sha256). |
| Robot description | The vendor URDF, one per arm or one for all | Joints, fingers and finger collision geometry are read from it. |
| Simulation config | `stations/<station>/simulation.json` (`r2s2r.station_simulation/v0`) | Base link, how a gripper opening maps to finger joints, the tool point, drive gains with their source, physics rate, camera keys, table (friction, optional outline), optional surroundings and robot looks. |
| Object assets | One folder per object | `r2s2r world object` makes them. |
| Task file | Yours (`r2s2r.world_task/v0`) | Which objects, how each is found in RGB, audit thresholds. |
| Episode | A LeRobot v2.1 dataset | Rows per arm: joints base first, the gripper opening in metres last. |

What is read from `calibration.json`: `arms.<arm>.T_world_base`, `cameras.front.T_world_camera`, `cameras.<arm>.T_<wrist link>_camera`, every camera's `intrinsics` (distortion must be zero) and `inputs.urdf.sha256`. The world frame is the calibration's: the table top is z = 0, z points up. The wrist link's name is read from the file.

`--legacy-rig` reads an older rig file instead of `calibration.json` (`robot_bases.<arm>`, `cameras.top.T_world_optical`, `cameras.<arm>_wrist.T_<link>_optical`, intrinsics under `profiles.vga`). It exists to reproduce recordings made before the station calibration existed; do not use it for new work. `--native-streams` likewise reads an episode's commands and feedback from a sidecar (`vectors.npz`, `alignment.json`) with each stream's own times, for such recordings.

## Workflow

Isaac Sim is the user's own installation. Steps marked *Isaac* start it headless through `--isaac-python <python.sh>` (or the environment variable `R2S2R_ISAAC_PYTHON`). The other steps need `uv pip install -e ".[real2sim]"` (NumPy, OpenCV, PyAV, PyArrow) and no simulator.

### 1. Robot (*Isaac*)

```sh
r2s2r world robot --urdf <vendor URDF> --out work/robot --isaac-python <python.sh>
```

Isaac Sim's URDF importer with its defaults, except: fixed base, every link kept, force drives with position targets. `--package NAME=DIR` tells it where a `package://NAME/...` mesh path points. The report's `usd` is the robot USD; `work/robot/import.json` records every setting.

- A mesh the description names but the importer cannot find is only a warning in the job's log, and the robot comes out without that geometry: read the log (`work/robot/job-robot.log`) after the first import. A vendor repository may keep its meshes in a submodule. The reference arm's description names two packages: `--package agx_arm_description=<clone>/agx_arm_description` (the arm's meshes are in its submodule `agx_arm_urdf`: `git submodule update --init`) and `--package realsense2_description=<clone>/realsense2_description` (the wrist camera's mesh).

### 2. Objects (*Isaac*)

```sh
r2s2r world object --box 0.049 0.049 0.049 --name block_a --colour 0.47 0.03 0.02 \
  --mass 0.06 --friction 0.9 0.8 --source prior --out work/objects/block_a --isaac-python <python.sh>
r2s2r world object --usd <asset>.usd --name carton --mass 0.31 --source weighed \
  --friction 0.5 0.4 --out work/objects/carton --isaac-python <python.sh>
```

One object, one folder: the USD and `object.json` (`r2s2r.object_asset/v0`). An external USD is the object as its default prim, in metres, z up; it is referenced and read, never rewritten, and every layer's sha256 is recorded. What it authors (rigid body, colliders, mass, friction) is used as it is. What it lacks is added in the world's own layer from the record (convex-hull colliders on its meshes) and marked with its source. The record also holds the hull points of the asset's geometry, which registration and the audit use instead of opening the USD.

### 3. Station (*Isaac* for the USD)

```sh
r2s2r world station --calibration solved/calibration.json --urdf <vendor URDF> \
  --robot-usd <the usd that `world robot` reported> --simulation stations/piper_dual/simulation.json \
  --out work/station --isaac-python <python.sh>
```

Writes `station.json` (`r2s2r.world_station/v0`: everything later steps read) and `station.usda`: the robots at their calibrated bases with the config's drive gains, the cameras with the factory intrinsics at their calibrated poses, a table slab whose top is the calibrated plane. `[ARM=]PATH` gives one file for all arms or one per arm.

- `--table-image` rectifies an image of the empty table, taken by the fixed camera, into the table's texture. Whatever lies or stands on the table in that image is flattened into it, calibration boards included: take the image with the table empty. A textured table top is matte, because the photograph already holds the table's highlights.
- Isaac Sim's importer offers a robot's physics as variants and, depending on its version, selects none; the station layer then selects the asset's own PhysX variant. Nothing else about the robot's physics is chosen here.
- The station layer models the robots, the cameras, the table, a floor and the panels the config lists. Anything else (curtains, fixtures, cables, things on the floor) is not modelled, so the views differ from the real ones wherever those show.

#### Table outline and surroundings

Without an outline the table is a slab of `table.size_m` centred between the arm bases. A slab larger than the real table takes everything the fixed camera sees beyond the table's edges into its texture: a partition next to the table comes out flat on the table, and the floor shows where the real view has a wall or a curtain. Give the real outline and say what is around it:

```json
"table": {"frame": "bases", "corners_m": [[-0.5, -0.1], [0.5, -0.1], [0.5, 0.9], [-0.5, 0.9]]},
"surroundings": {
  "floor_rgb": [0.01, 0.01, 0.01],
  "panels": [{"foot_m": [[-0.5, -0.1], [-0.5, 0.9]], "height_m": 0.5, "rgb": [0.5, 0.5, 0.5]}]
}
```

- `table.corners_m`: four corners, counter-clockwise seen from above; the texture's top edge runs from the first to the second. `table.frame` says in which frame they and the panels' feet are given: `"world"` (the calibration's, the default) or `"bases"`: the origin midway between the arm bases, x from the first arm's base to the last one's (arms in name order), y a quarter turn counter-clockwise from x seen from above. A table bolted to the arms keeps its outline in the `bases` frame whatever world frame a calibration session chose; for the reference station it is the frame of `stations/piper_dual/station.json`.
- Measure the outline on images through the calibration: the pixels on the table's edge, intersected with the plane z = 0. An edge no camera sees is an assumption; say so in the config's notes.
- `surroundings.floor_rgb` is the colour (linear RGB) of the floor below the table, which stands in for whatever is behind the table in the views; `surroundings.panels` are upright rectangles from the floor to `height_m` above the table along a foot line, for a partition or a wall. Both are matte, and pictures only: nothing collides with them.
- A wall belongs to a room, not to a station. `stations/piper_dual/simulation.json` gives the reference station's table outline and a dark floor and lists no panels, as `station.json` lists no walls. Keep the panels of your room in a copy of the config for your own station and pass that copy with `--simulation`; fit a panel's colour to the fixed camera's pixels as the robot looks are fitted.
- `lights.dome` and `lights.panel` set how bright the room light and the two panels above the table are.

#### Robot looks

An imported description often looks unlike the real robot: a vendor's meshes carry placeholder colours, and an importer gives every part the same roughness. `robot.looks` overrides that in the station layer without touching the robot's files or its physics:

```json
"robot": {"looks": [
  {"prim": "*/forearm/forearm/*", "diffuse": [0.01, 0.01, 0.02], "roughness": 0.5},
  {"prim": "*/forearm/forearm/*", "material": "tube_*", "diffuse": [0.12, 0.23, 0.25], "roughness": 0.3, "metallic": 0.0}
]}
```

- A rule selects visual materials of the imported robot: `material` is a pattern for the material's name, `prim` a pattern for the material's path below the robot (shell-style, case-sensitive; one that is missing selects everything). It sets any of `diffuse` (linear RGB), `roughness` and `metallic`, each within 0..1. Rules apply in order: a later rule wins. A rule that selects nothing on any robot is an error; the station report says how many materials each rule changed per arm (`prims.robots.<arm>.looks`).
- Only `UsdPreviewSurface` materials can take a look. A part that is an instance is made an ordinary prim in the station layer first, because nothing can be changed inside an instance. That and the three surface inputs are all the station layer writes for a look.
- The names and paths are those of the importer's output: list the materials of the robot USD once (any USD viewer, or a few lines of `pxr`) before writing rules.
- **Fit the values to real pixels.** The procedure used for the reference station, with poses for which real frames exist (the calibration captures are enough: joints and three views each):
  1. Render those poses (`world compare`, or one render job for all of them).
  2. Give every material group its own pure hue through `robot.looks` and render once more: that picture says which pixels belong to which group.
  3. Per group, compare the real pixels (taken back through the camera's colour response) with the rendered ones, both in linear light, and move the diffuse colour by the gap divided by what the hue render says the image changes per unit of diffuse colour. A group seen on too few pixels keeps what it has.
  4. Render a few roughness values and keep, per group, the one with the smallest difference on that group's pixels.
  5. Accept on poses that were not used for fitting: `check.json` reports `robots` per camera (pixels, mean absolute difference after the response, mean real and rendered colour).
- Fitted values are what these cameras record, white balance included, just as the table texture is. They are not measured reflectances, and a dark part can end at the lower bound without matching a camera's black level.

### 4. Task file

```json
{
  "spec": "r2s2r.world_task/v0",
  "final_state": "single_stack",
  "objects": {
    "block_a": {
      "asset": "objects/block_a",
      "cue": {"kind": "hsv", "hue": [[-1, 10], [172, 181]], "min_saturation": {"front": 95, "wrist": 95}},
      "fit_scale": true
    }
  },
  "audit": {}
}
```

- Objects are listed in the order they are drawn for the robustness variants: keep it fixed.
- A cue says how an object is found in an image. `hsv`: OpenCV hue ranges and a saturation threshold per camera role. `mask_files` (`"pattern": "masks/{camera}/{frame:06d}.png"`): masks made by any segmenter, for objects a colour does not single out (printed boxes). A frame without a mask is skipped; an object without a mask for every front frame keeps its front-camera pose, because its first move cannot be ruled out.
- `fit_scale` lets the front-camera fit measure the object's size. Use it to size a built-in box (take the median over episodes), not to rescue a wrong asset.
- `grasp` and `audit` override `GRASP_DEFAULTS` and `AUDIT_DEFAULTS` of `assembly/world.py`. An unknown key is an error.

### 5. Register (offline)

```sh
r2s2r world register --station work/station/station.json --task work/task.json \
  --dataset <dataset> --episodes 0 4 8 --out work/register
```

Per episode `poses.json` (start poses), `reference.json` (the real final state) and pictures to look at: `start-front.jpg`, `wrist-<object>.jpg`, `final-front.jpg`. First the wrist cameras' time offset to the joint feedback is measured on the table's texture, pooled over the episodes given (`camera_sync.json`).

- Stage 1: the front camera's start frame gives every object's pose on the table.
- Stage 2: static wrist close-ups from before the grasp correct it where they agree. A front camera and an arm calibrated separately can disagree by millimetres, and the gripper only has millimetres of clearance.
- Read each object's `refined`, `shift_mm`, `why_not` and `frame_tally`. An object that keeps its front estimate is not an error; the record says why.
- The final state is one frame, 0.1 s before the end: the stack's order from the image, then each object's pose at its level.

### 6. Compose (*Isaac*)

```sh
r2s2r world compose --station work/station/station.json --task work/task.json \
  --poses work/register/episode_000004/poses.json --variants \
  --out work/worlds/episode_000004 --isaac-python <python.sh>
```

`world.usda` stacks `objects.usda` (references to the assets at the registered poses) on the station layer. `--variants` adds the robustness variants, fixed before any result: `pose1`..`pose4` (every object 2 mm in its own random direction and a turn within 2 deg), `mu-25`, `mu+25`, `m-25`, `m+25` (object friction and mass 25 % down and up) and `half_step` (twice the physics rate).

### 7. Single-frame check (*Isaac* for the render)

```sh
r2s2r world compare --world-dir work/worlds/episode_000004 --dataset <dataset> --episode 4 \
  --out work/check/episode_000004 --isaac-python <python.sh>
```

`check.jpg`: per camera the real start frame, the raw render and the render after that camera's colour response; `check.json`: the numbers, with the robots' pixels on their own (`cameras.<camera>.robots`). Look at it. Objects in the wrong place, a camera looking the wrong way or a robot through the table are cheaper to find here than after an hour of replays.

- Renders use the renderer's linear tone-mapping operator, so that their output stays proportional to light and a gain per channel can stand for the camera. Isaac Sim's default operator is filmic: on the reference station it rendered the wood's blue channel at about three quarters of what its green and red channels implied, which no per-channel response undoes. A pipeline that renders the same world with another operator shows other colours than the ones checked here.

### 8. Replay and audit

```sh
r2s2r world replay --world-dir work/worlds/episode_000004 --dataset <dataset> --episode 4 \
  --out work/runs/episode_000004/nominal --isaac-python <python.sh>
r2s2r world audit --world-dir work/worlds/episode_000004 --replay work/runs/episode_000004/nominal \
  --reference work/register/episode_000004/reference.json --dataset <dataset> --episode 4
```

The replay starts both arms at their first measured row and the objects at their registered poses, lets the world settle for 0.5 s, then follows the recorded commands (zero-order hold) with gravity on. The audit shares no code with it. Its reference is the recording alone: when each gripper really held something (measured opening against commanded), and the RGB final state. Its checks: settling, each grasp holds and lifts, the final stack's order, levels and offsets, objects never held stay put, tilt, speed, sinking, joint tracking.

### 9. Robustness

```sh
for v in pose1 pose2 pose3 pose4 mu-25 mu+25 m-25 m+25 half_step; do
  r2s2r world replay --world-dir work/worlds/episode_000004 --variant $v ... --out work/runs/episode_000004/$v
  r2s2r world audit --world-dir work/worlds/episode_000004 --variant $v --replay work/runs/episode_000004/$v ...
done
r2s2r world audit --world-dir work/worlds/episode_000004 --summary work/runs/episode_000004
```

A world that only passes with the objects exactly where they were registered has not been shown to work.

### 10. Video

`r2s2r world compare ... --replay work/runs/episode_000004/nominal` renders the replay at every real frame's time and writes `comparison.mp4` (H.264: real on top, replay below) and `metrics.json`: per frame the mean absolute difference of each view after the colour response, and per object in the front view the overlap of its real mask with its rendered label.

### Two machines

If the recordings are on one machine and Isaac Sim on another, add `--prepare-only`: the command writes its job (`job-*.json`; paths relative to the job's folder) and stops. Carry the work folder over and run `r2s2r world run <job> --isaac-python <python.sh>` there. `world compare` continues with the pictures when it is run again and finds the renders.

## Reading an audit

1. `verdict`, then `failed`: each name says which object and which check.
2. `transfers`: per real hold the object carried, the fraction of the hold with both fingers on it, the simulated lift.
3. `final_state.<object>.offset_on_object_below_mm`: simulated against real offsets within the stack. Absolute positions are reported and not gated.
4. `tracking`: joint RMSE against the measured joints; a gripper opening error during holds; the lowest fingertip point above the table, real and simulated.
5. A failure at the first grasp with everything else fine usually means the object's start pose or the gripper's contact behaviour, not the world's layout.

## Known results and limits

Measured on four recorded episodes of stacking three 49 mm blocks on the reference station. The recordings predate the station calibration, so they went through `--legacy-rig` and `--native-streams`.

- **2 of 4 episodes pass every audit check.** 3 of 4 end as the real three-level stack: the third fails one offset check by about a millimetre (16.2 mm against a 15 mm limit) and is reported as failed. The fourth loses a block at the first grasp.
- **Robustness (9 variants per episode):** the two episodes that pass get 9 of 9 and 6 of 9; the two that fail get 1 of 9 and 0 of 9. In the borderline episode every variant still builds the three-level stack, with offset errors of 15 to 19 mm against the 15 mm limit.
- **Limits behind the failures, both outside this pipeline:**
  - The old rig places the front camera and the arms about 1 cm apart in absolute terms (the wrist refinement measures 5 to 10 mm), and the gripper has 13.75 mm of clearance on each side of a block. A new station calibration should be re-tested with the same audit.
  - The gripper's contact stiffness is not identified. Free closing matches the real gripper and cannot tell a soft jaw from a stiff one; a jaw 20 times stiffer fixes the episode that loses a block and breaks the two that pass. This needs contact data, not tuning.
- **The default path** (`calibration.json`, a robot description imported unchanged, a LeRobot v2.1 episode) is covered by the unit tests on a synthetic station and by a run in Isaac Sim 6.2 on synthetic inputs: with the generic test arm the replayed arm picks a box up and stacks it, and rendered objects sit within about a pixel of where the calibrated front and wrist camera models put them.
- **The default path on the reference station** (its station calibration of 2026-12-03, the vendor description with its meshes, `stations/piper_dual/simulation.json` in a station-local copy that adds the room's partition at the table's left edge as a panel, Isaac Sim 6.2):
  - *Import and station:* every mesh found, 224 visual materials and 12 colliders per arm, no composition errors.
  - *Views against real frames:* ten calibration captures (joints known, three views each, the calibration boards lying on the table and so in its texture), six used to fit the looks and four held out. On the held-out ones the mean absolute difference after the colour response is 26 grey levels over the whole view and 23 on the robots' pixels. With a 2 m slab, no surroundings and the description's own colours it was 37 and 41. Per camera, before and after: whole view 37 to 18 (front), 42 to 32 (left wrist), 30 to 29 (right wrist); robots only 38 to 24, 44 to 16, 47 to 27. These numbers include the room's panel. The public config on its own, without a panel, has not been rendered: it differs where the partition shows, which is 5 % of the front view and a fifth of the left wrist camera's view with that arm at rest.
  - *What is left in the views:* the edges of the boards' printed pattern, where a pixel of misalignment decides (a quarter of the front view: 24 grey levels there, 8 on plain wood or paper); the floor and what stands on it beyond the table's edges, which wrist cameras see and one dark floor colour cannot be; cables; lighting that is two panels and a dome.
  - *Physics:* no real episode with objects exists yet under this calibration, so registration from RGB has not been run on it, and neither has a replay of real commands. A synthetic episode (commands from inverse kinematics on the vendor description: the right arm picks a 50 mm box off the table and puts it on another) passes the audit with 19 of 19 checks and all nine robustness variants: the grasp holds for the whole transfer, the lift is 89.9 of 90.0 mm, the box lands 0.2 mm from where it was aimed. Two built-in boxes and an external single-object USD (1.05 kg, 7 colliders, its own mass and friction) dropped from 30 mm land and stay at rest height, upright.
  - *Looks leave the physics alone:* with and without looks the composed robots hold the same 4141 physical and geometric values per arm (transforms, physics attributes, joints, drives, mesh data), and the replays are identical to the last bit.
- **Appearance on the older recordings** (old rig, a 2 m slab, no surroundings, a table texture): 23, 31 and 17 grey levels (front, left wrist, right wrist) after the colour response, mostly where the unmodelled surroundings show.
- **Precision of the RGB measurements:** the final-state reference is good to about 1 mm. Decoded pixel values differ by a few grey levels between FFmpeg builds, which moves start poses by up to 0.3 mm and the reference by up to 1 mm; a replay near a threshold can change sides for that reason alone.
- **What is not there:** the final-state model `single_stack` is the only one; built-in assets are boxes; an object whose colour does not single it out needs `mask_files`; containers have not been tried; the lights are fixed in kind and place (only their strengths are in the config), so a dark part can stay brighter than the camera shows it.

## Another robot, other objects, another task

- **Robot:** nothing in the code names a joint, a link or a camera. Write a simulation config for the station: `base_link`, the gripper's `tool_link`, `tool_point_m` and `fingers` (each movable joint below the wrist link, with its factor of the gripper opening), drive gains for every simulated joint with their source, camera keys; then, optionally, the table's outline, the surroundings and the robot looks (see the station step). Collision geometry of the finger links must be STL meshes or boxes.
- **Objects:** any single-object USD through `world object --usd`; give the mass and friction it does not author, and say where they come from.
- **Task:** a task file. A final state that is not one stack needs a new model in `qc/reference.py` and its checks in `qc/audit.py`.
- **Tests:** `tests/unit/real2sim/` runs everything except Isaac Sim on a synthetic station built around `tests/fixtures/two_finger_arm.urdf`, a generic arm whose names match no vendor's. `tests/e2e/test_world_isaac.py` (marker `isaac`) runs the commands in Isaac Sim on the same synthetic inputs.

## Individual assets from uncalibrated photos

Use this workflow to author and visually review a single object before registering it with
`world object --usd`. Keep the photos, annotations, authoring recipe and evidence in the run folder.

1. Group photos by object and physical state. Trace foreground masks and mark repeatable
   landmarks on the oriented image grid. Record a measured dimension if available. A scale
   inferred from packaging or shape is a prior.
2. Create named parts from the photos with a run-local authoring script. Use flat faces for
   carton panels, stepped sections for bottle shoulders and caps, and separate geometry for
   cavities, seams and handles. Keep the default prim in a Z-up, metre USD at its support
   plane. Record assumptions about hidden parts.
3. Estimate a pinhole camera for each image from landmark correspondences or a silhouette fit.
   Use label details to establish the orientation of round objects. Record how each camera
   was obtained and which images contributed to shape, pose and texture. Use measured
   intrinsics when available. EXIF focal length is a starting estimate.
4. Rectify printed panels with a homography. For curved parts with a UV atlas, use
   [`world photo-atlas`](../../src/r2s2r/real2sim/assembly/README.md#registered-photos-on-a-fitted-surface)
   with the registered views and masks to bake visible pixels. Preserve the
   source map and colour prior. Package the working USD and its relative textures in
   `RUN/assets/NAME/` with a single `model.usda`, `model.usdc` or `model.usd` entry.
5. Put the views in `RUN/views.json` as an array. Each entry has `photo` (orientation-normalized,
   undistorted JPEG) and `mask` (foreground mask on the same pixel grid), both relative to
   `RUN`. Include `size_px` (width, height), `K` (3 by 3 pinhole intrinsics without skew)
   and `T_optical_asset` (4 by 4 transform from asset coordinates in metres to optical
   coordinates, X right, Y down and Z forward). Use [the review helper](review_photo_asset.py)
   from the repository root in a Python environment with OpenUSD and the `real2sim` extra.

```sh
python skills/r2s2r-world-building/review_photo_asset.py prepare "$RUN" "$NAME"
"$ISAAC_PYTHON" -m r2s2r.real2sim.qc.isaac_process "$RUN/renders/product_render.json"
python skills/r2s2r-world-building/review_photo_asset.py compare "$RUN" "$NAME"
```

Inspect the photo/render crops beside `renders/phone-comparison.json` for outline, part
placement and print orientation. A photo used to fit the shape or camera provides an
in-sample silhouette comparison. Report the scope of any held-out view and the model's
unobserved surfaces. Visual review and collision or grip qualification use separate evidence.

### Check static previews at the intended pose

For both the draft and the final USD, render at the intended pose with physics disabled for
the preview. If the Isaac Sim capture loop advances physics, disable the asset's rigid body
in the preview stage's session layer. Verify that the asset's world transform at capture
matches the intended pose. Keep the released USD's physics intact.

For a tabletop preview, check the world-space bottom of the visual geometry against the
tabletop height. Inspect a side or three-quarter frame that shows the whole object from top
to base. If the base looks truncated, check the camera framing and render once with the
table hidden to isolate occlusion. Correct the preview pose or scene and render again before
judging the mesh proportions.

### Deliver products for collection

After the run-local review, deliver each collection product with
`assets/objects/products/<SKU>/model.usdc` as its sole USD entry. Use the
[pinned collection assets](../../tools/collect/fetch_assets.py) as the layout reference.
Keep the default prim in metres and Z-up, with a rigid body, mass and child colliders.
Store referenced PNGs under `assets/textures/products/` and resolve them by relative paths
from `model.usdc`. Record the source of physical values and label estimates as priors.

- Keep `UsdPreviewSurface` on the visual materials. On transparent shells and liquid, connect
  `outputs:mdl:surface` on the same material to Isaac's built-in `OmniGlass.mdl`. Remove
  superseded `outputs:mtlx:surface` and `Dielectric` shader prims.
- For a release with existing `isaac.usda` overlays, run the supplied
  `merge_isaac_into_model_usdc.py --src "$SOURCE" --dst "$OUTPUT" --base-sha256 "$SOURCE_LOCK"`
  into a fresh output root. The lock must cover the staged release. The merge must preserve
  relative texture paths, geometry and physics, remove the overlays and leave existing
  opaque USDs byte-identical. For a new product, author the final material in the crate or
  merge a temporary overlay in staging. If using `--single-dir` on a staging copy,
  regenerate the release manifest and lock separately.
- In `assets/asset_manifest.json`, register the USD path, bilingual labels, mass, collision
  bounds and hull, and default pose. Verify `collision_matches_release` against the released
  colliders. Refresh the manifest's file hashes and the release's `assets.sha256` and verify
  both against disk. Open the final crate with OpenUSD. Verify it has no sublayers or absolute
  asset references, every relative texture resolves, and both material outputs are connected
  on each transparent part. Offline OpenUSD may leave the built-in MDL unresolved.
- Render the final `model.usdc` directly in Isaac Sim. Use PathTracing with both bounce limits
  set to 8, `spp`, `totalSpp` and `clampSpp` set to 4, and the OptiX denoiser enabled.
  For an overlay migration, render before and after with the same camera, lighting and
  settings and compare pixels. Check refraction and the printed labels in the final render.

## Phone-only workcell and consumer acceptance

For sealed tabletop products, use the [product Harness](../../src/r2s2r/real2sim/qc/product_harness.md)
and its [example order](product_order.example.json). Freeze the registered phone views, fitted
geometry, prior or measured physical inputs, holdout and intended grips. Run `world product-harness`
on the whole group. Inspect the actual photo/render/relit crops, the native cooked contacts and
the required jaw sites in both variants. Hand off the `approved/` product set when it exists.
An open bin retains its inner-floor and segmented-wall workflow below.

Use a fresh evidence directory. Supply the unchanged vendor URDF and its ROS packages, recorded
factory intrinsics and tagged calibration captures, measured board definition, simulation config,
phone originals, and manually annotated phone landmarks. Keep the inputs, robot import, fitted
materials, delivery and acceptance receipts together on the simulation machine. The collector is
included in this package. Record its revision and the delivery manifest for each run.

```sh
r2s2r piper urdf-audit --urdf "$URDF" --recordings "$LEFT" "$RIGHT" --package "$ARM_PACKAGE" --package "$CAM_PACKAGE" > "$RUN/preflight.json"
r2s2r piper observe --recordings "$LEFT" "$RIGHT" --board "$BOARDS" --out "$RUN/observations.json"
r2s2r piper solve --observations "$RUN/observations.json" --urdf "$URDF" --station "$DRAWING" --package "$ARM_PACKAGE" --package "$CAM_PACKAGE" --out "$RUN/solved"
r2s2r world robot --urdf "$URDF" --package "$ARM_PACKAGE" --package "$CAM_PACKAGE" --out "$RUN/import"
r2s2r world photo-fit --annotation "$CLICKS" --calibration "$RUN/solved/calibration.json" --simulation "$SIMULATION" --out "$RUN/phone"
r2s2r world photo-assets --fit "$RUN/phone/fit.json" --out "$RUN/author-job"
r2s2r world photo-export --fit "$RUN/phone/fit.json" --urdf "$URDF" --robot-usd "$IMPORTED_USD" --calibration "$RUN/solved/calibration.json" --out "$RUN/package"
r2s2r world inspect-bundle --manifest "$RUN/package/assets/asset_manifest.json" --out "$RUN/structure"
r2s2r world photo-inspect --fit "$RUN/phone/fit.json" --manifest "$RUN/package/assets/asset_manifest.json" --annotation "$MASKS" --out "$RUN/static"
```

Set `R2S2R_ISAAC_PYTHON` to the installed simulator launcher. Each `--package` argument has the form
`name=directory`. Preserve the solve verdict, holdout residuals, cross-board errors and distal
overlays. The phone fit uses the calibrated bases and fixed lens as metric anchors. The table,
divider, products and colour samples come from the supplied photographs. Density, mass, friction,
restitution, wall thickness and hidden surfaces need separately identified assumptions.

### Annotation files

The fit JSON input has four sections.

- `views` maps view names to `file`, `sha256`, `eye_seed_m`, `target_seed_m` and `anchors_px`.
  The last field maps a landmark to image coordinates in original pixels. Use `left_base`,
  `right_base`, `head`, `near_left`, `near_right`, `far_left`, `far_right`, `divider_foot`,
  `divider_near_top` and `divider_far_top` where visible. Phone intrinsics assume square pixels,
  a centred principal point and negligible distortion.
- `station_seed_m` contains initial left/right x, near/far y, divider near y and divider height.
  Coordinates use the table plane, with x from left base to right base and y forward.
  `metric_uncertainty` describes anchor visibility and assumptions.
- `appearance` contains `samples` (view and pixel rectangle), `wood_crop` (view and pixel quad),
  `wood_span_prior_m`, `lights` (dome and panel intensities), and `backdrop` (height and overhang).
  Named colour samples include `divider`, `backdrop` and `floor`. Optional `robot_rules` select
  visual materials by prim/material pattern. Optional `fixtures` describe visible boxes with
  name, size, offset, sample and an optional head anchor.
- `assets` maps each product to `kind` (`carton` or `open_bin`), `sample`, a six-value `seed`
  (x, y, yaw in radians, length, width, height), and `points` per view. Each point is
  `[u,v,z,column,row]`, with footprint coordinates ±0.5 and z between 0 and 1. Include
  `physics` with mass in kg, static and dynamic friction, restitution, source and assumptions.
  Carton `textures` map observed faces to a view and four ordered pixels. Open-bin `shape_prior`
  specifies wall and floor thickness, corner radius fraction, bottom scale and handle width,
  lower and upper height fractions. Each solid wall segment gets a separate convex collider.

A carton face can also specify `{"sources": [...]}`. Each source names a `view` and four
`quad_px` corners in the same physical order (texture top-left, top-right, bottom-right,
bottom-left). An optional `visible_px` polygon selects the unobstructed region in the original
photo. Later sources take priority where their full interpolation footprint is visible.
The fit records source hashes, native crop dimensions for the output, and a `.sources.png`
beside the texture. Its one-based values identify the contributing photo. Zero marks a texel
filled with the sampled carton colour. Texture dimensions alone do not measure print resolution.

Dedicated phone close-ups can be listed in top-level `texture_views`. Each entry needs only
`file` and `sha256`, with a name distinct from the station `views`. Use that name as a face
source. Only the station views enter calibration, silhouette checks and the metric fit. For
fine print, photograph the entire panel nearly straight on in diffuse light, in focus, with
the box separate from the bin. Keep a line of text or a barcode in one unoccluded source
where possible. Reserve another frame for independent review at wrist-camera scale.

For an RGB JPEG face source, add `"jpeg_material": {}` to convert the embedded ICC
profile to sRGB before rectification. Untagged JPEGs explicitly assume sRGB. This option
uses the existing `photo-fit` → `photo-assets` → `photo-export` commands. The fit records
the colour transform and the USD material identifies the estimate.
Each entry in `asset_manifest.json → provenance.station_source.texture_photos` identifies a
dedicated close-up by name and SHA-256. The per-face source IDs, texel counts and correction
decisions are in `fit.json`. A fully covered face from one estimated photograph has
`r2s2r:appearanceSource = single_jpeg_estimate`. A face combining an estimate with other
photographs, raw pixels or solid fill has `mixed_photo_estimate`. A source overwritten on
every texel contributes no estimate label. Both estimate labels carry
`r2s2r:crossLightValidated = false`.

For example, merge these fields into an existing annotated station and carton. Use the
actual input digest and the four corners of that carton face in the close-up:

```json
{
  "texture_views": {"panel": {"file": "panel.jpg", "sha256": "<SHA-256 of panel.jpg>"}},
  "assets": {"carton": {"textures": {"top": {"sources": [{
    "view": "panel", "quad_px": [[32, 20], [360, 18], [361, 142], [30, 141]],
    "jpeg_material": {}
  }]}}}}
}
```

A `.near-white.png` flags rectified source texels whose three encoded channels are all at
least 250. White print can also trigger this mask, and dimmer reflections can escape it.

Two optional estimates address separate photographic effects:

- Set `"adjacent_surface": true` inside `jpeg_material` only when the strips immediately
  outside both long edges show a continuous surface of similar material. Review the four
  recorded reference polygons. The inner pair estimates a long-axis brightness gradient.
  The outer pair checks it. The maximum end-to-end correction is 0.30 EV. Inconsistent
  slopes or a failed reference check keep the ICC-converted brightness.
- `"neutral_ink_uv": [[u0,v0,u1,v1], ...]` identifies disjoint regions of presumed neutral
  white print on the rectified face. The first fits a chromatic correction, limited to
  0.20 EV per channel. At least two other regions must support it. The receipt reports
  the decision for each operation. Keep photographic originals, source hashes and masks.

Single-view reflection, absolute reflectance and cross-light fidelity stay unverified.
Keep this result labelled estimated. Qualification for a relightable base colour requires
independent real lighting observations of the same print.

Use `photo-inspect --native-photos` for small printed features and apertures. In a view where
the background is visible through a fully observed opening, optional
`apertures_px[asset][feature]` gives its outline in original photo pixels. Inspection reports
the enclosed opening's projected area, IoU and centroid error. An explicitly marked opening
with no overlapping enclosed background fails inspection. Camera registration affects these
image-space measures. Use the structural and contact checks to validate physical access.

For `photo-inspect`, each entry in `views` gives the original image file and one manually traced
`silhouettes_px` polygon per product. Save the exact annotations with the images. IoU uses visible
silhouettes, RGB and luminance residuals use the overlapping pixels. The static views are in-sample.
Inspect the RGB images and masks together. `settling.npz` contains 1000 time-stamped PhysX samples
over four seconds. The receipt reports displacement, signed support height, tilt and end speed.

#### Refine a visible bin handle

Use this for a fully visible through-hole on a straight short end of an open bin. Add
`aperture_checks[asset][feature]` beside the existing `apertures_px[asset][feature]` polygon
in that inspection view. For example, `{"end":"positive_x","tolerance_px":2}` identifies
the bin-local end and a predeclared boundary uncertainty in native photo pixels. Choose the
uncertainty from the annotation. Both the existing polygon and the registered photo SHA-256
are required. Leave obscured openings unlabelled.

Run the baseline and candidate in separate output directories. The baseline inspection can
return a failing status for the known defect and still produce its native receipt. Examine
that receipt before proceeding. Add `--aperture-annotation "$MASKS"` to the candidate
`photo-fit` command, then run the usual `photo-assets`, `photo-export` and bundle inspection.
For the candidate's `photo-inspect`, add
`--baseline-inspection "$RUN/baseline/inspection.result.json"` using the same registered
photos, annotations, layout and rendering resolution as the baseline.

The fit intersects the contour rays with the outer and inner tapered wall planes, estimates
the lateral offset, width and vertical bounds of the opening, and combines repeated observations
of the same end by their median. The opposite end retains its existing dimensions unless labelled.
The fit records the observations and annotation digest. Native inspection measures signed centre
offset and tests the centre, area and IoU against the declared uncertainty. Orange pixels in
`*-difference.png` show missing aperture and cyan pixels show excess. Paired promotion additionally
requires a positive IoU gain under axial shifts, erosion and dilation of the label, and at most
0.001 exterior IoU loss in each view. Record physical settling and consumer L1/L2 separately.
These are image-space checks conditional on the supplied camera and wall geometry.

### Verify the exported world with the packaged collector

In the Isaac Lab environment with this repository installed, point the registry at the exported bundle containing `assets/asset_manifest.json`. Use the same episode specification for the live probe, physics and rendering. The SKU must belong to the selected task; `--only` takes only the task's variant keys (`sku` and `visual_mode` for the `pick_place_basket_*` tasks).

```sh
export R2S2R_ASSET_ROOT="$RUN/package"
r2s2r collect plan --run "$RUN/episode" --task "$TASK" --count 1 --seed "$SEED" --only "sku=$SKU" visual_mode=clean
r2s2r world consumer-l1 --python "$LAB_PYTHON" --source "$R2S2R_ASSET_ROOT" --run "$RUN/episode" --out "$RUN/l1"
r2s2r collect physics --run "$RUN/episode" --max-attempts 1
r2s2r collect render --run "$RUN/episode"
r2s2r collect finalize --run "$RUN/episode" --dataset "$RUN/dataset"
r2s2r world episode-readback --dataset "$RUN/dataset" --physics "$RUN/episode/episodes/ep_000000/physics.npz" --out "$RUN/readback"
```

Sampling L1 (`acceptance_profile=sampling_live_mount_rgb_v1`) checks the loaded assets,
joint and jaw response, bilateral contact and all three cameras. Before and after the arm
motion, the live optical pose must agree with the calibrated top mount or the wrist mount
computed from measured joints and URDF forward kinematics within 4 mm and 1°. The fixed
top camera must move less than 0.01 mm and 0.01°, each wrist must rotate more than 2°, and
each RGB stream must change by more than 0.05 in mean absolute 8-bit pixel value.

In `probe.json`, `live_frame_pose` and the `live_*` motion and error fields describe the
live mount. `pose`, `position_error_m`, `angle_error_deg`, and the motion fields
`translation_m` and `angle_deg` describe the observed `Camera.data` cache.
`cache_diagnostic` records `aligned`, `stale`, `mismatch` or `unavailable`, alongside
the configured refresh flag and any read error. Only the live pose and RGB determine
the camera sampling result. Interpret earlier strict receipts under their original criteria.

L2 uses the original success function. Keep the physics trace, render replay errors, finalized
videos, independent per-column comparisons, frame timing and the decoded phase keyframes.

For a release into a container, follow the [container support check](../../src/r2s2r/real2sim/qc/README.md#container-support).
