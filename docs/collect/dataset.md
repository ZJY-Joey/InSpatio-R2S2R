# Dataset format

`finalize` exports a LeRobot v2.1 dataset. [`src/r2s2r/datasets/schema.py`](../../src/r2s2r/datasets/schema.py) defines the format. `r2s2r.datasets.writer` writes the files and `r2s2r.datasets.inspect` checks them for consistency.

## Directory layout

```text
output/demo/
├── data/chunk-000/episode_000000.parquet                                Per-frame states and actions, one file per episode
├── videos/chunk-000/observation.images.cam_high/episode_000000.mp4      One video per camera per episode
├── videos/chunk-000/observation.images.cam_left_wrist/…
├── videos/chunk-000/observation.images.cam_right_wrist/…
└── meta/
    ├── info.json                 Feature definitions, frame rate, episode count and frame count
    ├── tasks.jsonl               Instructions
    ├── episodes.jsonl            Instructions, length and variant for each episode
    ├── episodes_stats.jsonl      Per-episode statistics
    ├── stats.json                Dataset-wide statistics for normalization
    └── inspatio_episodes.jsonl   Sidecar with per-episode provenance
```

## Per-frame data

| Key | Shape | Contents |
|---|---|---|
| `observations.state.qpos` | (14,) | Measured joint state at the start of the frame |
| `action.qpos` | (14,) | Absolute joint targets issued during the frame |
| `observation.images.cam_high` | 480×640×3 | Head camera |
| `observation.images.cam_left_wrist`, `observation.images.cam_right_wrist` | 480×640×3 | Left and right wrist cameras |
| `timestamp` | (1,) | Frame index divided by frame rate |
| `frame_index`, `episode_index`, `index`, `task_index` | (1,) | Standard LeRobot indices |

Both 14-dimensional vectors use the same joint order.

| Index | Name | Unit |
|---|---|---|
| 0–5 | `left.j0` … `left.j5` | Radians |
| 6 | `left.gripper` | Meters of total opening between the two fingers, 0 to 0.1 |
| 7–12 | `right.j0` … `right.j5` | Radians |
| 13 | `right.gripper` | Meters of total opening between the two fingers, 0 to 0.1 |

- The frame rate equals the collection control rate, 20 Hz by default. Each frame spans one control period without resampling.
- At frame k, the expert observes the state before issuing the action. The controller executes that action during frame k.
- Videos use H.264 with the `yuv420p` pixel format.
- Each episode ends with a settling period of about 0.5 seconds after the expert finishes. The action stays constant during this period.

## Metadata

Each entry in `meta/episodes.jsonl` includes the variant, such as the object and visual mode, alongside the standard fields. Use it to filter episodes.

`meta/inspatio_episodes.jsonl` records the provenance of each episode, one per line.

| Field | Contents |
|---|---|
| `episode_index`, `episode_id` | Index in the exported dataset and ID assigned during collection |
| `task_name`, `spec` | Task name and episode spec, including seed, variant, successful layout attempt index and configuration fingerprint |
| `instruction` | English and Chinese instructions |
| `expert`, `attempts` | Expert entry point and number of layouts attempted |
| `success_checks` | Each success criterion and its measured values |
| `randomization` | Actual sampled values, detailed below |
| `objects`, `containers` | Asset used for each entity in the scene |
| `control_hz`, `physics_hz` | Control and physics rates |
| `phases` | Expert phase intervals as `[[phase, first_frame, end_frame], …]`, with an exclusive end frame |
| `code_commit`, `code_dirty` | Git commit at planning time and whether the working tree had uncommitted changes |

The `randomization` record contains the following fields.

| Key | Contents |
|---|---|
| `layout` | Object position and orientation in world and station coordinates, basket position and orientation, and the number of rejected samples |
| `physics` | Mass, center of mass, friction coefficients and restitution for the object and basket, read back from the physics engine |
| `contact`, `basket_contact` | Sampled `friction_scale` and `restitution` for the object and basket. The scale multiplies the asset's static and dynamic friction coefficients |
| `table_contact` | Fixed static friction, dynamic friction and restitution for the table. The `source` is `scene config` for material bound at environment creation or `scene file` for material already in the scene. Values stay the same across episodes |
| `appearance` | Table texture, intensity and color temperature of each light, decorative objects and parameters for stronger visual effects. Clean episodes preserve the original appearance |
| `camera` | Each camera's `intrinsics_px`, translation and rotation offsets, world pose at reset, and near clipping plane |
| `sensor` | Exposure, gain and noise parameters for each camera |

Keep the following conventions in mind when using camera data.

- `intrinsics_px` always contains the calibrated intrinsics in the current implementation.
- The head camera stays at `world_transform_readback` throughout the episode. USD camera coordinates point x to the right and y up, with the camera looking along −z.
- Wrist cameras move with the arms. The dataset omits per-frame wrist poses. To reconstruct them, compute the link poses from the joint angles and the kinematic model under `assets/robots/piper_dual/kinematics/`, then apply the recorded offsets.

The dataset excludes `meta/modality.json` (AGENTS.md rule 11). During training, `r2s2r.train.starvla` generates it in a local view. It splits the 14-dimensional vector into `left_joints`, `left_gripper`, `right_joints` and `right_gripper` and lists the video columns for `cam_high`, `cam_left_wrist` and `cam_right_wrist`. The mapping matches the existing InSpatio datasets, so you can use StarVLA's PiPER data configuration directly.

## Validate the dataset

Use the built-in inspector to check the dataset without installing the LeRobot library.

```bash
tools/collect/isaac.sh -m r2s2r.datasets.inspect output/demo --sheet runs/demo_sheet.jpg
```

It checks feature definitions, row and video frame counts for each episode, timestamps, consecutive indices and the total frame count. With Pillow installed, `--sheet` exports a contact sheet with one row of sampled frames per episode.

To load the dataset with the official LeRobot library, set up the separate environment described in [Tools](tools.md) and run the verifier.

```bash
.venv-lerobot/bin/python tools/collect/verify_lerobot.py output/demo
```

## Versions and compatibility

- Read **LeRobot v2.1** with `lerobot` 0.3.x. Starting with 0.4, `lerobot` uses the v3.0 format and cannot read v2.1 directly.
- The exporter writes files in the specified format without a dependency on `lerobot`. Use the official library to verify that they load.
- **The existing InSpatio single-object dataset has 900 episodes.** Its feature keys and joint order match the new dataset. The older converted data runs at 17 fps and the new data at 20 fps. Account for the different frame rates in the training configuration when mixing datasets.
- The older GoalFreeV1 and ACT training pipelines read HDF5. This repository does not export HDF5.

## Exclude episodes from a dataset

The exporter writes the dataset in one pass. It has no in-place deletion or dedicated filtering command. To exclude episodes, move their directories out of `runs/<name>/episodes/` and run `finalize` with a new output directory. It includes only episodes with a passing acceptance receipt and reassigns consecutive indices. The run directory retains the intermediate files needed for a new export, so you can export again without rerunning the simulator.
