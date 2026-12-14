# Collecting expert demonstrations with dual-arm PiPER

Use Isaac Lab to collect expert demonstrations automatically in a simulated dual-arm PiPER workcell and export them as a LeRobot v2.1 dataset.

- **Inputs** include a task definition (scene contents, instruction and success criteria) and an expert policy that performs the task.
- **Outputs** include three 640×480 video streams (head, left wrist and right wrist), 14-dimensional joint states and actions, language instructions and full provenance for each episode.
- **Tasks** use the [single-object basket setup](pick_place_basket.md). The standard training configuration uses 22 products, and the small configuration uses 6 of them. Object OOD evaluation uses 10 held-out products. Environment OOD evaluation reuses the training products. Both Rich DR training and Object OOD evaluation require you to [import textures](tools.md#import_rich_texturespy) first.

## Contents

- [Five-minute quickstart](#five-minute-quickstart)
- [How collection works](#how-collection-works)
- [Repository layout](#repository-layout)
- [Environment setup](#environment-setup)
- [Collect data](#collect-data)
- [Dataset contents](#dataset-contents)
- [Configure domain randomization](#configure-domain-randomization)
- [Modify or add an expert policy](#modify-or-add-an-expert-policy)
- [Add tasks and objects](#add-tasks-and-objects)
- [Tests](#tests)
- [FAQ](#faq)
- [Contributing](#contributing)
- [Guide index](#guide-index)

## Five-minute quickstart

Choose the task that matches your asset manifest.

- **Public objects** from Hugging Face or ModelScope use `pick_place_basket_workspace`. Follow the [staging example](../../manifests/README.md#run-the-basket-expert-in-isaac-sim) and use that task name in the plan command below. This task uses clean layouts and the physics properties supplied with each object.
- **Original training assets** use `pick_place_basket_train`. The examples below assume the 22 training SKU keys and their task-specific settings.

Complete the [environment setup](#environment-setup), activate the Isaac Lab environment and run the following commands from the repository root. Start with unused `runs/smoke` and `output/smoke` paths.

```bash
r2s2r collect plan --run runs/smoke --task pick_place_basket_train --count 12
r2s2r collect physics --run runs/smoke
r2s2r collect render --run runs/smoke
r2s2r collect finalize --run runs/smoke
r2s2r dataset validate output/smoke
```

`--count 12` plans 12 episodes in total, too few to cover all 22 training products. Only episodes that pass acceptance reach `output/smoke`, so the dataset may contain fewer than 12 episodes.

To preview sampled frames in a contact sheet, run `python -m r2s2r.datasets.inspect output/smoke --sheet runs/smoke_sheet.jpg` in an environment with Pillow installed. Use a new `--run` directory when changing `--task`. See the [basket task configurations](pick_place_basket.md) for task names and product sets.

## How collection works

Collection has four stages. Each stage writes its results to disk. Both physics and rendering support resuming interrupted runs and processing shards in parallel.

```text
plan ────────────► physics ───────────► render ───────────────► finalize
Build a plan       Run the expert       Replay successes        Export accepted
episodes.jsonl     in simulation        Render three videos     episodes as a
One spec per row   Skip rendering       Check each episode      LeRobot dataset
```

| Stage | What it does | Needs the simulator? |
|---|---|---|
| `plan` | Expand the task and episode count into a deterministic list of objects, visual modes and seeds | No |
| `physics` | Set up each scene and run the expert. Save the full trajectory on success or retry with a new layout on failure | Yes. By default rendering is off. Experts that declare a need for cameras can request images on demand |
| `render` | Replay successful trajectories with visual randomization, render three camera streams and check each episode for acceptance | Yes, with rendering |
| `finalize` | Assign consecutive indices to accepted episodes and write the dataset | No |

Separating physics from rendering saves the cost of rendering failed attempts. The same successful trajectory can also produce different visual appearances on replay.

The following terms apply throughout the workflow.

- **Task.** A named configuration class registered in `tasks/<task>/task_cfg.py` specifies the scene, robot, instruction, available variants and success criteria.
- **Scene and robot.** Each has separate assets and configuration under `assets/scenes/` and `assets/robots/`. The task mounts a robot in a scene with one line of code. The scene's `mounts.json` stores the mounting pose.
- **Variant.** A discrete choice for an episode, such as the object or the `clean` or `random` visual mode. The seed determines placement within a broad area. The expert chooses the arm.
- **Expert.** A function `run(ctx)` reads the scene state and issues joint commands step by step until the task is complete.
- **Action.** A 14-dimensional absolute target vector contains six joints and one gripper for the left arm, followed by the same seven values for the right arm. Joint angles use radians. Each gripper value is the total opening between the fingers, from 0 to 0.1 m.
- **Timing.** Control and dataset recording run at 20 Hz. Physics runs at 200 Hz.

For details, see [Architecture and workflow](architecture.md).

## Repository layout

| Directory | Contents |
|---|---|
| `src/r2s2r/simulators/isaac/` | Asset registry, workcell assembly and shared simulation configuration |
| `src/r2s2r/tasks/` | Task definitions and registry, including the [basket tasks](pick_place_basket.md) |
| `src/r2s2r/collect/` | Expert policies, collection pipeline and acceptance checks |
| `src/r2s2r/datasets/` | LeRobot schema, writers and inspection tools |
| `tools/collect/` | Asset checksum list and [collection tools](tools.md) |
| `tests/unit/collect/` | Offline regression tests and simulation checks |

`runs/` holds plans, trajectories and acceptance receipts. `output/` holds exported datasets.

## Environment setup

**1. Install the simulator on the host.** On a Linux machine with a supported NVIDIA GPU, follow the [NVIDIA Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html) to install Isaac Sim 6.2 and Isaac Lab 3.0. The reference setup uses Python 3.12. Activate the Isaac Lab Python environment, return to the repository root and install the collection dependencies and this repository in editable mode.

```sh
uv pip install "pydantic>=2.10,<3" "pin>=3.0" "imageio-ffmpeg>=0.5" pyarrow
uv pip install --no-deps -e .
r2s2r collect --help
```

The `pin` package provides the `pinocchio` module for expert kinematics. The `real2sim` extra supports scene construction outside the simulator. The [host role guide](../../tools/image/README.md) also describes the optional reference script `tools/image/roles.py install isaacsim`.

**2. Prepare the assets.** This repository includes the dual-arm PiPER, table and basket. Follow the [public asset example](../../manifests/README.md#run-the-basket-expert-in-isaac-sim) to download products from Hugging Face or ModelScope and assemble the workcell directory. Set `R2S2R_ASSET_ROOT` to the directory containing `assets/asset_manifest.json` and all files it lists. The default is `~/.cache/r2s2r/collect2-assets`.

If you already have the original collection bundle, point `COLLECT2_ASSET_SOURCE` to a local checkout with its Git LFS files downloaded and run the following command.

```sh
python tools/collect/fetch_assets.py
```

The tool verifies the reference assets against `tools/collect/assets.sha256`. Custom assets must use the scene, robot and product keys expected by the selected task.

**3. Verify the setup.** These checks use the host's Isaac Lab environment. Point `ISAACLAB_SH` to the executable `isaaclab.sh` on the host. The unit tests also require pytest in that environment.

Before running `tools/collect/isaac.sh`, read the [NVIDIA Omniverse license agreement](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/NVIDIA_Omniverse_License_Agreement.html). Only if you accept the terms, run `export OMNI_KIT_ACCEPT_EULA=YES` in the current shell. The launcher exits before startup if that variable is missing or invalid. You can run `r2s2r collect --help` directly without setting it.

The [Isaac Sim Python runtime](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html) uses `OMNI_KIT_ACCEPT_EULA`. [NVIDIA containers](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_container.html) use a separate `ACCEPT_EULA` variable. The launcher preserves the caller's value.

```sh
r2s2r collect --help
tools/collect/isaac.sh -m pytest tests/unit/collect/test_offline.py -q
```

To validate datasets with the official LeRobot library in a separate environment, see [Tools](tools.md).

## Collect data

```bash
# 1. Create a new plan with 24 episodes from shuffled product and visual mode combinations.
r2s2r collect plan --run runs/demo --task pick_place_basket_train --count 24

# 2. Run physics.
r2s2r collect physics --run runs/demo

# 3. Render successful trajectories.
r2s2r collect render --run runs/demo

# 4. Export to output/<run-name> (output/demo here). Use --dataset <path> to change it.
r2s2r collect finalize --run runs/demo

# Check progress, per-object success rates and failure reasons at any time.
r2s2r collect status --run runs/demo

# Optional. Preview which exported videos can be removed from the run.
# Remove --dry-run only after checking the preview.
r2s2r collect clean --run runs/demo --dry-run
```

### Common options

| Option | Effect |
|---|---|
| `plan --only sku=Capture_RI_023 visual_mode=clean` | Restrict variant keys to specific values. Separate multiple values with commas |
| `plan --only visual_mode=clean` | Collect episodes without appearance randomization |
| `plan --seed 1` | Use a new set of seeds to sample different layouts |
| `physics --expert module:function` | Switch experts without modifying the task |
| `physics --max-attempts 5` | Allow up to five execution failures per spec, each with a new layout. The default is 3 |
| `physics --max-layout-rejections 20` | Set the limit on infeasible layouts per spec, default 20. These do not count as execution failures |
| `physics --shard 0/4`, `render --shard 0/4` | Process shard 0 of 4. Use one process per shard with no overlap |
| `physics --retry-failed`, `render --retry-failed` | Retry failed episodes |
| `physics --limit 10`, `render --limit 10` | Limit the number of episodes for a trial run |

### Managing runs

- **Resume by repeating the interrupted `physics` or `render` command.** The collector skips completed episodes. You cannot run `plan` twice in the same directory. Use a new run directory for a different episode count or seed.
- **Start a fresh plan in a new directory after changing the task configuration or assets.** Each run stores its configuration fingerprint. Both `physics` and `render` refuse to proceed on a mismatch to prevent mixing configurations within a dataset.
- **Some episodes may fail.** The expert replaces unreachable layouts automatically. By default, the collector skips an episode after three execution failures. Check `status` for the reasons.
- **Each export requires a new destination.** If the target of `finalize` already exists, choose a different name or move the existing directory first.
- **Intermediate results stay in `runs/` until `finalize` writes the dataset.** Videos use hard links, so deleting `runs/demo` leaves the dataset intact. If you need only the dataset, remove the run after verifying the export. To render again later, keep the run or use `clean` to remove only the render outputs and retain the trajectories. Across file systems, `finalize` falls back to copying videos, which takes twice the space.

See [Collecting data](collecting.md) for all options, parallel execution and the contents of a run directory.

## Dataset contents

The dataset follows the standard LeRobot v2.1 layout.

| Data | Key or file | Description |
|---|---|---|
| State | `observations.state.qpos` | Measured 14-dimensional joint state at the start of every frame |
| Action | `action.qpos` | Absolute 14-dimensional joint targets issued during the frame |
| Images | `observation.images.cam_high`, `observation.images.cam_left_wrist`, `observation.images.cam_right_wrist` | 640×480, H.264, 20 fps |
| Instructions | `meta/tasks.jsonl` | English |

Two metadata files sit outside the standard LeRobot schema.

- `meta/modality.json` is generated by `r2s2r.train.starvla` in a local view at training time. The exported dataset omits it.
- `meta/inspatio_episodes.jsonl` records provenance for every episode. It includes the seed, variant, English and Chinese instructions, expert, attempt count, detailed success checks, **actual sampled values for all randomization terms**, start and end frames of each action phase and code commit. Standard loaders ignore this sidecar.

For field definitions, validation with the official library and differences from older datasets, see [Dataset format](dataset.md).

## Configure domain randomization

The [task configuration](../../src/r2s2r/tasks/pick_place_basket/task_cfg.py) defines placement ranges and physics randomization. It combines [scene appearance defaults](../../src/r2s2r/simulators/isaac/assets/scenes/workcell_sh/scene_cfg.py) with [camera and sensor defaults](../../src/r2s2r/simulators/isaac/assets/robots/piper_dual/robot_cfg.py) using the [shared configuration](../../src/r2s2r/simulators/isaac/common/randomization_cfg.py).

The standard basket training task uses five categories. It overrides the [shared physics defaults](../../src/r2s2r/simulators/isaac/common/mdp/events/physics.py) of ±10% for mass and ±1 mm for center of mass.

| Category | Parameters | When applied |
|---|---|---|
| Placement | Position and orientation of the object and basket | Every episode |
| Physics | Object and basket mass (0.80–1.25 times nominal), friction and restitution. Object center of mass up to ±3 mm per axis | Every episode |
| Appearance | Table texture and lighting. The standard basket task disables decorations. | Only episodes with `visual_mode = random` |
| Cameras | Individual camera mounting offsets (±5 mm for the head, ±3 mm for the wrists, ±1° rotation). **Disabled by default** | Random episodes when enabled |
| Sensor | Exposure, white balance gains and noise | Random episodes |

The following examples show how to select clean episodes, change ranges and disable individual terms. The Python snippet extends the training configuration in `task_cfg.py`.

```bash
# Collect only episodes with the clean appearance.
r2s2r collect plan --run runs/clean --task pick_place_basket_train --count 100 --only visual_mode=clean
```

```python
# Adjust the ranges in tasks/<task>/task_cfg.py.
@configclass
class MyTaskCfg(PickPlaceBasketTrainCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.com = None  # Set an event to None to disable it, here the center of mass.
        self.dr.camera_components = ("extrinsics",)  # Enable camera pose offsets.
        self.dr.head_translation_m = 0.003  # Limit head camera translations to ±3 mm.
        self.dr.look_strong_weights = {"none": 1}  # Disable strong lighting and surface effects.
        self.events.mass.params["mass_distribution_params"] = (0.8, 1.2)  # Vary mass by ±20%.
```

After making changes, run `tools/collect/isaac.sh tools/collect/dr_review/review.py` to generate images and check the values for each term.

Camera extrinsic perturbations are off by default. Enable them in the task configuration. The current simulator cannot randomize focal length or principal point after camera creation. See [Cameras](randomization.md#cameras).

For sampling rules, ranges, individual controls and limitations, see [Domain randomization](randomization.md).

## Modify or add an expert policy

An expert is a `run(ctx)` function. It interacts with the simulator only through `ctx` to read state and issue commands. This sketch assumes that your planner supplies `pre_grasp_pose` and `grasp_pose` for the target object.

```python
from r2s2r.collect.experts.context import ExpertContext, ExpertFailure
from r2s2r.collect.experts.skills import Skills


def run(ctx: ExpertContext) -> None:
    skills = Skills(ctx)
    side = "left"  # The expert chooses the arm.
    world = ctx.state()  # Object and container poses and shapes, gripper poses, finger forces.
    item = world.objects["target"]

    skills.move_tcp(side, pre_grasp_pose, "pregrasp")  # Move the tool center point to a pose.
    skills.move_line(side, grasp_pose, "approach")  # Approach along a straight line.
    if not skills.grip(side, "close"):  # Close until both fingers make contact.
        raise ExpertFailure("Grasp missed")  # The collector retries with a new layout.
    ...
```

- **Try a new expert** with `physics --expert my_module:run` without modifying the task.
- **Change the default expert** in `tasks/<task>/expert.py` or the task configuration's `expert` field.
- **Wrap a policy called once per step**, such as a trained model, with `r2s2r.collect.experts.adapters.reactive(policy)`.
- **Debug without starting the simulator.** The mock environment in `tests/unit/collect/fake_context.py` runs the complete expert workflow in seconds.

Experts must use the context API and avoid dependencies on machine-specific absolute paths or private code. Dependencies must be installable with pip.

See [Expert policies](experts.md) for the full interface, motion primitives, failures, timeouts and current limitations.

## Add tasks and objects

**Add a task.** For fixed product groups, you can register multiple configuration classes in one `task_cfg.py`. If a new operation needs its own placement rules, success criteria or expert, follow the [task registration guide](../../src/r2s2r/tasks/README.md#add-a-task-or-variant) to create a package under `src/r2s2r/tasks/`. The task logic has three components.

1. `task_cfg.py` subclasses the station's base configuration, defines instructions, variants, success criteria and the default expert, and registers the task with `@register_task("<task-name>")`.
2. `mdp/` holds task-specific terms such as success checks.
3. `expert.py` implements the expert for this task.

Follow the example in `tasks/pick_place_basket/`. Adding a task requires no changes to `collect/`.

**Add an object.** Place the USD under `assets/objects/products/<name>/`, register it in `assets/asset_manifest.json` and add its name to the task's object list.

See [Tasks and assets](tasks_and_assets.md) for the steps, field definitions and object USD requirements.

## Tests

```bash
tools/collect/isaac.sh -m pytest tests/unit/collect -q -p no:cacheprovider     # Offline tests
tools/collect/isaac.sh tests/unit/collect/sim_checks.py                        # Start simulation for 14 physics and 6 render checks
tools/collect/isaac.sh tests/unit/collect/sim_checks.py check_timing           # Run only the named check
```

Run the first command after code changes. For changes to scenes, actions, cameras or the collection pipeline, also run the second command. Make sure both suites pass before committing those changes.

## FAQ

| Symptom or question | Explanation and next step |
|---|---|
| `No module named 'isaacsim'` | Activate the Isaac Sim / Isaac Lab Python environment and ensure `r2s2r` comes from that environment |
| `the task config changed after planning` | The configuration or assets changed after `plan`. Run `plan` again in a new directory |
| Frequent `No feasible grasp-and-place plan` messages | The expert rejects unreachable layouts (`layout_infeasible`) and samples replacements automatically. If this happens too often, narrow the task's `object_zone`, especially its upper y bound |
| A command fails without an error message | Simulator shutdown can swallow exceptions. `r2s2r.cli.collect` handles this. In custom simulation scripts, print exceptions before exiting |
| `finalize` reports an existing directory | The exporter writes a complete dataset in one pass and cannot append. Choose a new directory name |
| Do `runs/` and the dataset each store a copy of every video? | With hard links, `du` counts shared data only once when measuring both directories together. `finalize` reports whether it linked or copied the files |
| `finalize` finds no accepted episodes after `clean` | Cleanup removed their render outputs. Run `render` again before `finalize` |
| An episode fails acceptance after rendering | Check the reason with `status` and rerender with `render --retry-failed` |
| The scene looks right but its colors differ from other episodes | Check that both use the same visual mode. Table textures and lighting vary across `random` episodes |
| Trajectories or images differ slightly even with a fixed seed | Check the configuration fingerprint and sampled values first. Physics across processes and repeated rendering may differ at the bit level. See [Reproducibility](architecture.md#reproducibility) |
| A tall bottle lands on the rim | Check the bottle length, inside dimensions of the basket and release point. See [Known issues](pick_place_basket.md#known-issues) |

## Contributing

- **Run the [tests](#tests) before committing.**
- **Use English for directory names, filenames and documentation.**
- **When reporting a collection issue**, include the task name, seed, software versions, reproduction steps and redacted error logs. Omit station configurations, local paths and assets you lack permission to share.
- **Keep task-specific code in the task directory.** Move shared simulation logic to `src/r2s2r/simulators/isaac/common/` only when a second task needs it.
- **Keep task-specific logic out of `collect/` and references to individual tasks out of `experts/`.**
- **Fetch reference assets separately outside the repository.** Keep asset bundles, datasets, collection outputs and caches out of Git.
- **After changing scene or robot files**, regenerate the assembly, export the kinematic model and update the asset manifest. See [Maintenance](maintenance.md).

## Guide index

| Guide | Topics |
|---|---|
| [architecture.md](architecture.md) | Architecture, data flow, two-stage collection, timing and reproducibility |
| [collecting.md](collecting.md) | All command options, parallel collection, resuming and run directory contents |
| [randomization.md](randomization.md) | Ranges, sampling rules and how to change each term |
| [experts.md](experts.md) | Expert interface, motion primitives, implementation and debugging |
| [tasks_and_assets.md](tasks_and_assets.md) | Adding tasks, objects, containers, scenes and robots |
| [dataset.md](dataset.md) | Dataset format, metadata fields and validation |
| [maintenance.md](maintenance.md) | Maintenance conventions, scene changes and implementation pitfalls |
| [tools.md](tools.md) | Purpose and usage of each tool |
| [pick_place_basket.md](pick_place_basket.md) | Single-object basket tasks and simulation success rates |
