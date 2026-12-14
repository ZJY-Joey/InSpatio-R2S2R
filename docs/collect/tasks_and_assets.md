# Add tasks, objects, containers, scenes and robots

## Anatomy of a task

Keep tasks that implement the same manipulation in one directory. A single `task_cfg.py` can register several task names.

```text
tasks/<task_id>/
├── task_cfg.py      Complete task definition (required)
├── mdp/             Task-specific placement events, success checks and observations (as needed)
├── expert.py        Default expert
└── README.md        Task description, recorded success rates and known issues
```

The configuration spans four locations under `src/r2s2r/`.

| Location | Contents |
|---|---|
| `simulators/isaac/base_cfg.py` and `simulators/isaac/common/` | Shared definitions for all tasks, scenes and robots. `BaseTaskCfg` defines timing, object and container registration, the success check interface and hooks for the collection pipeline. The common modules define per-episode seeds, retry counts and active randomization terms, read object and container state, randomize physics and provide placement helpers. |
| `simulators/isaac/assets/robots/<robot>/` | Joint names, camera definitions, actions, observations, robot state access, camera extrinsics and imaging events, and their default ranges. |
| `simulators/isaac/assets/scenes/<scene>/` | Appearance events and default ranges for tabletop textures, lighting and decorations. The corresponding `mounts.json` in the asset bundle records where each robot is mounted. |
| `tasks/<task_id>/` | Scene and robot selection, reset events, placement rules and ranges, entities subject to physics randomization, instructions, variants and their keys, success checks and the expert. |

The robot and scene supply event implementations and default ranges. **The task selects the events, sets their order and overrides their ranges.** List the events in the task's `EventsCfg` and override ranges in its `RandomizationCfg`.

## Add a task

Use [the basket task configuration](../../src/r2s2r/tasks/pick_place_basket/task_cfg.py) as a model. The following examples illustrate its three sections. For the exact ranges and instruction templates used in a collection run, see the registered task.

**1. Define randomization ranges.** Inherit from the robot's `CameraRandomizationCfg` and the scene's `AppearanceRandomizationCfg` to get the default camera, imaging and appearance ranges. The fields all sit at the same level. This example adds only the task's placement ranges.

```python
@configclass
class RandomizationCfg(robot_cfg.CameraRandomizationCfg, scene_cfg.AppearanceRandomizationCfg):
    object_zone: dict = {
        "x_m": (-0.45, 0.45),
        "y_m": (0.28, 0.62),
        "yaw_deg": (-180.0, 180.0),
    }  # Station frame
    basket_zone: dict = {"x_m": (-0.28, 0.28), "y_m": (0.34, 0.56), "yaw_deg": (-90.0, 90.0)}
    min_gap_m: float = 0.02  # Minimum gap between the object and basket footprints
    ...
```

To override a robot or scene default, set it in the task configuration's `__post_init__` method, for example `self.dr.camera_components = ("extrinsics",)`.

**2. Choose the reset events.** The base class runs `restore_scene` first. The remaining events run in field order. The aliases `scene_mdp`, `robot_mdp` and `mdp` refer to the scene, robot and task `mdp` modules, respectively. The `events` alias refers to `r2s2r.simulators.isaac.common.mdp.events`.

```python
@configclass
class EventsCfg(base.EventsCfg):
    layout = EventTermCfg(func=mdp.reset_layout, mode="reset")  # Task-specific placement
    appearance = EventTermCfg(
        func=scene_mdp.randomize_appearance,
        mode="reset",  # Scene appearance
        params={"keep_clear": mdp.keep_clear_points},
    )
    camera = EventTermCfg(func=robot_mdp.randomize_camera, mode="reset")  # Camera extrinsics
    sensor = EventTermCfg(func=robot_mdp.sample_sensor, mode="reset")  # Imaging
    mass = events.mass_term("target", scale=(0.9, 1.1))  # Pass the entity name to each physics term
    contact = events.contact_term(
        "contact", "target", friction_scale=(0.8, 1.25), restitution=(0.0, 0.12)
    )
    com = events.com_term("target", offset_m=0.001)
    basket_mass = events.mass_term("basket", scale=(0.9, 1.1))
    basket_contact = events.contact_term("basket_contact", "basket", ...)
```

Keep the field names `appearance`, `camera` and `sensor`. These events look up their names in `dr.active_terms`. To disable an event, omit it or set it to `None` in `__post_init__`.

**3. Configure the task.** This example uses bilingual instruction templates with object names. The current basket task uses generic instructions.

```python
@configclass
class PickPlaceBasketCfg(BaseTaskCfg):
    scene = scene_with_robot("workcell_sh", "piper_dual")(
        num_envs=1, env_spacing=3.0, replicate_physics=False
    )
    actions = robot_mdp.ActionsCfg()
    observations = robot_mdp.ObservationsCfg()
    events = EventsCfg()
    dr = RandomizationCfg()

    instruction_en = "Pick up the {object_en} and place it in the basket."
    instruction_zh = "\u6293\u8d77{object_zh}\uff0c\u653e\u5165\u6536\u7eb3\u7b50\u3002"
    skus: tuple[str, ...] = ()
    success = SuccessCfg(
        func=mdp.object_in_container, params={"object_name": "target", "container_name": "basket"}
    )
    expert = "r2s2r.tasks.pick_place_basket.expert:run"

    def __post_init__(self):
        super().__post_init__()
        self.variation = {"sku": self.skus, "visual_mode": ("clean", "random")}
        self.use_object("target", self.skus[0])  # Add the object as "target"
        self.use_container("basket", "basket_shallow")  # Add the container as "basket"

    def scene_key(self, variant):  # Select the keys that determine scene composition
        return (variant["sku"],)

    def configure_scene(self, variant):  # Apply the variant before building the environment
        return self.use_object("target", variant["sku"])

    def instruction(self, variant):  # Return English and Chinese instructions for this episode
        ...

    def configure_episode(self, spec, stage):  # Set self.dr and select events before each reset
        super().configure_episode(spec, stage)
        ...


@register_task("pick_place_basket_train")
@configclass
class PickPlaceBasketTrainCfg(PickPlaceBasketCfg):
    skus = TRAIN_SKUS
```

### Configuration fields

| Field | Meaning |
|---|---|
| `scene`, `actions`, `observations` | Select the scene, robot, actions and observations. Reuse the definitions above for the dual-arm PiPER in `workcell_sh`. |
| `events`, `dr` | Reset events and randomization ranges. Use subclasses specific to the task. |
| `instruction_en`, `instruction_zh` | Instruction templates. By default, variant keys supply the template values. Override `instruction()` for additional fields such as the object's Chinese name. |
| `variation` | Maps each variant key to a tuple of options. `plan` samples uniformly across all combinations. |
| `success` | The success check function and its arguments. |
| `expert` | Default expert in `module:function` form. |
| `max_episode_s` | Time limit for the expert to finish. The default is 60 seconds. |
| `settle_s` | Settling time after reset and again after the expert finishes. The default is 0.5 seconds each time. |

### Variant keys

Each task defines its own keys and their meanings. The base class and planner treat them as opaque. `plan` samples uniformly across combinations and passes the selected variant unchanged to the task hooks.

| Method | Purpose | When to override |
|---|---|---|
| `scene_key(variant)` | Returns the part of the variant that determines scene composition. Entries with the same key share an environment. A different key requires a rebuild. | When variants use different objects. |
| `configure_scene(variant)` | Adjusts the scene for a variant before the environment is built. | Swap objects here when the scene key changes. |
| `instruction(variant)` | Returns English and Chinese instructions for the episode. | When the instruction needs information outside the variant. |
| `configure_episode(spec, stage)` | Writes the episode specification to `self.dr` before each reset. The base class sets the seed and retry count and enables all registered events. | Almost always. Copy the variant settings into `self.dr` for the events to read and disable events that do not apply to the stage or variant. Otherwise, the registered appearance, camera and imaging events run every episode, and appearance uses the defaults in `dr` without sampling from the seed. |

In `pick_place_basket`, placement depends only on the seed and retry count. It has no variant key. The appearance, camera and imaging events run only during rendering when `visual_mode` is `random`.

### Placement events

The task determines how many objects to place, where to place them and how to retry. Implement these rules in the task's `mdp/` directory. See [the basket layout implementation](../../src/r2s2r/tasks/pick_place_basket/mdp/layout.py).

- Separate the pure sampler `sample_layout(dr, ...)` from the reset event `reset_layout(env, env_ids)`. This lets you test the sampler and collect statistics offline.
- Derive all randomness from `seed_for(dr.seed, dr.episode, "layout", env_index, dr.attempt)` so that physics and rendering produce the same placement regardless of process order.
- Record the sampled values with `report(env, "layout", ...)`. Rendering compares each value with the physics record.
- Filter layouts by geometry and leave the final reachability decision to the expert. If the expert determines before moving that it cannot execute a layout, it raises `LayoutInfeasible` and the collector tries the next one. This allows wide placement ranges.
- Reuse the helpers in `r2s2r.simulators.isaac.common.mdp.events.placement`. `framed_on_table` rejects placements too close to the edge of the table or outside the camera view. `write_rigid_pose` sets a rigid body's pose.
- If you enable the appearance event, pass a `keep_clear` function that returns the tabletop positions where decorations are forbidden.

### Physics randomization

In the task's `EventsCfg`, declare `events.mass_term`, `events.com_term` and `events.contact_term` for each object, passing its entity name. The first argument to `contact_term` must match its field name. Append new terms at the end for the reasons described in [Domain randomization](randomization.md).

### Success checks

Define a function in the task's `mdp/` directory.

```python
def object_in_container(env, object_name="target", container_name="basket") -> dict:
    ...
    return dict(success=all(checks.values()), **checks, speed_m_s=speed)
```

The `success` key holds the overall result. Include a boolean for each check in `checks` and any measurements you want to record. The dataset metadata stores the details, and `status` lists the checks that failed. Read object and container poses, centers of mass and speeds from `r2s2r.simulators.isaac.common.mdp.state`. Use the robot's `mdp.state` for joints, gripper poses and finger contact forces. See [the basket success checks](../../src/r2s2r/tasks/pick_place_basket/mdp/success.py).

### Entity names

In `use_object("target", …)`, `target` names the scene entity that the expert reads with `ctx.state().objects["target"]`. Keep entity names local to the task, in the physics terms in `EventsCfg`, placement events, success check arguments and the expert.

### Where to put new code

- Start new success checks, observations and events in the task's `mdp/`. **Move them only when a second task needs them.** At that point, make entity names and ranges parameters. Move robot-specific logic to the robot's `mdp/`, scene-specific logic to the scene's `mdp/` and shared logic to `simulators/isaac/common/mdp/`.
- If several tasks share much of their configuration, such as the same station, placement region and container on the opposite side, extract an intermediate base class under `tasks/` for those tasks. Limit inheritance to two levels.
- Use `plan --only` to select a product or appearance mode temporarily. For fixed product groups that need separate collection and evaluation, register derived configurations in the same `task_cfg.py` and share the expert and task logic.

### Check the new task

Set `TASK_NAME` to the name you passed to `register_task`. Start with a new run directory.

```bash
tools/collect/isaac.sh -m r2s2r.cli.collect plan    --run runs/try --task "$TASK_NAME" --count 4
tools/collect/isaac.sh -m r2s2r.cli.collect physics --run runs/try
tools/collect/isaac.sh -m r2s2r.cli.collect status  --run runs/try
```

Adding a task should leave `collect/` and the shared Isaac modules unchanged. If you find task-specific logic in the shared code, move it into the task directory. The current pipeline has three known exceptions.

- `collect/pipeline/status.py` groups success rates by the `sku` variant key. Entries without this key form one group.
- `collect/pipeline/render.py` expects the placement event to record its samples under `layout`.
- `collect/` reads the dual-arm PiPER state and camera definitions directly and assumes a 14-dimensional vector of joint targets. See [Switch robots](#switch-robots).

## Add an object

1. **Prepare the files.** Save the model as `assets/objects/products/<name>/model.usdc` under `R2S2R_ASSET_ROOT`.
   - Give the root prim a rigid body and mass, with colliders on its children.
   - Use meters and orient the object's local z-axis upward when the object rests flat on the table.
   - Store textures under `assets/textures/products/` and reference them by relative path.
2. **Register the object.** Add an entry under `objects` in `assets/asset_manifest.json`.

   | Field | Meaning |
   |---|---|
   | `usd` | Path to the file relative to the asset root. |
   | `label_zh`, `label_en` | Names used in instructions. |
   | `mass_kg` | Mass in kilograms. Prefer a measured value and make sure it matches the USD file. |
   | `bounds_m` | Collider bounding box in the object frame, `[[min_x, min_y, min_z], [max_x, max_y, max_z]]`. |
   | `hull_m` | Convex hull vertices of the collider in the object frame. Placement filtering, expert planning and success checks all use them. |
   | `default_pose` | A 4×4 world pose in which the object rests stably on the table. |
   | `collision_matches_release` | Whether the collider matches the historical release. Set this to `true` for new objects. |

   Add SHA-256 hashes for the model and its textures under `files`. The offline tests verify every file in the manifest.
3. **Use the object.** Add its name to the task's object list. The basket task defines SKU groups in [`__init__.py`](../../src/r2s2r/tasks/pick_place_basket/__init__.py) and selects them in [`task_cfg.py`](../../src/r2s2r/tasks/pick_place_basket/task_cfg.py).
4. **Verify the object.** Run the offline tests, then collect a few episodes with just this object using `plan --only sku=<name>`. The baseline expert needs at least one horizontal object dimension to be 85 mm or less for the gripper to close around it.

## Add a container

A container such as a basket is a rigid body that can move on contact. It serves as the placement target and has defined interior dimensions. Give its USD root prim a rigid body and mass. The existing basket has a mass of 0.25 kg, set by `tools/collect/patch_basket_dynamic.py`.

Store the file under `assets/objects/`. Register `usd`, `default_pose`, `mass_kg`, the interior half-extents `inner_half_extent_m`, rim height `rim_height_m` and height of the upper surface of the floor `floor_top_m` under `containers` in the manifest. The last three fields are relative to the container origin. Both the expert and the placement check use them.

A container can move during an episode. `ctx.state().containers[...]` reports its current pose, and the success check uses that same pose.

## Change or add a scene

The only current scene is `workcell_sh`. The scene and robot have separate files, as described below. See [Maintenance](maintenance.md) for the procedure to change the scene file.

A task selects its scene and robot with `scene_with_robot(scene_name, robot_name)`. The shared task configuration is independent of the scene. To add another scene, see [Mount an existing robot in a new scene](#mount-an-existing-robot-in-a-new-scene).

## Scenes and robots

The scene and robot have separate asset directories. Neither USD file references the other. The tree below groups the asset files under `R2S2R_ASSET_ROOT` with their corresponding Python modules under `src/r2s2r/simulators/isaac/`.

```text
assets/robots/piper_dual/       Dual-arm PiPER, wrist cameras, head camera and support post
├── robot.usdc                  Default prim /Robot
├── robot_cfg.py                Joint names, cameras, scene entities and default camera and imaging ranges
├── mdp/                        Actions, observations, robot state, camera extrinsics and imaging events
├── kinematics/                 Kinematic URDFs and robot.json from tools/collect/export_kinematics.py
└── calibration/                Camera calibration, tool frames, drive response and collision constraints
assets/scenes/workcell_sh/      Table, baffle, black curtain, lights and overview camera
├── scene.usdc                  Default prim /World
├── scene_cfg.py                Prims affected by appearance events and all appearance ranges
├── mdp/                        Appearance randomization events
├── table_textures/             Tabletop textures and catalog for appearance randomization
├── mounts.json                 Robot models and their mounting poses in this scene
└── mount_piper_dual.usda       Composed layer generated by tools/collect/build_mount.py
```

**What moves with the robot?** Both arms, their grippers and wrist cameras, and the head camera and its support post. The head camera is calibrated relative to the two arm bases. The policy uses all three camera streams together with the 14-dimensional action vector, so move the entire assembly when changing scenes. The overview camera (`OverviewMount`) stays in the scene and is excluded from the dataset.

**Mount records.** The scene's `mounts.json` has one entry per robot type mounted in the scene.

| Field | Meaning |
|---|---|
| `T_scene_robot` | The 4×4 pose of the robot frame in the scene frame. For the current pair, this is the identity matrix because calibration used the table's coordinate frame. |
| `no_collision` | Pairs of overlapping prims whose collisions must be disabled after mounting, given as `[scene_prim, robot_prim]`. Currently these are the table and each of the two bases. |
| `usd` | Name of the composed USD file. |
| `date`, `source` | When and how the mounting pose was obtained. |

Use `Mount.to_scene` and `Mount.camera_in_scene` in `assets.registry` to transform data from the robot frame to the scene frame. This includes base poses in `robot.json` and camera extrinsics containing `world` in `camera_rig.json`. The base poses that `load_robot_info` in `collect/pipeline/robot.py` supplies to the expert are already in the scene frame.

**Composed file.** The simulator loads a layer that includes the scene as a sublayer, references the robot file at `/World/Robot`, sets the mounting pose on that prim and records the collision exclusions. Generate it with the following command and leave the generated file unedited.

```bash
tools/collect/isaac.sh tools/collect/build_mount.py --scene workcell_sh --robot piper_dual
```

Rerun this command after changing `mounts.json`, the scene file or the robot file. The offline tests check that the composed file agrees with `mounts.json`.

### Mount an existing robot in a new scene

1. Create `assets/scenes/<scene>/` and add `scene.usdc`. The default prim must have no child named `Robot`. Write `scene_cfg.py` and any required events. Register the table height and bounds under `scenes` in `asset_manifest.json`.
2. Write `mounts.json`. Measure or calibrate the pose of the robot assembly in the new scene and set `T_scene_robot`. List the prim pairs whose collisions should be disabled.
3. Run `tools/collect/build_mount.py` and open the composed file in Isaac Sim to inspect the placement.
4. Switch the task to the new scene. In `pick_place_basket`, update the scene imports as well as the `scene_with_robot` call. Both `task_cfg.py` and `mdp/layout.py` import `scene_cfg` directly from `assets.scenes.workcell_sh`. The task configuration also imports its `mdp` module and takes `SCENE` from `scene_cfg.NAME`.
5. Make sure the expert gets the base poses for the new scene. By default, `load_robot_info()` in `collect/pipeline/robot.py` uses the mounting pose of `workcell_sh`. The calls in `collect/pipeline/physics.py` and `collect/pipeline/sim_context.py` omit the scene name. If the new `T_scene_robot` differs from the identity matrix, update these calls to use the task's scene or the expert will receive incorrect base poses.

A task does not adapt automatically to a new pairing. Placement ranges use scene coordinates and are tuned to the robot's reach and the head camera's field of view. The same applies to the expert's constants. **Revalidate success rates for every combination of task, scene and robot.**

For non-identity mounting transforms, verification so far covers only the positions of the two fixed arm bases and the head camera in simulation. All three were in the expected locations. A full collection run with such a transform remains untested.

### Switch robots

The implementation currently supports only the dual-arm PiPER and has no general robot interface. Supporting a second robot requires two changes.

- Create `assets/robots/<robot>/` with the same components as `piper_dual`. Implement `scene_entities(mount)` and `camera_entities()` in `robot_cfg.py`, and provide actions, observations and state access in `mdp/`. Reuse the camera and imaging events or generalize them to read the camera definitions.
- The collection pipeline (`render.py`, `sim_context.py` and `robot.py`), `collect/experts/` and `src/r2s2r/datasets/schema.py` use the dual-arm PiPER names and 14-dimensional ordering directly. Update them to read those values from the robot definition.
