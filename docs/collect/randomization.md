# Domain randomization

The task's `RandomizationCfg` combines ranges from three sources. Each task chooses which terms to enable and which defaults to override. This guide uses [src/r2s2r/tasks/pick_place_basket/task_cfg.py](../../src/r2s2r/tasks/pick_place_basket/task_cfg.py) to explain the terms, default ranges and how to change them.

- The robot defines camera and imaging defaults in `CameraRandomizationCfg` in [src/r2s2r/simulators/isaac/assets/robots/piper_dual/robot_cfg.py](../../src/r2s2r/simulators/isaac/assets/robots/piper_dual/robot_cfg.py).
- The scene defines appearance defaults in `AppearanceRandomizationCfg` in [src/r2s2r/simulators/isaac/assets/scenes/workcell_sh/scene_cfg.py](../../src/r2s2r/simulators/isaac/assets/scenes/workcell_sh/scene_cfg.py).
- The task configuration defines layout ranges and physics randomization.

At reset, all events read `env.cfg.dr`. Under `src/r2s2r/simulators/isaac/`, the camera and imaging events live in `assets/robots/piper_dual/mdp/`, appearance in `assets/scenes/workcell_sh/mdp/` and physics in `common/mdp/events/physics.py`. The task's `mdp/layout.py` implements layout sampling.

## Overview

| Category | Event | Stage | Episodes |
|---|---|---|---|
| Layout | `layout` | Physics and rendering, with identical results | All |
| Physics | `mass`, `contact`, `com` | Physics | All |
| Appearance | `appearance` | Rendering | `visual_mode = random` |
| Cameras | `camera` | Rendering | `visual_mode = random` |
| Imaging | `sensor` | Rendering | `visual_mode = random` |

`visual_mode` is a task variant. A `clean` episode preserves the original scene with the lab's wood-grain tabletop, white left panel, original lighting and calibrated camera poses.

The dataset records the sampled values for each term in `meta/inspatio_episodes.jsonl`.

## Layout

The collector samples the object and basket in separate broad regions. The expert can use either arm. Boxed products can also change resting face.

Ranges use the station frame, whose origin is midway between the arm bases. The x-axis points from the left base to the right base along the front edge of the table. The bases are near x = ±0.30 m. The y-axis points toward the far side of the table. At 0° yaw, the object's x-axis aligns with the station x-axis. A basket at 0° yaw has its long side parallel to the front edge of the table.

| Setting | Default | Meaning |
|---|---|---|
| `object_zone` | x −0.45 to 0.45 m, y 0.28 to 0.62 m, yaw −180° to 180° | Center of the object's footprint on the table and its yaw |
| `basket_zone` | x −0.28 to 0.28 m, y 0.34 to 0.56 m, yaw ±90° | Basket center and yaw. The ±90° range covers every orientation of the rectangular basket. |
| `min_gap_m` | 0.02 m | Minimum gap between the object's footprint and the basket's outer outline |
| `object_base_dist_m` | 0.24 to 0.65 m | Preliminary reach filter using horizontal distance from the arm base to the object center |
| `basket_base_dist_m` | 0.28 to 0.585 m | Preliminary reach filter using horizontal distance from the arm base to the basket center |
| `basket_edge_margin_m` | 0.02 m | Minimum clearance from the basket's outer outline to the table edges and panel |
| `max_layout_candidates` | 512 | Maximum number of candidates per layout |

For each candidate, the sampler draws the object and basket poses together. It tries another candidate if any of the following checks fail.

- The object must be at least 22 mm from the table edges, left panel and black backdrop. At least 77% of it must be visible in the head camera. The basket must meet the same visibility requirement.
- The gap between the object and basket must be at least `min_gap_m`.
- At least one arm must meet both distance limits. This preliminary filter uses distances alone, without solving inverse kinematics.

**Resting faces.** The toothpaste box, both milk cartons, cookie box and soap box each have 4 registered stable faces. The candy bar can be `upright` or `flipped` (rotated 180° about its long axis). All other products use their default face. See `SKU_REST_FACES` in `tasks/pick_place_basket/mdp/layout.py`. The episode seed selects one of the product's faces uniformly. That face stays fixed across layout retries for the same episode. The layout record stores it as `rest_face`.

**The expert determines reachability.** The sampling regions alone cannot guarantee a feasible plan. If neither arm can complete a pick-and-place plan, the expert raises `LayoutInfeasible`. The collector increments `attempt` and tries another layout without counting an execution failure. The `physics --max-layout-rejections` limit defaults to 20. The [task guide](pick_place_basket.md) reports planning and execution results separately.

Only the seed and `attempt` determine the layout. The render stage reproduces it from the same inputs and checks every field against the physics record. Each record includes world coordinates (`xy_m`, `yaw_deg`, `basket_xyz_m`, `basket_yaw_deg`), station coordinates (`station_xy_m`, `station_yaw_deg`, `basket_station_xy_m`, `basket_station_yaw_deg`), the gap `gap_m`, distances to both bases and the number of candidates rejected by each filter.

## Physics

The collector samples these values once per episode.

| Event | Default range |
|---|---|
| `mass` | Scale mass and inertia together by a factor of 0.80 to 1.25. |
| `contact` | Multiply the product asset's static and dynamic friction by the same factor, from 0.70 to 1.40. Restitution ranges from 0 to 0.15. |
| `com` | Offset the center of mass by up to ±3 mm along each object axis. Bottles and cans resting on their sides use zero offset on all three axes, restoring the asset's nominal center of mass. |
| `basket_mass` | Scale basket mass (base 0.25 kg) and inertia together by a factor of 0.80 to 1.25. |
| `basket_contact` | Multiply both friction coefficients by the same factor, from 0.70 to 1.40. Static friction ranges from 0.35 to 0.70 (base 0.5) and dynamic friction from 0.28 to 0.56 (base 0.4). Restitution ranges from 0 to 0.12. |

The first three terms apply to the target object and the last two to the basket. Each product's base mass is the measured mass of the complete item. The measured basket mass is 250 g.

Like mass, friction starts from the values defined in each asset.

- Across the 27 products, static friction ranges from 0.46 to 0.65 and dynamic friction from 0.33 to 0.65. The basket uses 0.5 and 0.4, respectively.
- Each entity gets one multiplier per episode. Applying it to both coefficients preserves their ratio and keeps dynamic friction at or below static friction.
- All collision shapes of an entity use the same sampled parameters.
- Sample restitution as an absolute value because some assets specify zero.
- Friction has an independent random stream keyed by seed and event name. Turning it on or off leaves the mass and center-of-mass draws unchanged.
- The friction multipliers, restitution ranges and asset friction values are estimates without supporting measurements.

The tabletop uses fixed static friction of 0.9, dynamic friction of 0.8 and restitution of 0 (`TABLE_CONTACT` in `assets/scenes/workcell_sh/scene_cfg.py`).

- The scene file leaves the tabletop collider without a physics material. The `table_contact` event binds these values once when the environment is created. If a scene file already assigns a physics material, the event preserves it.
- These estimates match the tabletop defaults used during scene export. They have yet to be measured.
- At contact, the simulator averages the two materials. The effective dynamic friction for an object sliding on the table is (0.8 + the object's dynamic friction) / 2.
- The robot file also fixes the gripper finger surfaces at 0.7 static and 0.55 dynamic friction.

Each episode records the actual values in `randomization.physics`, grouped by entity (`target`, `basket`). The collector reads mass and center of mass back from the simulator. Friction and restitution cover every collision shape. When all shapes agree, the record stores their common values. Otherwise, it stores the means and lists static friction, dynamic friction and restitution for each shape under `per_shape`.

The sampled friction multiplier and restitution also appear as `friction_scale` and `restitution` in `randomization.contact` and `randomization.basket_contact`. The table material and its source (`scene config` or `scene file`) appear in `randomization.table_contact` and stay the same across episodes.

## Appearance

The seed determines the appearance of each `random` episode.

| Component | Sampling rule | Settings |
|---|---|---|
| Tabletop texture | Draw uniformly from six textures. | `look_textures` |
| Lighting preset | Draw `original`, `neutral`, `warm_left`, `cool_right` with weights 5 : 13 : 6 : 6. | `look_lighting_weights` |
| Decor | The scene defaults to 0–3 objects at the back of the table with count weights 6 : 9 : 9 : 6. The standard basket task overrides these with 1 : 0 : 0 : 0, so it adds no decorations. | `look_decor_count_weights` |
| Strong appearance variation | Choose among none, lighting only, surfaces only or both. The default weights are 80 : 0 : 0 : 20, so 20% of episodes get both. Strong lighting uses the `neutral` preset by default. | `look_strong_weights`, `look_strong_lighting` |

- **Lighting presets** switch off the two original scene lights and use four light sources. `original` preserves the original brightness, `neutral` is slightly dimmer overall, `warm_left` brightens the left side with warm light, and `cool_right` brightens the right side with cool light. Each light's intensity gets a multiplier between 0.94 and 1.06, with color temperature jitter of ±100 K.
- **Decor** consists of small boxes or cylinders without collision geometry. They sit along the back of the table, clear of the object and basket.
- **Strong lighting** makes one side much brighter and the other dimmer and moves the light sources. **Strong surface variation** changes the tabletop's roughness, texture scale and tint, and changes the wall colors.
- **Weights** take the form `look_strong_weights = {"none": …, "light": …, "surface": …, "both": …}`. Omitted keys have zero weight. Each task can override the scene defaults. Because `original` has no side lights, episodes with strong lighting skip the preset draw and use `look_strong_lighting`.
- **Random streams** are independent for lighting, decor, strong lighting and strong surface variation (`appearance:<component>`). Enabling, disabling or changing the range of one component leaves the other draws unchanged.

Tasks can override individual parameters in `AppearanceRandomizationCfg` in [src/r2s2r/simulators/isaac/assets/scenes/workcell_sh/scene_cfg.py](../../src/r2s2r/simulators/isaac/assets/scenes/workcell_sh/scene_cfg.py).

| Component | Settings | Defaults |
|---|---|---|
| Lighting | `light_presets` | Four intensity factors and three color temperatures for each of four presets |
| | `light_gain_jitter`, `light_temperature_jitter_k` | Additional intensity multiplier of 0.94 to 1.06 and temperature jitter of ±100 K |
| | `light_environment_intensity`, `light_key_intensity`, `light_side_intensity`, `light_fill_intensity` | Environment 700, key 720, side 2400, fill 3000 (fill is on only for `original`) |
| Decor | `decor_slots_x_m` | Six slots in the back row at x = ±0.16, ±0.365 and ±0.57 m |
| | `decor_x_jitter_m`, `decor_y_m`, `decor_yaw_deg` | x within ±18 mm of the slot, y from 0.27 to 0.32 m, yaw ±35° |
| | `decor_shapes`, `decor_sizes_m`, `decor_heights_m`, `decor_colors` | Uniform draws from 3 shapes, 3 widths, 3 heights and 4 colors |
| | `decor_clearance_m` | At least 0.16 m from the object and basket along y |
| Strong lighting | `strong_environment_scale`, `strong_key_scale` | Environment ×0.35 to 0.55, key ×0.65 to 0.9 |
| | `strong_bright_scale`, `strong_dim_scale` | Bright side ×3 to 4.5, dim side ×0.25 to 0.45 |
| | `strong_warm_k`, `strong_cool_k` | Warm side 3200 to 4100 K, cool side 7200 to 8400 K |
| | `strong_bright_x_m`, `strong_bright_y_m`, `strong_bright_z_m`, `strong_bright_radius_m` | Bright light at x ±0.88 m, y −0.05 to 0.20 m, z 1.15 to 1.45 m, radius 0.35 to 0.50 m |
| Strong surface variation | `strong_roughness`, `strong_uv_scale` | Roughness 0.48 to 0.90, texture magnification 1.35 to 2.05 times |
| | `strong_tints`, `strong_wall_colors`, `strong_wall_roughness` | 4 tabletop tints, 4 colors for the panel and backdrop, roughness 0.8 |

- Strong surface variation draws a texture from `look_textures` that differs from the one already chosen for the episode.
- Find the tabletop images and their roughness values in the scene's `table_textures/` directory. To add a texture, put the image there, add an entry in `catalog.json`, add its name to `look_textures` and register its hash in the asset manifest.
- The number of decor items cannot exceed the number of slots (6). Extend `look_decor_count_weights` to allow more than 3 items.
- Fixed geometry for the new lights and decor, including base light positions and radii and object aspect ratios, comes from the constants at the start of `mdp/appearance.py`.

### Rich appearance

`pick_place_basket_train_rich_dr` adds tabletop PBR maps and transforms, wall textures and basket appearance variation. It also changes the lighting and strong variation weights. These additions are settings in `AppearanceRandomizationCfg`. They default to off so other tasks retain their existing material bindings.

| Component | Settings for this task | Configuration keys (defaults in parentheses) |
|---|---|---|
| Appearance mix | For each product, 3 `clean` and 7 `random` episodes per 10. | Task's `variation["visual_mode"]` (one of each for tasks using the standard mix) |
| Tabletop texture | Draw uniformly from 161 PBR textures. Connect the roughness map (minimum 0.22), normal map (strength 0.85) and metallic map. | `look_textures`, `use_pbr_maps` (off), `pbr_roughness_floor`, `pbr_normal_strength` |
| Tabletop texture transforms | Multiply texture coordinates by 0.75 to 2.5 (larger values give denser tiling), rotate by 0 to 360° and translate randomly. In 35% of episodes, multiply each color channel independently by 0.80 to 1.15. | `table_uv_scale_range` (1 to 1), `table_uv_rotate` (off), `table_uv_offset` (off), `table_tint_prob` (0), `table_tint_range` |
| Wall textures | Place a panel in front of the black backdrop and another in front of the left panel. Draw from 116 seamless textures. The two walls share a texture in half the episodes and draw independently in the rest. Tile once per 1 m, then apply a scale of 0.75 to 1.45 and a random offset. | `look_wall_textures` (empty), `wall_independent_prob`, `wall_uv_tile_m`, `wall_uv_scale_range` |
| Basket appearance | Keep the original white in 35% of episodes. Of the remainder, 30% use a texture and 70% a solid color. Textures come from 141 tabletop textures in four groups (wood, fabric and leather, metal, stone and tile), with box projection and a repeat distance of 0.22 to 0.42 m. For solid colors, draw from 16 colors and multiply each channel by 0.86 to 1.14. Finishes are 12% metallic, 25% glossy clearcoat and otherwise matte to satin (roughness 0.24 to 0.85). Change only the visual mesh material. Collision geometry and physics materials stay fixed. | `basket_appearance` (off), `basket_white_prob`, `basket_texture_prob`, `look_basket_textures` (empty), `basket_colors`, `basket_metallic_prob`, `basket_clearcoat_prob`, `basket_roughness_range` |
| Lighting | The additional `random_rgb` preset draws a separate RGB color for the key light and each of the two side lights. For episodes without strong lighting, the weights for `original`, `neutral`, `warm_left`, `cool_right` and `random_rgb` are 10 : 28 : 14 : 13 : 15. | `light_presets`, `look_lighting_weights` |
| Strong variation | 20% of episodes get strong lighting only. No episodes get strong surface variation. | `look_strong_weights = {"none": 80, "light": 20, "surface": 0, "both": 0}` |

- The sampler draws wall textures and basket appearance last. Toggling either preserves the tabletop texture, lighting preset, decor count and strong variation for a given seed. Tabletop transforms, wall textures and the basket use independent streams (`appearance:table_uv`, `appearance:wall_texture`, `appearance:basket`).
- The fetched assets omit these textures. Import them with [`tools/collect/import_rich_textures.py`](tools.md#import_rich_texturespy) before collection. See `rich_textures_lock.json` in the scene directory for the list. Missing tabletop or wall textures cause the first reset to fail with a list of missing names.
- `tests/unit/collect/test_rich_dr.py` checks that this list has no overlap with the tabletop or basket textures used in appearance OOD evaluation.

## Cameras

**Camera extrinsic perturbations are off by default.** With the default empty `camera_components`, all three cameras keep their calibrated poses even in `random` episodes. Set `self.dr.camera_components = ("extrinsics",)` in the task configuration to enable these perturbations.

When enabled, each camera and its housing move together by a small rigid transform. The three cameras have independent transforms, each fixed for the episode.

| Setting | Default | Meaning |
|---|---|---|
| `head_translation_m` | 0.005 | Maximum translation along each axis for the head camera |
| `wrist_translation_m` | 0.003 | Maximum translation along each axis for a wrist camera |
| `rotation_deg` | 1.0 | Maximum rotation around each axis |
| `camera_components` | `()` | Which perturbations to apply. An empty tuple disables all. `("extrinsics",)` enables extrinsic perturbations. |

The head camera offset stays fixed in the world frame. A wrist camera's offset follows the arm, modeling hand–eye calibration error.

**Intrinsic perturbations are currently unavailable.** In the current Isaac version, changing the focal length or principal point after creating the camera has no effect on the images. Adding `intrinsics` to `camera_components` issues a warning, and the record indicates that the perturbation was not applied.

## Imaging

Each camera has its own parameters for pixel processing after rendering.

| Setting | Default | Meaning |
|---|---|---|
| `sensor_ev` | 0.30 | Exposure offset range in EV |
| `sensor_gain` | 0.035 | Per-channel gain in the range 1 ± 0.035 |
| `sensor_noise_dn` | 1.25 | Gaussian noise standard deviation in intensity levels on a 0–255 scale |
| `sensor_additional` | `False` | Whether to add blur and JPEG compression |
| `blur_sigma_px`, `jpeg_quality` | 0.2–0.7, 85–98 | Ranges used when the preceding option is enabled |

## Change the settings

### Collect only clean episodes

Filter variants at the `plan` stage without changing the code.

```bash
tools/collect/isaac.sh -m r2s2r.cli.collect plan --run runs/clean --task pick_place_basket_train --count 100 --only visual_mode=clean
```

### Turn off visual and physics randomization

Use `pick_place_basket_train_without_physical_visual_randomization` to vary only the layout. It uses only the `clean` appearance and takes mass, center of mass, friction and restitution from the assets. See the task definition in `tasks/pick_place_basket/task_cfg.py`. Setting an event to `None` prevents registration. This is the only way to disable Isaac Lab's native mass and center-of-mass terms.

```bash
tools/collect/isaac.sh -m r2s2r.cli.collect plan --run runs/train_nodr --task pick_place_basket_train_without_physical_visual_randomization --count 100
```

### Change ranges

Override ranges in the task configuration's `__post_init__` or edit the defaults in the task's `RandomizationCfg` and `EventsCfg`. Change shared defaults only when the change applies to all tasks. Use the robot's `robot_cfg.py` for cameras and imaging and the scene's `scene_cfg.py` for appearance.

```python
@register_task("my_task")
@configclass
class MyTaskCfg(PickPlaceBasketTrainCfg):
    def __post_init__(self):
        super().__post_init__()
        self.dr.head_translation_m = 0.003  # Camera
        self.dr.sensor_noise_dn = 2.0  # Imaging
        self.dr.look_strong_weights = {"none": 1}  # Disable strong variation
        self.dr.look_lighting_weights = {"neutral": 1}  # Always use neutral lighting
        self.dr.object_zone = {
            "x_m": (-0.30, 0.30),
            "y_m": (0.32, 0.56),
            "yaw_deg": (-90.0, 90.0),
        }  # Layout region in the station frame
        self.events.mass.params["mass_distribution_params"] = (0.8, 1.2)  # Mass ±20%
        self.events.contact.params["friction_scale"] = (0.8, 1.25)  # Friction multiplier
```

### Disable a physics term

Set the event to `None` to prevent registration.

```python
def __post_init__(self):
    super().__post_init__()
    self.events.com = None  # Disable center-of-mass randomization
    self.events.basket_contact = None  # Disable basket friction randomization
```

The native mass and center-of-mass terms draw from a shared random stream in registration order. Disabling an earlier term changes the values drawn by later terms. Friction uses its own random stream, so disabling it leaves the other terms unchanged.

### Disable a visual term

Override `configure_episode` and remove the term from the active list.

```python
def configure_episode(self, spec, stage):
    super().configure_episode(spec, stage)
    self.dr.active_terms = tuple(term for term in self.dr.active_terms if term != "sensor")
    return self
```

The available names are the fields of the task's `EventsCfg`. For `pick_place_basket`, these are `layout`, `appearance`, `camera`, `sensor`, `mass`, `contact`, `com`, `basket_mass` and `basket_contact`.

### Change how appearance is sampled

The task's `configure_episode` calls the scene's `mdp.sample_look` (`assets/scenes/workcell_sh/mdp/appearance.py`). For a different sampling scheme, such as stratified quotas, call your own function in `configure_episode` and write its outputs to `self.dr.texture`, `self.dr.lighting`, `self.dr.decor_count` and `self.dr.appearance_parts`.

## After making changes

1. **Start a new run directory.** Changing any range changes the configuration fingerprint.
2. **Run the review tool.** It enables each randomization term in turn, renders images, reads back the physics parameters and verifies the values.

   ```bash
   tools/collect/isaac.sh tools/collect/dr_review/review.py
   ```

   Start with `sheet.jpg` in `runs/dr_review/`. See [tools.md](tools.md) for usage.
3. If you changed camera code, also run `tools/collect/isaac.sh tests/unit/collect/sim_checks.py check_camera_projection`. It projects objects into pixel coordinates using the recorded camera parameters and compares them with the image.

## Add a randomization term

1. Start with an event function `f(env, env_ids, ...)` in the task's `mdp/` directory. Use `rng_for(env, "name")` to get a random stream and `report(env, "name", value)` to record the sampled value.
2. Register the event last in the task's `EventsCfg` and add its range to the task's `RandomizationCfg`. For an image-only term, also specify which episodes and stages enable it in `configure_episode`.
3. Restore the original state before applying the event. If the term is absent from `active_terms`, stop after restoring the state. See `camera.py` and `appearance.py` for examples.

Move the event into shared code once a second task needs it. Make entity names and ranges parameters. Put robot-specific events in the robot's `mdp/`, scene-specific events in the scene's `mdp/`, and reusable events independent of both in `src/r2s2r/simulators/isaac/common/mdp/events/`.

## Known limitations

- **Only one environment is supported.** Events read the global configuration.
- Mass and center-of-mass events run at every reset. The basket task uses the recorded resting face to apply zero center-of-mass offset to bottles and cans lying on their sides. Upright bottles, upright cans and other products keep the regular range.
- **To reproduce an appearance, check multiple settings.** `look_strong_weights` controls the sampling weights for strong lighting, strong surface variation and their combination. Also check the lighting presets and imaging perturbations.
- **Camera intrinsic perturbations are unavailable**, as covered above.
