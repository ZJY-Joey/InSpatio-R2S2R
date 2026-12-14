# Single-object pick-and-place with `pick_place_basket`

Pick up one product from the table and place it in a shallow basket. The expert chooses the arm. The instruction leaves that choice open.

| Task configuration | Products (numeric IDs have the prefix `Capture_RI_`) | LeRobot split |
|---|---|---|
| `pick_place_basket_workspace` | [Public objects staged in the workcell](../../manifests/README.md#run-the-basket-expert-in-isaac-sim), with their authored physics and clean appearance | `test` |
| `pick_place_basket_train_small` | 003, 006, 008, 009, 020, 023 | `train` |
| `pick_place_basket_train` | The small training set plus 001, 002, 004, 005, 011, 012, 014, 015, 017, 018, 019, 021, 024, 025, 026, 027 | `train` |
| `pick_place_basket_eval_object_ood` | The 10 products in the [Object OOD list](../../src/r2s2r/tasks/pick_place_basket/__init__.py) | `test` |
| `pick_place_basket_train_without_physical_visual_randomization` | Same as `pick_place_basket_train` | `train` |
| `pick_place_basket_train_rich_dr` | Same as `pick_place_basket_train` | `train` |
| `pick_place_basket_train_appearance_ood` | Same as `pick_place_basket_train`, for [Environment OOD evaluation](../../src/r2s2r/eval/README.md#simulation-environment-ood) only | `train` |

`pick_place_basket_eval_object_ood` evaluates 10 objects held out of training under a common protocol. First import the [objects](tools.md#import_object_oodpy) and [Rich DR textures](tools.md#import_rich_texturespy). Each seed gives 100 trials, 10 per object. Pass `--first-draw` to use the first layout sampled for each trial. See the [evaluation commands](../../src/r2s2r/eval/README.md#run).

`pick_place_basket_train_without_physical_visual_randomization` randomizes only the layout, including the positions and orientations of the object and basket and the resting face of boxed products. It uses only the `clean` appearance with no camera or imaging perturbations. Mass, center of mass, friction and restitution come from the assets. The task registers no physics randomization terms and still binds the fixed table material.

Before 2026-12-08, this task fixed friction and restitution at the midpoints of the main randomization ranges for all products. Data collected before that date uses static friction 0.425, dynamic friction 0.35 and restitution 0.075 for the object, and static friction 0.525, dynamic friction 0.42 and restitution 0.06 for the basket.

`pick_place_basket_train_rich_dr` adds more appearance variation to `pick_place_basket_train`. The products and the randomization of layout, physics, cameras and imaging stay the same. For each product, every 10 episodes include 3 `clean` and 7 `random` episodes.

- Each `random` episode draws from 161 PBR tabletop textures with roughness, normal and metallic maps, then randomizes scale, rotation and translation. The black backdrop and left panel use seamless wall textures from a set of 116. The walls share a texture in half of the episodes.
- In 65% of randomized episodes, the basket gets a new visual material, either a solid color with a matte, glossy or metallic finish, or a texture.
- Each light gets its own random color in 15% of randomized episodes. Another 20% use stronger lighting. The task applies no strong surface variation and adds no decor.

These CC0 scans from Poly Haven are listed in `rich_textures_lock.json` next to the scene configuration. They do not overlap with the tabletops used for appearance OOD evaluation. Import them with [`tools/collect/import_rich_textures.py`](tools.md#import_rich_texturespy) before collection because the fetched assets omit them. See [Domain randomization](randomization.md#rich-appearance) for the ranges.

`--only sku=...` filters products within the selected task. To resume collection or render missing episodes from an older `pick_place_bin` run, use the `code_commit` recorded in its `plan.json`.

| Item | Details |
|---|---|
| Instruction | `Pick up the object and place it in the basket.` and its Chinese equivalent, [`instruction_zh`](../../src/r2s2r/tasks/pick_place_basket/task_cfg.py). Since 2026-12-04, the instruction omits the product name. It previously read `Pick up the {object_en} and place it in the basket.` |
| Base assets | 27 photographed products `Capture_RI_001`–`Capture_RI_027` (toothpaste boxes, cans, bottled drinks, a gum jar, milk cartons, a cookie box, a candy bar, a soap box and a ham sausage), asset version `photo-agent-27-v4`. Masses come from weighing the packaged items used in the real-robot trials. Some bottles were only partially full (16 bottled drinks, 0.17–0.34 kg). The asset manifest stores Chinese and English names in `label_zh` and `label_en`. |
| Variants | The layout-only configuration uses only `clean`, and Environment OOD evaluation uses only `random`. All other configurations above support both `clean` and `random` appearances. Layout, resting face and arm choice are separate from the variant. |
| Scene | The object and basket each occupy a random position within a broad region. Boxed products can also change resting face. See `RandomizationCfg` in `task_cfg.py` for station-frame ranges and `mdp/layout.py` for the rules. |
| Appearance | `random` episodes vary the tabletop texture and lighting as usual, with no decor (`RandomizationCfg.look_decor_count_weights = (1, 0, 0, 0)`). |
| Collection success | The object's center of mass lies inside the basket cavity. Its shape stays within the inner walls, and its lowest point is near the basket floor. The object is at rest and both grippers are free of contact force. An upright tall bottle resting on the basket floor may have its center of mass above the rim (`mdp/success.py`, `tall_round.py`). |
| Evaluation success | `r2s2r eval` calls the task configuration's `eval_success()` method (`mdp/success.py:object_placed_in_container`). The object can still be moving. Any object standing on the basket floor may have its center of mass above the rim. Only the part of the object below the rim must stay within the inner walls. Collection still uses the check in the previous row. |
| Expert | `expert.py:run` |

## Layout

The station frame has its origin midway between the two arm bases. The x-axis points from the left base toward the right base. The y-axis points toward the far side of the table.

| Entity | x | y | Yaw |
|---|---|---|---|
| Object | −0.45 to 0.45 m | 0.28 to 0.62 m | Any |
| Basket | −0.28 to 0.28 m | 0.34 to 0.56 m | ±90° (all orientations of the rectangular basket) |

- **Geometry.** Both the object and basket must stay clear of the table edges, within the boundaries of the left panel and black backdrop, and in the head camera's field of view. The object's footprint must be at least 2 cm from the basket's outer outline.
- **Arm distance.** At least one arm must be 0.24–0.65 m from the object and 0.28–0.585 m from the basket. This preliminary filter uses distance alone, without solving inverse kinematics.
- **Resting face.** The toothpaste box, both milk cartons, cookie box and soap box each have 4 possible faces. The candy bar rests upright or flipped with equal probability. Other products use only their default faces. The episode seed selects a face, which stays fixed across layout retries.
- **Reachability.** When neither arm can complete a plan, the expert raises `LayoutInfeasible`. The collector tries the next layout without counting an execution failure.
- **Region boundaries.** Below about y = 0.29 m the object leaves the head camera's view. Below about y = 0.35 m the near side of the basket leaves the frame. Earlier experts never succeeded with the object more than 0.65 m from the closer base.

## Expert

The reference scripted expert (v2, updated 2026-12-09) runs through `pregrasp`, `approach`, `close`, `lift`, `lift_hold`, `transfer`, `lower`, `release`, `retreat` and `home`, in that order.

1. **Select an arm and plan.** Rank the arms by `1.4 × object distance + 0.8 × basket distance + 0.6 × max(object distance, basket distance)`. Plan with both arms and keep the higher-scoring plan unless the closer arm meets all five conditions for early selection. It must have a short reach, ample margin, a path that avoids crossing the basket, a deep grasp and a high score. If neither arm yields a plan, raise `LayoutInfeasible`.
2. **Reach.** Move from the initial pose to the pregrasp pose, then in a straight line to the grasp pose. Blend the corners without stopping. Keep the gripper fully open (`100 mm`) throughout `pregrasp` and `approach`. At the end of the approach, wait for the measured joint angles to settle (`skills.settle`, tolerance `0.015 rad`, limit `0.30 s`).
3. **Close.** On the first frame after settling, command an opening of `0` (`direct=True`). Close until both fingers have stable contact. Abort if they fail to make contact.
4. **Lift.** Lift vertically off the table (`50 mm` for the first part of a two-stage lift), then to the carry height of `75 mm` above the rim, with a `55 mm` fallback near reach limits. Verify that the object rose at least 65% of the expected distance, its bottom clears the rim by at least `10 mm`, both fingers still feel force and the basket has stayed in place.
5. **Transfer and lower.** Recompute the placement pose from the measured pose of the object in the gripper and the current basket pose. Keep at least `15 mm` of rim clearance throughout transfer and corner blending. When falling back to joint interpolation, reject paths where the bottom drops below the rim height plus `35 mm`. Move over the basket and lower the object. A shift of more than 48 mm in the gripper counts as a slip. Abort if the basket moves more than 23 mm or tilts more than 8°.
6. **Release and return.** Open the gripper. For tall round bottles grasped from the side, first withdraw horizontally opposite the approach direction to clear the bottle body, then return home in a high arc to avoid hitting the cap.

The planner, `plan_pick_place`, is a pure function that runs independently of the simulator.

- **Grasp candidates.** Enumerate horizontal grasp axes, offsets along the object's long axis, approach tilt (0° to 58°) and approach directions. For tall round bottles and cans, adapt the side approach tilt to the distance from the base, between 58° and 82°. Grasp the lower to middle part of the body at `0.28–0.55 h` with `8–28 mm` of insertion. For upright round objects (`is_round_upright`), search a frontal fan around the radial direction from the arm base. Lock the closing axis horizontally, perpendicular to the approach axis, with zero roll. Check clearance using the axisymmetric envelope `RadialProfile` (`gripper_geometry.py`) in place of a square bounding box. Since 2026-12-08, the planner has considered only the wrist flip that keeps the wrist camera above the gripper. The other flip puts the camera below the gripper and inverts the image.
- **Three search passes.** First try straight grasps or a narrow frontal fan with level placement. If that fails, allow slight placement tilt, a wider fan and finer tilt increments. Try rotated grasp angles only in the final pass. Each pass tries at most 120 grasp directions (`MAX_DIRECTIONS_PER_PASS`), reduced to 60 and 45 in passes 2 and 3 for round objects. The fixed candidate count makes plans for a given layout reproducible across machines regardless of speed.
- **Collision checks.** At each waypoint and throughout each transition, `src/r2s2r/collect/experts/planning/collision.py` checks the entire arm, gripper, palm, wrist camera and held object against the table, left panel, black backdrop, basket and other arm. It models the basket cavity separately from its 8.5 mm walls.
- **Placement.** Try multiple positions and orientations in the basket. The object must fit, and the gripper must clear the walls on release.
- The expert uses no images.

## Simulation success rates

**2026-12-09, after the grasp, arm selection and carry clearance fixes.** The expert kept the opening at 100 mm until the arm settled, then closed the gripper. For round objects, it used deep frontal grasps and an axisymmetric envelope. With `photo-agent-27-v4`, the run covered 27 products × 5 episodes each, or 135 episodes total (110 `pick_place_basket_train` and 25 `pick_place_basket_eval`, `clean`, seed `20261209`, collection retries enabled).

- The task succeeded in 135/135 episodes, and 135/135 passed the strict check in `tools/collect/expert_eval/metrics.py` after the fix for `#36`. Execution succeeded on the first try after planning in 133/135 episodes. The run needed 2 execution retries and 13 layout changes after `LayoutInfeasible`.
- In all 135 episodes, the gripper stayed at 100.0 mm until closing and received a 0.0 mm command on the first closing frame.
- Across 90 tall-bottle episodes, the median deviation from a frontal grasp was 0.0° (maximum 30.1°). Insertion depth ranged from 10.1 to 26.7 mm (median 18.3 mm). Grasp height ranged from 41.2% to 54.9% of the bottle height (median 41.9%).
- Minimum rim clearance during transfer was 36.6 mm (median 71.9 mm). Basket displacement at the 95th percentile was 0.0 mm (maximum 2.3 mm).

**2026-12-08, after scaling asset friction and binding the 0.9 / 0.8 table material.** The `dev` run with `photo-agent-27-v4` used 88 training and 20 evaluation episodes (`clean`, seed 3001), with one attempt per episode. Planning succeeded in 102/108 and execution succeeded in 99/102 planned episodes. One bottle came to rest on the rim, and two objects ended up outside the basket. On the same day and seeds, the earlier code with a shared friction range for all products and no table material achieved 102/108 and 101/102, respectively.

**2026-12-06, assets `photo-agent-27-v4`.** The `dev` group had 88 training and 20 evaluation episodes with one attempt each. Planning succeeded in 102/108 and execution succeeded in 102/102 planned episodes. On the same seeds, `profile-27-v2` achieved 102/108 and 101/102, respectively.

**2026-12-05, assets `profile-27-v2`.** The comparison used the same 108 seeds with one attempt each. Results were stored in `runs/expert_eval/assets_v2__pick_place_bin__dev/`, which Git ignores.

| Metric | Updated assets | Earlier assets (next table) |
|---|---|---|
| Plan found | 101/108 (93.5%) | 101/108 (93.5%) |
| Execution success after planning | 98/101 (97.0%) | 93/101 (92.1%) |
| First-attempt success | 98/108 (90.7%) | 93/108 (86.1%) |
| 16 bottled drinks | 62/64 succeeded | 55/64 succeeded |
| Photographed ham sausage `Capture_RI_027` | 3/4 succeeded, 1 had no plan | 3/4 also succeeded with the older scan |
| Basket displacement | 95th percentile 0.8 mm, maximum 32 mm (1 episode aborted by the expert) | 95th percentile 2.4 mm, maximum 10.1 mm |
| Time per episode including planning | Median 4.8 s, 90th percentile 10.4 s, maximum 27 s | Median 7.6 s, 90th percentile 30.5 s, maximum 139 s |

Of the 3 execution failures, 2 left a tall bottle or a long box resting on the rim. In the other, the expert aborted when placement pushed the basket 32 mm. The lighter bottles no longer slipped. Reducing the shape point count by 90% more than doubled planning speed.

**2026-12-05, before the asset update (26 products plus the older sausage scan).** The `physics` subcommand in `tools/collect/expert_eval` ran 108 episodes from the `dev` group (27 products × 4 episodes each, seed 3001) with 200 Hz physics and **one attempt per episode**.

| Metric | Result |
|---|---|
| Plan found | 101/108 (93.5%). For the 7 infeasible layouts, collection would try another layout without recording an execution failure. |
| Execution success after planning | 93/101 (92.1%) |
| First-attempt success | 93/108 (86.1%) |
| 8 execution failures | 5 tall bottles rested on the rim, 2 slipped during lift or transfer, and 1 had no collision-free placement after lifting. All were bottles at least 18 cm tall. |
| Ham sausage | 3/4 succeeded, 1 had no plan |
| Basket displacement | 95th percentile 2.4 mm, maximum 10.1 mm |
| Time per episode including planning | Median 7.6 s, 90th percentile 30.5 s, maximum 139 s |

During collection, each episode allows up to 3 execution failures and 20 layout changes. These retries can raise the final episode success rate above the first-attempt rate reported here.

A small end-to-end run on the earlier assets that day used `plan --count 16 --seed 5` with 2 episodes each for 8 products (toothpaste box, cola bottle, slim cola can, milk carton, cookie box, candy bar, soap box and ham sausage). Physics succeeded in 16/16 episodes, 14 on the first attempt and 2 on the second. All 16/16 passed render checks. The export contained 16 episodes and 3265 frames, all with the generic instruction. This small sample verifies the pipeline only. It is too small to estimate a success rate.

## Known issues

- When the bottle body is longer than the basket's inside width, it can come to rest diagonally across the rim after release. Check the bottle orientation, landing point and final contacts.
- Planning fails twice as often when the gap between object and basket falls below 2 cm, which is why the minimum is 2 cm. Execution fails in about 18% of layouts with a 2–6.8 cm gap, more often than for objects farther from the basket.
- An infeasible layout requires all three search passes and can take about half a minute.
- On 2026-12-09, the heavy-object threshold (`HEAVY_MASS_KG = 0.14 kg`) and the bottle grasp height and insertion depth ranges were retuned for the half-full bottles in `photo-agent-27-v4`.
