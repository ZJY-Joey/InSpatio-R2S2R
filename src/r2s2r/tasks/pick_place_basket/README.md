# `src/r2s2r/tasks/pick_place_basket/`

Task `pick_place_basket`: single-object pick-and-place into a basket.

- **Module:** Tasks, layer 5

## Purpose

PiPER dual-arm, tabletop, static scene: pick one object off the table and place it into a shallow basket. The expert chooses the arm; the instruction does not name it.

## Put here

- [`__init__.py`](__init__.py) defines the original station IDs. The [public catalog](../../../../manifests/README.md#paper-object-packages) uses anonymized IDs.
- [`task_cfg.py`](task_cfg.py) defines the basket configurations, variation ranges and default expert.
- [`expert.py`](expert.py) implements `run(ctx)`. [`mdp/`](mdp/README.md) handles layout sampling and the collection and evaluation success checks. [`tall_round.py`](tall_round.py) holds rules shared by the expert and the checks.

## Do not put here

- Results → `docs/results/`; world package → `manifests/`.
- Asset data (USD, textures, `asset_manifest.json`) → `$R2S2R_ASSET_ROOT/assets/`, fetched with the [asset tools](../../../../tools/collect/README.md).

## Rules

- Choose a [registered name](#task-configs) for `r2s2r collect plan --task`. To add a variant, follow the [task guide](../README.md#add-a-task-or-variant).
- Real-robot results report successes, attempts and test conditions, with in-distribution and out-of-distribution placements reported separately.
- The layout ranges and the expert's constants are tuned for the reference PiPER dual-arm workcell (`workcell_sh`) and the `piper_dual` robot; validate them again for another scene or robot.

## Imports

- As for `src/r2s2r/tasks/`.

## Status

V1.0 includes the following configurations. Run `task_cfg.py`, `expert.py` and `mdp/` in Isaac Sim's Python with Isaac Lab and Pinocchio. These modules are listed in `ISAAC_AT_IMPORT` in [the import tests](../../../../tests/unit/test_imports.py).

The reference products are available separately to authorized users. Fetch the base set with `tools/collect/fetch_assets.py`. For Object OOD, follow the [asset preparation steps](../../eval/README.md#object-ood).

## Task configs

| `r2s2r collect plan --task` | Products (numbers abbreviate `Capture_RI_<NNN>`) | LeRobot split |
|---|---|---|
| `pick_place_basket_workspace` | Objects staged in the [current workcell](../../../../manifests/README.md#run-the-basket-expert-in-isaac-sim), with their authored physics and no visual randomization | `test` |
| `pick_place_basket_train_small` | 003, 006, 008, 009, 020, 023 | `train` |
| `pick_place_basket_train` | the small set plus 001, 002, 004, 005, 011, 012, 014, 015, 017, 018, 019, 021, 024, 025, 026, 027 | `train` |
| `pick_place_basket_eval_object_ood` | All ten [`OBJECT_OOD_SKUS`](__init__.py) with Rich DR | `test` |
| `pick_place_basket_train_without_physical_visual_randomization` | as `pick_place_basket_train` | `train` |
| `pick_place_basket_train_rich_dr` | as `pick_place_basket_train` | `train` |
| `pick_place_basket_train_appearance_ood` | as `pick_place_basket_train` (evaluation only, `r2s2r eval`) | `train` |

`pick_place_basket_train_without_physical_visual_randomization` randomizes only the layout (positions and yaw of object and basket, the resting face of boxes). It uses the `clean` look only, no camera or imaging perturbation, and the mass, center of mass, friction and restitution each asset authored: no physics randomization term is registered (the table keeps its fixed contact material). Until 2026-12-08 friction and restitution were instead fixed at the midpoints of the main randomization ranges, the same for every product (object static 0.425, dynamic 0.35, restitution 0.075; basket static 0.525, dynamic 0.42, restitution 0.06); data collected with this task before that date has those values.

`pick_place_basket_train_rich_dr` is `pick_place_basket_train` with a richer look; products, layouts, physics, camera and imaging randomization are the same. Of every ten episodes of a product, three are `clean` and seven `random` (`variation["visual_mode"]` lists them in that proportion). A `random` episode draws the tabletop from 161 PBR textures, with their roughness, normal and metallic maps, at a random scale, rotation and offset; covers the backdrop and the left panel with seamless wall textures (116 candidates; the two walls share one in half of the looks); changes the visual material of the basket in 65% of the looks (a solid color with a matte, glossy or metallic finish, or a box-projected texture); and lights the scene with one random RGB color per light (`RANDOM_RGB`) in 15% of the looks and with strong light in 20%. There is no strong surface and no decor. The textures are Poly Haven scans (CC0) named in `rich_textures_lock.json` next to the scene config; none of them is an appearance OOD texture. They are not in the fetched asset data: `tools/collect/import_rich_textures.py` downloads them into the asset root, and a missing tabletop or wall texture stops the first reset with its name.

Simulation Environment OOD (`pick_place_basket_train_appearance_ood`) varies the tabletop, walls, basket and lighting in every episode. It samples one of eight table textures, one of six paired wall backgrounds, one of six basket textures and random RGB colors for the key and side lights. It keeps the training products, layouts, physics, camera and imaging randomization. Only the `random` visual mode is used. Prepare the textures and wall images with [the import tool](../../../../docs/collect/tools.md#import_ood_texturespy) before evaluation. The first reset reports any missing assets.

`--only sku=...` filters products within the selected task. To resume or re-render a run planned under the older name `pick_place_bin`, check out the `code_commit` recorded in its `plan.json`.

| Item | Content |
|---|---|
| Instruction | `Pick up the object and place it in the basket.` (and its Chinese counterpart), without naming the product (since 2026-12-04; before: `Pick up the {object} and place it in the basket.`) |
| Base assets | 27 photographed products `Capture_RI_001`–`Capture_RI_027` (boxes, cans, bottled drinks, a gum jar, milk cartons, a biscuit pack, a candy bar, a soap box, a sausage), asset version `photo-agent-27-v4`. Masses are weighed from the packaged items used on the real robot; some drink bottles are not full (16 bottled drinks, 0.17–0.34 kg). Each product's Chinese and English names are `label_zh` and `label_en` in the asset manifest |
| Variations | Each product has a `clean` and a `random` look. Layout, resting face and arm are not variations |
| Scene | Object and basket are placed at random in wide regions, and boxes change their resting face: ranges in `RandomizationCfg` in `task_cfg.py` (station frame), rules in `mdp/layout.py` |
| Look | `random` entries change the table texture and the lights as usual, but place no decor objects (`RandomizationCfg.look_decor_count_weights = (1, 0, 0, 0)`) |
| Success | The object's center of mass is inside the basket cavity; its shape stays within the inner walls and its lowest point is near the basket floor; the object is at rest; neither gripper is in contact. An upright tall bottle on the basket floor may have its center of mass above the rim (`mdp/success.py`, `tall_round.py`) |
| Evaluation success | `r2s2r eval` judges with the config's method `eval_success()` (`mdp/success.py:object_placed_in_container`): as above, but the object need not be at rest, any object standing on the basket floor may have its center of mass above the rim, and only its shape below the rim must stay within the inner walls. Collection keeps the check above. A method, not a config field, so the config hash of planned runs does not change |
| Expert | `expert.py:run` |

## Layout

Station frame: origin at the midpoint between the two arm bases, x from the left arm base to the right arm base, y toward the far side of the table.

| | x | y | yaw |
|---|---|---|---|
| Object | −0.45 to 0.45 m | 0.28 to 0.62 m | any |
| Basket | −0.28 to 0.28 m | 0.34 to 0.56 m | ±90° (every orientation of the rectangular basket) |

- Geometric filter: object and basket keep clear of the table edges, the left wall and the backdrop, and stay in the head camera's view; the object's footprint and the basket's outline are at least 2 cm apart.
- Arm-distance pre-filter: at least one arm is 0.24–0.65 m from the object and 0.28–0.585 m from the basket. Distance only, no inverse kinematics.
- Resting face: the toothpaste box, the two milk cartons, the biscuit pack and the soap box have 4 each; the candy bar rests upright or flipped, half and half; the other products use their default face only. Each entry draws one face from its seed, and keeps it when the layout is retried.
- Reachability is left to the expert: when neither arm can plan, the expert raises `LayoutInfeasible` and the collector tries the next layout; this is not a failure.
- Edges of the regions: below about y = 0.29 m the object leaves the head camera's view; below about y = 0.35 m the near side of the basket does; when the object is more than 0.65 m from the nearer base, earlier experts never succeeded.

## Expert

Reference scripted expert (v2, updated 2026-12-09). Phases, in order: `pregrasp`, `approach`, `close`, `lift`, `lift_hold`, `transfer`, `lower`, `release`, `retreat`, `home`.

1. **Arm choice and planning:** each arm is ordered by object-weighted reach (`1.4 * dist_item + 0.8 * dist_bin + 0.6 * max(...)`) and both arms are compared unless the first arm is demonstrably the closer, high-margin, deep-insert choice; the higher-scoring plan wins. If neither plans, raise `LayoutInfeasible`.
2. **Reach:** initial pose → pregrasp → (straight line) grasp pose, with blended corners between waypoints and no stops; the gripper stays strictly at full opening (`100 mm`) throughout `pregrasp` and `approach`, then waits up to `0.30 s` (`skills.settle`, `0.015 rad` tolerance) until the arm physically settles at the grasp pose.
3. **Close:** once settled at the grasp pose, command opening straight to `0` (`direct=True`) until both fingers have stable contact; give up without contact.
4. **Lift:** straight up off the table (`50 mm` initial lift-off for two-stage lifts), then to carry height (`75 mm` above the basket rim, `55 mm` fallback on extreme reach). Afterwards check that the object rose at least 65% of the expected rise and cleared the rim by at least `10 mm`, that both fingers still feel force and that the basket was not disturbed.
5. **Transfer and lower:** recompute the place pose from the measured in-hand pose and the current basket pose, move above the basket (rejecting joint-space fallback paths whose held bottom sags below `rim + 35 mm` and keeping at least `15 mm` rim margin during transfer and corner blend) and lower. An in-hand shift above 48 mm counts as a slip; a basket moved by more than 23 mm or tilted by more than 8° aborts.
6. **Release and return:** open; for side-grasped tall bottles pull back horizontally away from the bottle body before arching above the basket and returning to the initial pose.

Planning (`plan_pick_place`, a pure function that does not touch the simulator):

- Grasps: enumerate the object's horizontally graspable axes, grasp offsets along the long axis, approach tilt (0° to 58°; tall round bottles and cans use 58° to 82° ordered by base distance to grasp the lower-middle body `0.28–0.55 h` from the side with deep `8–28 mm` insertion) and approach directions. Upright round objects (`is_round_upright`) search a frontal radial fan with orthogonal level jaws (`zero roll`) and use an axisymmetric `RadialProfile` (`gripper_geometry.py`) instead of a square bounding box. Of the two wrist flips only the one with the wrist camera above the gripper is planned (`MAX_TCP_X_UP = 1e-6`).
- Three passes: first only straight / narrow-frontal grasps with level placement; then slight placement tilt, wider round fan and finer tilt steps; only then rotated grasp angles. Each pass tries at most 120 grasp directions (`MAX_DIRECTIONS_PER_PASS`; 60/45 in passes 2/3 for round objects). The limit is a count, not a time, so a layout gives the same plan on every machine.
- Collision (`r2s2r.collect.experts.planning.collision`): the whole arm, gripper, palm, wrist camera and the held object against the table, the left wall, the backdrop, the basket (cavity and walls separately, 8.5 mm walls) and the other arm, at waypoints and along the transitions between them.
- Placement: several positions and orientations inside the basket are tried; the object must fit and the gripper must not touch the basket walls on release.
- The expert does not use images.

## Success-rate records

Historical simulation measurements from earlier implementations and the current expert.

- **Frontal 100 mm full-open grasp, radial profile, arm-choice and carry-clearance fixes**, 2026-12-09, assets `photo-agent-27-v4`, 27 products × 5 = 135 episodes (`pick_place_basket_train` 110 + `pick_place_basket_eval` 25, `clean`, seed `20261209`, collection retries enabled), simulation: 135/135 task success and 135/135 `STRICT_PASS` (`tools/collect/expert_eval/metrics.py` with `#36` fixed), 2 execution retries (133/135 first-try of planned) and 13 `LayoutInfeasible` resamples; pre-close opening strictly 100.0 mm across all 135 episodes, `close` frame 0 command 0.0 mm; tall bottles (90 episodes) frontal angle median 0.0° (max 30.1°), insertion 10.1–26.7 mm (median 18.3 mm), grasp height 41.2%–54.9% (median 41.9%); transfer rim clearance min 36.6 mm (median 71.9 mm); basket shift 95th percentile 0.0 mm (max 2.3 mm).

- **Friction scaled from each asset's own values, table material 0.9 / 0.8**, 2026-12-08, assets `photo-agent-27-v4`, the `dev` group (88 train entries plus 20 eval entries, `clean`, seed 3001), simulation: a plan was found for 102/108; after planning, execution succeeded 99/102. The three failures: a bottle resting on the rim (1), the object not in the basket at the end (2). On the same seeds and the same day, the code before this change (one friction range for all products, no table material) gave 102/108 and 101/102.
- **Assets `photo-agent-27-v4`**, 2026-12-06, the `dev` group (88 train entries plus 20 eval entries): a plan was found for 102/108; after planning, execution succeeded 102/102. On the same seeds, assets `profile-27-v2` gave 102/108 and 101/102.
- **Assets `profile-27-v2`**, 2026-12-05, 108 seeds: plan found 101/108; executed 98/101; first-try success 98/108. Bottled drinks: 62/64. Basket displacement: 95th percentile 0.8 mm, maximum 32 mm (one entry, aborted by the expert). Time per entry including planning: median 4.8 s, 90th percentile 10.4 s, maximum 27 s. The three execution failures: a tall bottle or long box resting on the rim (2), the basket pushed 32 mm during placement and aborted (1).
- **Before the asset update** (26 products plus an older sausage scan), 2026-12-05, 108 entries (27 products × 4, seed 3001), 200 Hz physics: plan found 101/108; executed 93/101; first-try success 93/108. The eight failures were all bottles above 18 cm: resting on the rim (5), slipping during lift or transfer (2), no collision-free placement after lifting (1).

During collection each entry may fail execution up to 3 times and try up to 20 layouts, so the final success rate of entries is higher than the first-try rate above. One small end-to-end batch on the older assets (`plan --count 16 --seed 5`, 8 products × 2) passed physics 16/16 (14 on the first try), rendering 16/16 and exported 16 episodes with 3265 frames; this only shows that the pipeline runs, not a success rate.

## Known issues

- A tall bottle resting on the basket rim after placement is the main cause of execution failures.
- Objects close to the basket are harder: below 2 cm of clearance the planning failure rate doubles, hence the 2 cm minimum; layouts with 2–6.8 cm clearance fail execution about 18% of the time, more than layouts far from the basket.
- A layout that cannot be planned searches all three passes, up to about half a minute.
- Heavy-item threshold (`HEAVY_MASS_KG = 0.14 kg`) and body grasp height/insertion bands were retuned on 2026-12-09 for `photo-agent-27-v4` half-full bottles.
