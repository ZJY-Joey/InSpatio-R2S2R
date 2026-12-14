"""Single-object basket placement: pick up one product from the table and put it in the basket.
The expert decides which arm to use; the instruction does not specify it.

This file is the complete task definition, in three parts from top to bottom:
- RandomizationCfg: layout ranges (camera and imaging ranges are inherited from the robot,
  appearance ranges from the scene);
- EventsCfg: which events run in order on reset, and which entity each physics randomization
  acts on;
- PickPlaceBasketCfg: scene and robot, actions, observations, instructions, variants, success
  check, expert, and the meaning of each variant key.
Layout rules and the success check are implemented in mdp/. The layout ranges and the expert's
constants are tuned for the reference PiPER dual-arm workcell (scene + dual-arm Piper); re-validate
when changing the scene or robot.

The base set has 27 captured assets (Capture_RI_001–Capture_RI_027, photo-agent-27-v4; 027 is the
captured ham sausage, whose mass is the weighed value of the real item incl. packaging used on
the real robot; some drink bottles are not full). Layout sampling uses one region in the station frame.
"""

from isaaclab.envs.mdp import randomize_rigid_body_com
from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass

from r2s2r.simulators.isaac.assets.mounting import scene_with_robot
from r2s2r.simulators.isaac.assets.registry import get_container, get_object, get_scene, manifest
from r2s2r.simulators.isaac.assets.robots.piper_dual import mdp as robot_mdp
from r2s2r.simulators.isaac.assets.robots.piper_dual import robot_cfg
from r2s2r.simulators.isaac.assets.scenes.workcell_sh import mdp as scene_mdp
from r2s2r.simulators.isaac.assets.scenes.workcell_sh import scene_cfg
from r2s2r.simulators.isaac.assets.scenes.workcell_sh.mdp.appearance import RANDOM_RGB
from r2s2r.simulators.isaac.base_cfg import BaseTaskCfg, SuccessCfg
from r2s2r.simulators.isaac.common import randomization_cfg as base
from r2s2r.simulators.isaac.common.mdp import events
from r2s2r.tasks.registry import register_task

from . import OBJECT_OOD_SKUS, TRAIN_SKUS, TRAIN_SMALL_SKUS, _skus, mdp
from .mdp.layout import rest_faces

SCENE, ROBOT = scene_cfg.NAME, robot_cfg.NAME  # reference PiPER dual-arm workcell
VISUAL_TERMS = ("appearance", "camera", "sensor")  # image-only terms; matter only at render


BOTTLES_AND_CANS = _skus(*range(2, 20), 22, 26)


class TargetCenterOfMass(randomize_rigid_body_com):
    """Lying bottles/cans use the nominal CoM; upright bottles/cans and other products keep the
    task's randomization range."""

    def __call__(self, env, env_ids, com_range, asset_cfg):
        sku = env.cfg.objects[asset_cfg.name]
        placement = getattr(env, "dr_report", {}).get("layout", [])
        if sku in BOTTLES_AND_CANS and placement:
            face = rest_faces(sku)[placement[0]["rest_face"]]
            if abs(face[2, 2]) < 1e-6:  # bottle's own z axis is level after rest-face rotation
                com_range = dict.fromkeys("xyz", (0.0, 0.0))
        super().__call__(env, env_ids, com_range, asset_cfg)


@configclass
class RandomizationCfg(robot_cfg.CameraRandomizationCfg, scene_cfg.AppearanceRandomizationCfg):
    """Randomization ranges. Layout is defined here; camera and imaging ranges live in the robot
    config and appearance ranges in the scene config. All fields are merged at this level; to
    change them, edit self.dr in the task's __post_init__
    (e.g. self.dr.camera_components = ("extrinsics",))."""

    # —— Layout ranges, in the station frame (station_frame in mdp/layout.py) ——
    # Origin at the midpoint between the two arm bases; x axis from the left arm base to the right
    # arm base (rightwards along the table front edge; the bases sit near x = ±0.30); y axis points
    # into the table. x, y are the centre of the object's (or basket's) footprint on the table.
    # Yaw 0° means the object's own x axis is along the station x axis; basket yaw 0° means its
    # long side runs along the table front edge. The basket is rectangular, so ±90° covers all
    # headings.
    #
    # The region is wide on purpose and reachability is left to the expert: layouts that neither
    # arm can plan are resampled and do not count as failures.
    # Objects with y below ~0.29 m leave the head camera view and are rejected by the framing check.
    object_zone: dict = {"x_m": (-0.45, 0.45), "y_m": (0.28, 0.62), "yaw_deg": (-180.0, 180.0)}
    basket_zone: dict = {"x_m": (-0.28, 0.28), "y_m": (0.34, 0.56), "yaw_deg": (-90.0, 90.0)}
    # Minimum gap between object and basket outline footprints on the table. Below 2 cm the gripper
    # tends to hit the basket on descent and the planning failure rate doubles (25% vs 13%).
    min_gap_m: float = 0.02
    # Reach prefilter: at least one arm has horizontal distances to both the object centre and the
    # basket centre within the ranges below. Only meant to skip layouts that are bound to fail.
    object_base_dist_m: tuple = (0.24, 0.65)
    basket_base_dist_m: tuple = (0.28, 0.585)
    basket_edge_margin_m: float = 0.020  # basket outline ≥ this far from table edges and baffle
    max_layout_candidates: int = (
        512  # max candidates per layout (next one if framing, gap or reach check fails)
    )

    # No decor: the index is the decor count and only index 0 has non-zero weight. Scene default is
    # (6, 9, 9, 6), i.e. 0/1/2/3 items drawn at 20/30/30/20%.
    look_decor_count_weights: tuple = (1, 0, 0, 0)


@configclass
class EventsCfg(base.EventsCfg):
    """On reset, the parent's restore_scene runs first, then the terms below in order. Set unwanted
    terms to None in the task's __post_init__.

    Event implementations come from different places: layout is the task's own, appearance and the
    table's contact material are the scene's, camera and sensor are the robot's, and physics
    randomization is shared.
    appearance, camera and sensor are enabled only at the render stage for entries whose
    visual_mode is random (see configure_episode).
    Mass and CoM are native Isaac Lab terms and are sampled every time once registered.
    """

    layout = EventTermCfg(func=mdp.reset_layout, mode="reset")
    appearance = EventTermCfg(
        func=scene_mdp.randomize_appearance,
        mode="reset",
        params={"keep_clear": mdp.keep_clear_points},
    )  # decor avoids the object and basket
    camera = EventTermCfg(func=robot_mdp.randomize_camera, mode="reset")
    sensor = EventTermCfg(func=robot_mdp.sample_sensor, mode="reset")
    # Grasped object. Mass, center of mass and friction all vary around the product's own values
    # (weighed mass; the friction its asset authored, static 0.46–0.65 over the 27 products), and
    # every collision shape of the product gets the same friction. Friction factor and restitution
    # have no measured basis. Until 2026-12-08 friction was drawn from one absolute range for all
    # products (static 0.25–0.60, dynamic 0.20–0.50), separately for every collision shape.
    mass = events.mass_term("target", scale=(0.80, 1.25))
    contact = events.contact_term(
        "contact", "target", friction_scale=(0.70, 1.40), restitution=(0.0, 0.15)
    )
    com = events.com_term("target", offset_m=0.003)
    com.func = TargetCenterOfMass
    # Basket. Registered last: the native mass and CoM terms draw from one RNG stream in
    # registration order, so being last leaves the values sampled for the object unchanged (the
    # contact terms have their own streams).
    # Asset nominal values: 0.25 kg, static friction 0.5, dynamic friction 0.4, restitution 0.05;
    # the friction factor gives static 0.35–0.70, dynamic 0.28–0.56. The ranges have no measured
    # basis.
    basket_mass = events.mass_term("basket", scale=(0.80, 1.25))
    basket_contact = events.contact_term(
        "basket_contact", "basket", friction_scale=(0.70, 1.40), restitution=(0.0, 0.12)
    )
    # Table: the scene's fixed contact material, bound once when the environment is built. Not a
    # randomization; every task keeps it.
    table_contact = scene_mdp.table_contact_term()


@configclass
class PickPlaceBasketCfg(BaseTaskCfg):
    # —— Scene and robot, actions, observations ——
    scene = scene_with_robot(SCENE, ROBOT)(num_envs=1, env_spacing=3.0, replicate_physics=False)
    actions = robot_mdp.ActionsCfg()  # 14-D dual-arm joint targets
    observations = robot_mdp.ObservationsCfg()  # 14-D joint positions and velocities

    # —— Randomization ——
    events = EventsCfg()
    dr = RandomizationCfg()

    # —— Instructions, variants, success check, expert ——
    # Changed on 2026-12-04 to a generic instruction that does not name the product; previously:
    # instruction_en = "Pick up the {object_en} and place it in the basket."
    # instruction_zh = "抓起{object_zh}，放入收纳筐。"
    instruction_en = "Pick up the object and place it in the basket."
    instruction_zh = "抓起物体，放入收纳筐。"
    skus: tuple[str, ...] = ()
    success = SuccessCfg(
        func=mdp.object_in_container, params={"object_name": "target", "container_name": "basket"}
    )
    expert = "r2s2r.tasks.pick_place_basket.expert:run"

    def __post_init__(self):
        super().__post_init__()
        self.variation = {"sku": self.skus, "visual_mode": ("clean", "random")}
        self.use_object("target", self.skus[0])
        self.use_container("basket", "basket_shallow")

    def eval_success(self) -> SuccessCfg:
        """The check `r2s2r eval` judges episodes with: an object resting in the basket counts even
        if it still sways, stands with its CoM above the rim or leans out over the rim; collection
        keeps the stricter `success`. A method, not a field: fields enter the config hash that
        planned runs and layout folders are checked against."""
        return SuccessCfg(
            func=mdp.object_placed_in_container,
            params={"object_name": "target", "container_name": "basket"},
        )

    def scene_key(self, variant: dict) -> tuple:
        return (variant["sku"],)

    def configure_scene(self, variant: dict):
        return self.use_object("target", variant["sku"])

    def instruction(self, variant: dict) -> dict:
        item = get_object(variant["sku"])
        fields = {"object_en": item.label_en, "object_zh": item.label_zh}
        return {
            "en": self.instruction_en.format(**fields),
            "zh": self.instruction_zh.format(**fields),
        }

    def configure_episode(self, spec, stage: str):
        """visual_mode decides whether the render stage applies appearance, camera and imaging
        randomization. Layout and rest face depend only on the seed and retry count; variants have
        no layout keys.

        The physics stage only does layout and physics randomization; the render stage reproduces
        the layout from the same seed and retry count.
        """
        super().configure_episode(spec, stage)  # set seed/retry count; enable all registered events
        dr, variant = self.dr, spec.variant
        dr.replay_rest_face = variant.get("rest_face") if stage == "render" else None
        if stage == "render" and variant["visual_mode"] == "random":
            scene_mdp.sample_look(dr, spec.seed)  # draw this entry's table texture, lights, decor
        else:
            dr.active_terms = tuple(term for term in dr.active_terms if term not in VISUAL_TERMS)
        return self

    def sample_offline_layout(self, spec):
        """Sample one layout for this spec without starting the simulation (for offline evaluation).
        Uses the task's own self.dr, i.e. the same ranges as during collection.

        Returns (object pose, basket pose, sampling record).
        """
        from r2s2r.collect.experts.planning.kinematics import make_pose
        from r2s2r.simulators.isaac.common.mdp.events.placement import yaw_pose

        self.configure_episode(spec, "physics")
        sku = spec.variant["sku"]
        position, item_rot, basket_xyz, basket_yaw, record = mdp.sample_layout(
            self.dr, sku, get_container(self.containers["basket"]), get_scene(), mdp.head_camera()
        )
        return make_pose(position, item_rot), yaw_pose(basket_xyz, basket_yaw), record


@register_task("pick_place_basket_train_small")
@configclass
class PickPlaceBasketTrainSmallCfg(PickPlaceBasketCfg):
    skus = TRAIN_SMALL_SKUS


@register_task("pick_place_basket_train")
@configclass
class PickPlaceBasketTrainCfg(PickPlaceBasketCfg):
    skus = TRAIN_SKUS


@register_task("pick_place_basket_train_without_physical_visual_randomization")
@configclass
class PickPlaceBasketTrainNoRandomizationCfg(PickPlaceBasketTrainCfg):
    """Training-set products with layout randomization only (object and basket positions and
    headings, rest face for box products).

    - No appearance, camera or imaging randomization: visual_mode is clean only.
    - Mass, CoM, friction and restitution of the object and the basket are the values their
      assets authored (weighed masses for products): no physics randomization term is registered.
      Until 2026-12-08 friction and restitution were instead fixed at the midpoints of the mainline
      ranges, the same for every product (object static 0.425, dynamic 0.35, restitution 0.075;
      basket static 0.525, dynamic 0.42, restitution 0.06).
    """

    def __post_init__(self):
        super().__post_init__()
        visual, physics = VISUAL_TERMS, ("mass", "contact", "com", "basket_mass", "basket_contact")
        for name in (*visual, *physics):
            setattr(self.events, name, None)
        self.variation["visual_mode"] = ("clean",)


@register_task("pick_place_basket_workspace")
@configclass
class PickPlaceBasketWorkspaceCfg(PickPlaceBasketTrainNoRandomizationCfg):
    """Exercise the current workcell's objects with the reference expert and authored physics."""

    dataset_split = "test"

    def __post_init__(self):
        objects = manifest()["objects"]
        self.skus = tuple(sorted(k for k, v in objects.items() if not v.get("constructor_only")))
        if not self.skus:
            raise ValueError("The workcell has no objects available for the basket expert")
        super().__post_init__()


# Appearance OOD textures and wall images, none of them in the collection tasks' randomization. They
# are not part of the fetched asset data: tools/collect/import_ood_textures.py writes them into the
# scene's table_textures/ (outside git). Table textures: four scanned finishes of Poly Haven and four
# materials of ambientCG and 3d.freegameui.net, all CC0. Basket textures: six woven, lacquered and
# wooden materials of the same two sources, one per episode. Each wall background pairs a back wall
# with a left wall. All images are required at reset.
APPEARANCE_OOD_TEXTURES = (
    "blue_mosaic",
    "checker_tiles",
    "amber_tortoiseshell",
    "verdigris_copper",
    "wood_table",
    "wood_table_worn",
    "marble_01",
    "terrazzo_tiles",
)
APPEARANCE_OOD_BASKET_TEXTURES = (
    "basket_bamboo_ajiro",
    "basket_rattan_plain",
    "basket_wicker_checker",
    "basket_black_gold_lacquer",
    "basket_blue_painted_wood",
    "basket_wood_parquet",
)
APPEARANCE_OOD_WALLS = ("bindery", "ceramics", "radio", "linen", "tea", "printshop")
# Colored lights, as the random_light of RoboTwin 2.0: the environment light is unchanged, the key
# light (distant) and the two side lights (sphere) each get a random RGB color; intensity factors
# are unchanged. Same format as AppearanceRandomizationCfg.light_presets. Collection lights use
# color temperatures only.
APPEARANCE_OOD_LIGHTS = {"random_rgb": ((1.0, 1.0, 1.0, 1.0), RANDOM_RGB)}


@register_task("pick_place_basket_train_appearance_ood")
@configclass
class PickPlaceBasketTrainAppearanceOodCfg(PickPlaceBasketTrainCfg):
    """Training-set products under looks that the collection's domain randomization never shows:
    for evaluating appearance generalization (r2s2r eval), not for collecting training data.

    - random only: the appearance event applies the look as usual, with table textures from
      APPEARANCE_OOD_TEXTURES, a basket texture from APPEARANCE_OOD_BASKET_TEXTURES in every
      episode, paired wall images from APPEARANCE_OOD_WALLS and the colored lights of
      APPEARANCE_OOD_LIGHTS; no strong light, no strong surface, no decor (as the training task).
    - Layout, physics randomization, camera and imaging randomization are those of the training
      task.
    """

    def __post_init__(self):
        super().__post_init__()
        self.dr.look_textures = APPEARANCE_OOD_TEXTURES
        self.dr.look_walls = APPEARANCE_OOD_WALLS
        self.dr.light_presets = APPEARANCE_OOD_LIGHTS
        self.dr.look_lighting_weights = dict.fromkeys(APPEARANCE_OOD_LIGHTS, 1)
        self.dr.look_strong_weights = {"none": 1}
        self.dr.basket_appearance = True
        self.dr.basket_white_prob = 0.0
        self.dr.basket_texture_prob = 1.0
        self.dr.look_basket_textures = APPEARANCE_OOD_BASKET_TEXTURES
        self.variation["visual_mode"] = ("random",)


def _locked_rich_textures(role: str, categories: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Read curated Poly Haven CC0 PBR texture names for `role` from rich_textures_lock.json.

    Reads only the checked-in lock file so the task config can be instantiated without downloading
    the texture images first; missing files are checked on the first render reset by
    `appearance.require_textures`. Strictly enforces zero overlap with appearance OOD assets.
    """
    import json
    from pathlib import Path

    lock_path = Path(scene_cfg.__file__).resolve().parent / "rich_textures_lock.json"
    assets = json.loads(lock_path.read_text(encoding="utf-8"))["assets"]
    excluded = (
        set(APPEARANCE_OOD_TEXTURES)
        | set(APPEARANCE_OOD_BASKET_TEXTURES)
        | set(APPEARANCE_OOD_WALLS)
    )
    names = []
    for name, meta in sorted(assets.items()):
        if name in excluded or name.startswith("wall_"):
            continue
        if role not in (meta.get("roles") or ()):
            continue
        if categories is not None and meta.get("category") not in categories:
            continue
        names.append(name)
    if not names:
        raise ValueError(f"no locked PBR textures found for role={role!r} in {lock_path}")
    if set(names) & excluded:
        raise ValueError(f"appearance OOD leakage detected in role={role!r}")
    return tuple(names)


@register_task("pick_place_basket_train_rich_dr")
@configclass
class PickPlaceBasketTrainRichDrCfg(PickPlaceBasketTrainCfg):
    """Training-set products with rich PBR visual domain randomization (30% clean, 70% rich DR).

    - 30% clean / 70% random visual_mode split (60 clean + 140 rich DR per 200 episodes/SKU),
      encoded directly in `variation["visual_mode"]` so plan/render/finalize metadata stays exact.
    - Curated Poly Haven CC0 1K PBR tabletop textures (albedo + roughness + normal_gl + metallic)
      with random UV scale [0.75, 2.50], 0-360 deg rotation, UV offset, and subtle albedo tinting.
    - Curated Poly Haven CC0 1K PBR seamless wall textures on /Backdrop and /LeftWall (50% shared,
      50% independent), tiled in physical meters.
    - Basket visual material randomization (35% original white, 65% varied solid colors / glossy /
      matte / metallic finishes and triplanar box-projected PBR textures); colliders and
      PhysicsPlastic are untouched.
    - Lighting: 85% physical color-temperature presets (20% strong directional contrast, 65%
      neutral/warm_left/cool_right/original) + 15% colored RGB lighting (RANDOM_RGB).
    - Strictly disjoint from the appearance OOD table, basket and wall textures.
    """

    def __post_init__(self):
        super().__post_init__()
        table_pbr = _locked_rich_textures("table")
        wall_pbr = _locked_rich_textures("wall")
        basket_pbr = _locked_rich_textures(
            "table", categories=("wood", "fabric_leather", "metal", "stone_tile_marble")
        )

        # Exact 30% clean : 70% rich DR per SKU (3 clean + 7 random per 10-episode cycle).
        self.variation["visual_mode"] = ("clean",) * 3 + ("random",) * 7

        self.dr.look_textures = table_pbr
        self.dr.look_wall_textures = wall_pbr
        self.dr.look_basket_textures = basket_pbr

        self.dr.use_pbr_maps = True
        self.dr.pbr_roughness_floor = 0.22
        self.dr.pbr_normal_strength = 0.85
        self.dr.table_uv_scale_range = (0.75, 2.50)
        self.dr.table_uv_rotate = True
        self.dr.table_uv_offset = True
        self.dr.table_tint_prob = 0.35
        self.dr.table_tint_range = (0.80, 1.15)

        self.dr.wall_independent_prob = 0.50
        self.dr.wall_uv_tile_m = 1.0
        self.dr.wall_uv_scale_range = (0.75, 1.45)

        self.dr.basket_appearance = True
        self.dr.basket_white_prob = 0.35
        self.dr.basket_texture_prob = 0.30
        self.dr.basket_roughness_range = (0.24, 0.85)
        self.dr.basket_metallic_prob = 0.12
        self.dr.basket_clearcoat_prob = 0.25

        # Lighting: 20% strong directional warm/cool + 65% physical presets + 15% RANDOM_RGB.
        # strong_weights["surface"] = 0 so PBR walls and roughness maps stay intact.
        self.dr.light_presets = {
            **self.dr.light_presets,
            "random_rgb": ((0.88, 1.0, 1.0, 1.0), RANDOM_RGB),
        }
        self.dr.look_strong_weights = {"none": 80, "light": 20, "surface": 0, "both": 0}
        self.dr.look_strong_lighting = "neutral"
        self.dr.look_lighting_weights = {
            "original": 10,
            "neutral": 28,
            "warm_left": 14,
            "cool_right": 13,
            "random_rgb": 15,
        }


@register_task("pick_place_basket_eval_object_ood")
@configclass
class PickPlaceBasketEvalObjectOodCfg(PickPlaceBasketTrainRichDrCfg):
    """Ten held-out products with Rich DR in randomized scenes."""

    skus = OBJECT_OOD_SKUS
    dataset_split = "test"

    def __post_init__(self):
        super().__post_init__()
        self.variation["visual_mode"] = ("clean", "random")
