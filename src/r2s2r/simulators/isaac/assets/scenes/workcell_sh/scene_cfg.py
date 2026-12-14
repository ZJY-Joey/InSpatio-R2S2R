"""Scene of the reference PiPER dual-arm workcell: table, left panel, black backdrop, two lights,
and an observer camera, in scene.usdc. No robot.

This is the scene's own definition and stays the same across robots and tasks:
- prims touched by the appearance randomization event (tabletop, panel, backdrop, lights);
- all appearance randomization ranges, AppearanceRandomizationCfg. The event is implemented in
  mdp/appearance.py in this directory;
- the contact material of the table (TABLE_CONTACT), bound by mdp/table.py.
Table height and extent are in assets/asset_manifest.json, read via assets.registry.get_scene().
Where the robot is mounted is recorded in mounts.json; how they are combined into a task scene
config is in assets/mounting.py.
"""

from isaaclab.utils import configclass

from r2s2r.simulators.isaac.assets.registry import get_scene
from r2s2r.simulators.isaac.common.randomization_cfg import DomainRandomizationCfg

NAME = "workcell_sh"
SCENE = get_scene(NAME)

# Prim paths are relative to the scene root prim (Workcell in each environment).
TABLE_SURFACE = "/TableSurface"  # wood-grain tabletop mesh
TABLE_COLLIDER = "/Table"  # collision box of the table; objects and the basket rest on it
# Contact material of the table, bound to TABLE_COLLIDER when the environment is built
# (mdp/table.py) unless the scene file binds one itself. The values are those the station export
# gives a table (real2sim/assembly/station_layer.py); a prior, not measured. Until 2026-12-08 the
# table had no physics material and got the simulator's default (0.5, 0.5, 0.0).
TABLE_CONTACT = {"static_friction": 0.9, "dynamic_friction": 0.8, "restitution": 0.0}
WALLS = ("/Backdrop", "/LeftWall")  # backdrop and left panel; strong surface recolors them
# Wall images (the "wall" appearance part): a panel in front of the side of each wall that faces
# the table. Wall -> (part of the room image, panel x axis, panel normal), in world axes. The panel
# x axis points right as seen from the table, its y axis up, its normal towards the table. The
# backdrop stands for the room's back wall, the left panel for its left wall.
WALL_FACES = {
    "/Backdrop": ("back", (1, 0, 0), (0, -1, 0)),
    "/LeftWall": ("left", (0, 1, 0), (1, 0, 0)),
}
SURFACES = (TABLE_SURFACE, *WALLS)  # the three surfaces whose materials the event changes
STATION_LIGHTS = ("/Lights/Ambient", "/Lights/Softbox")  # built-in lights; off when relit
LOOK_SCOPE = "/DomainRandomization"  # lights, materials, decor created by the event go here
BASKET_VISUAL_REL = "Basket/Visual"  # visual mesh path relative to /World/envs/env_{i}


@configclass
class AppearanceRandomizationCfg(DomainRandomizationCfg):
    """All ranges for the appearance event (mdp/appearance.py). A task's dr inherits this; override
    in the task to change it.

    Values were visually reviewed on 2026-11-30. Lengths in meters; colors are linear RGB.
    """

    # -- the look used for this episode (written by mdp.sample_look from the seed) --
    appearance_parts: tuple = ("texture", "light", "decor", "strong_light", "surface")  # parts
    texture: str = "natural_maple"
    lighting: str = "neutral"
    decor_count: int = 3
    wall: str = ""  # room whose wall images the "wall" part applies
    wall_texture: str = ""  # seamless PBR texture applied to /Backdrop
    left_wall_texture: str = ""  # seamless PBR texture applied to /LeftWall

    # -- sample_look sampling weights --
    # Weights keep the old collection's quotas: lighting original/neutral/warm_left/cool_right =
    # 5/13/6/6, decor count 0/1/2/3 = 6/9/9/6.
    look_textures: tuple = (
        "gray_laminate",
        "natural_maple",
        "sand_composite",
        "pale_slate",
        "soft_gray",
        "white_oak",
    )
    # Candidate rooms for wall images. Empty: no wall images and sample_look draws nothing for them
    # (every collection task); the appearance OOD evaluation task sets it.
    look_walls: tuple = ()
    # Seamless PBR wall texture pool (separate from panoramic look_walls). Empty by default so
    # existing collection and OOD tasks behave identically.
    look_wall_textures: tuple = ()
    wall_independent_prob: float = 0.50
    wall_uv_tile_m: float = 1.0
    wall_uv_scale_range: tuple = (0.75, 1.45)

    # Rich PBR tabletop material and UV randomization (inert defaults for backward compatibility).
    use_pbr_maps: bool = False
    pbr_roughness_floor: float = 0.22
    pbr_normal_strength: float = 0.85
    table_uv_scale_range: tuple = (1.0, 1.0)
    table_uv_rotate: bool = False
    table_uv_offset: bool = False
    table_tint_prob: float = 0.0
    table_tint_range: tuple = (0.80, 1.15)

    # Basket visual material randomization (only visual mesh; never touches colliders/physics).
    basket_appearance: bool = False
    basket_white_prob: float = 0.35
    basket_texture_prob: float = 0.30
    look_basket_textures: tuple = ()
    basket_roughness_range: tuple = (0.24, 0.85)
    basket_metallic_prob: float = 0.12
    basket_clearcoat_prob: float = 0.25
    basket_colors: tuple = (
        (0.06, 0.06, 0.07),  # charcoal black
        (0.22, 0.24, 0.27),  # dark slate gray
        (0.55, 0.57, 0.60),  # cool light gray
        (0.06, 0.14, 0.32),  # navy blue
        (0.14, 0.36, 0.58),  # steel / sky blue
        (0.08, 0.36, 0.38),  # deep teal
        (0.16, 0.38, 0.22),  # forest green
        (0.36, 0.48, 0.32),  # sage olive
        (0.52, 0.14, 0.11),  # terracotta / brick red
        (0.68, 0.30, 0.14),  # warm burnt orange
        (0.66, 0.52, 0.14),  # mustard ochre
        (0.62, 0.54, 0.42),  # warm khaki / beige
        (0.32, 0.20, 0.12),  # warm espresso brown
        (0.42, 0.18, 0.32),  # muted plum
        (0.45, 0.62, 0.56),  # mint celadon
        (0.68, 0.42, 0.46),  # dusty rose
    )

    look_lighting_weights: dict = {"original": 5, "neutral": 13, "warm_left": 6, "cool_right": 6}
    look_decor_count_weights: tuple = (6, 9, 9, 6)  # index = decor count
    # Weights of the four strong-appearance cases: neither, strong light only, strong surface only,
    # both. Missing keys count as 0.
    look_strong_weights: dict = {"none": 80, "light": 0, "surface": 0, "both": 20}
    look_strong_lighting: str = (
        "neutral"  # preset always used with strong light; not original, which has no side lights
    )

    # -- light: turn off the scene's built-in lights and replace them with a new set --
    # Four new lights: environment, key (distant light), left side, right side. Each preset gives
    # intensity factors for all four and color temperatures (K) for the last three.
    # Exception, the original preset: keeps only the environment light plus an extra fill light to
    # approximate the scene's built-in lighting; it has no key or side lights.
    # The color temperatures may instead be mdp.appearance.RANDOM_RGB: each of the last three
    # lights then gets a random RGB color (no collection preset uses it).
    light_presets: dict = {
        "original": ((1, 1, 1, 1), (6500, 6500, 6500)),
        "neutral": ((0.86, 0.92, 0.86, 0.86), (6500, 6500, 6500)),
        "warm_left": ((0.9, 0.92, 1.18, 0.66), (6100, 4600, 6500)),
        "cool_right": ((0.92, 0.94, 0.66, 1.18), (6600, 6500, 8200)),
    }
    light_gain_jitter: tuple = (0.94, 1.06)  # extra per-light gain factor
    light_temperature_jitter_k: int = 100  # per-light color temp. ± K
    light_environment_intensity: float = 700.0  # base intensity; actual = base x factor
    light_key_intensity: float = 720.0
    light_side_intensity: float = 2400.0
    light_fill_intensity: float = 3000.0  # fill light, on only with the original preset

    # -- decor: purely visual props along the back row of the table --
    decor_slots_x_m: tuple = (
        -0.57,
        -0.365,
        -0.16,
        0.16,
        0.365,
        0.57,
    )  # x of the six back-row slots; at most one item per slot
    decor_x_jitter_m: float = 0.018  # ± x from slot center; <= 25 mm slot half-width
    decor_y_m: tuple = (0.27, 0.32)
    decor_yaw_deg: float = 35.0  # yaw, ±
    decor_shapes: tuple = ("notepad", "case", "tin")  # flat box, square box, round can
    decor_sizes_m: tuple = (0.055, 0.065, 0.080)  # width (diameter for tin)
    decor_heights_m: tuple = (0.024, 0.034, 0.045)
    decor_colors: tuple = (
        (0.24, 0.31, 0.36),
        (0.42, 0.33, 0.25),
        (0.38, 0.41, 0.33),
        (0.48, 0.48, 0.47),
    )
    decor_clearance_m: float = 0.16  # min y distance from task keep-clear points (objects, bins)

    # -- strong_light: modifies the already replaced lights; one side very bright, the other very
    # dim, with opposite warm/cool color temperatures --
    strong_environment_scale: tuple = (0.35, 0.55)  # environment light intensity multiplier
    strong_key_scale: tuple = (0.65, 0.9)  # key light
    strong_bright_scale: tuple = (3.0, 4.5)  # bright side
    strong_dim_scale: tuple = (0.25, 0.45)  # dim side
    strong_warm_k: tuple = (3200, 4100)  # color temperature of the warm side
    strong_cool_k: tuple = (7200, 8400)  # color temperature of the cool side
    strong_bright_x_m: float = 0.88  # where the bright light is moved; negative for the left side
    strong_bright_y_m: tuple = (-0.05, 0.20)
    strong_bright_z_m: tuple = (1.15, 1.45)
    strong_bright_radius_m: tuple = (0.35, 0.50)  # radius of the bright light

    # -- surface (strong): tabletop switches to another texture with altered roughness, texture
    # scale, and tint; backdrop and left panel are recolored --
    strong_roughness: tuple = (0.48, 0.90)
    strong_uv_scale: tuple = (1.35, 2.05)  # texture magnification about its center
    strong_tints: tuple = (
        (0.34, 0.48, 0.62),
        (0.53, 0.36, 0.28),
        (0.55, 0.62, 0.40),
        (0.85, 0.82, 0.64),
    )
    strong_wall_colors: tuple = (
        (0.12, 0.18, 0.25),
        (0.35, 0.29, 0.21),
        (0.23, 0.32, 0.25),
        (0.43, 0.45, 0.49),
    )
    strong_wall_roughness: float = 0.8
