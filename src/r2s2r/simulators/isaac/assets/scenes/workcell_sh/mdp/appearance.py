"""Appearance randomization: table texture (optionally with full PBR maps and a UV transform),
seamless PBR wall textures, the basket's visual material, lighting, decor behind the table, plus
two strong modes, strong light and strong surface.

Only the rendered appearance changes; no rigid bodies or colliders are added or altered. Each reset
first restores the assets as authored and then reapplies, so when disabled the scene shows the
calibrated wood grain, the original basket material and the original lights. New lights, materials,
and decor all go under the DomainRandomization prim below the scene root, which is deleted as a
whole on restore.
The prims touched (tabletop, backdrop, left panel, two lights, the basket's visual mesh) are
registered in scene_cfg.py; all ranges are in scene_cfg.AppearanceRandomizationCfg and tasks may
override them. Table texture images and their catalog are in table_textures/ in the scene
directory.

Usage: the task's dr inherits AppearanceRandomizationCfg; the event's field in the task's EventsCfg
must be named appearance; for each episode with appearance randomization, first call sample_look to
draw a look, then put "appearance" in dr.active_terms.

Which parts an episode applies is set by dr.appearance_parts; options:
    texture       switch the tabletop to the texture dr.texture
    light         switch lighting to the preset dr.lighting (a preset's colors are color
                  temperatures, or RANDOM_RGB: one random RGB color per light)
    decor         place dr.decor_count decor items in the back row
    strong_light  strong light; use together with light (the original preset has no side lights,
                  so strong light has almost no effect on it)
    surface       strong surface; switches texture itself, texture is not needed
    wall          put a panel in front of the backdrop and of the left panel, textured with the
                  wall images of the room dr.wall (added by sample_look only when dr.look_walls is
                  not empty). Rooms whose images are missing from the catalog are skipped with a
                  warning; the walls then keep their authored look.
    wall_texture  put a panel in front of the backdrop and of the left panel, tiled in meters with
                  the seamless textures dr.wall_texture and dr.left_wall_texture (added by
                  sample_look only when dr.look_wall_textures is not empty)
    basket        change the material of the basket's visual mesh: the original one, a solid color
                  with a matte, glossy or metallic finish, or a box-projected texture from
                  dr.look_basket_textures (added by sample_look only when dr.basket_appearance is
                  set). Colliders and physics materials are not touched.

With dr.use_pbr_maps the texture, wall_texture and basket parts also connect the roughness, normal
and metallic maps a catalog entry names. The tabletop texture can be scaled, rotated and offset
(dr.table_uv_*) and its color tinted (dr.table_tint_*). All of these are off by default, so a task
that sets none of them binds the same materials as before they existed.

Textures beyond the six of the collection tasks are not part of the fetched asset data:
tools/collect/import_ood_textures.py writes the appearance OOD table and basket textures and wall
images. tools/collect/import_rich_textures.py writes the PBR textures of the Rich DR task with
their catalog entries, into table_textures/ under R2S2R_ASSET_ROOT.

Randomness: each environment and each part uses its own independent stream named
"appearance:<part>" (see _rng), so toggling a part or changing its ranges does not affect values
drawn for other parts. sample_look, which picks "which look this episode uses", uses a separate
stream that depends only on the seed.

On 2026-12-02 the hard-coded values were moved into config fields with unchanged
defaults; the same day, the RNG stream names left over from the old code were switched to the
unified naming above. Distributions are unchanged, but the concrete lighting, decor, strong light,
and strong surface values drawn for a given seed differ from before.
"""

import hashlib
import json
import logging
import math
import random
from pathlib import Path

import numpy as np

from r2s2r.simulators.isaac.assets.scenes.workcell_sh.scene_cfg import (
    BASKET_VISUAL_REL,
    LOOK_SCOPE,
    SCENE,
    STATION_LIGHTS,
    SURFACES,
    TABLE_SURFACE,
    WALL_FACES,
    WALLS,
)
from r2s2r.simulators.isaac.common.mdp.events.base import report, rng_for, seed_for, workcell_roots

# Placement of the new lights: fixed, not randomized; intensities are in the config.
# Coordinates are relative to the scene origin.
FILL_LIGHT = {"radius_m": 1.0, "position_m": (0.0, 0.0, 3.0)}  # fill light; only on with "original"
KEY_LIGHT = {"angle_deg": 18.0, "rotation_deg": (22.0, -14.0, 0.0)}  # key light, distant light
SIDE_LIGHT = {"radius_m": 0.6, "x_m": 0.78, "y_m": -0.2, "z_m": 2.15}  # side lights; left x < 0

# A light preset whose colors are this value gives the key light and the two side lights one
# uniformly random RGB color each, every channel in [0, 1), instead of a color temperature (as the
# random_light of RoboTwin 2.0). Of the collection tasks only pick_place_basket_train_rich_dr draws
# it.
RANDOM_RGB = "random_rgb"

WALL_PANEL_OFFSET_M = 0.001  # distance of a wall-image panel from the wall it covers

# How to get textures that the fetched asset data does not hold.
TEXTURE_HELP = (
    "Textures beyond the six of the collection tasks (the appearance OOD table and basket "
    "textures, wall images, or rich PBR library) are not part of the asset data: prepare them with "
    "tools/collect/import_ood_textures.py or tools/collect/import_rich_textures.py, which write "
    "images and catalog entries into table_textures/ under R2S2R_ASSET_ROOT"
)

logger = logging.getLogger(__name__)

# Decor geometry: fixed, not randomized.
DECOR_SLOT_HALF_WIDTH_M = 0.025  # max distance of decor center from slot center
DECOR_BOX_DEPTH_RATIO = 0.64  # box-shaped decor depth = this ratio x width
DECOR_NOTEPAD_HEIGHT_RATIO = 0.66  # notepad height is further multiplied by this
DECOR_EDGE_MARGIN_M = 0.005  # min distance of decor from the table edge


def _rng(env, part: str, env_index: int) -> random.Random:
    """RNG stream of one appearance part (light, decor, strong_light, surface, table_uv,
    wall_texture, basket) in one env."""
    return rng_for(env, "appearance:" + part, env_index)


# Four strong-appearance cases -> extra parts applied for the episode. sample_look assigns random
# draws in this order; reordering changes which case a given seed draws.
STRONG_MODES = {
    "both": ("strong_light", "surface"),
    "light": ("strong_light",),
    "surface": ("surface",),
    "none": (),
}


# -- reset event and sampling --


def sample_look(dr, seed: int) -> None:
    """Draw a look for one episode and write it into dr.texture, lighting, decor_count, and
    appearance_parts; dr.wall when dr.look_walls is not empty; dr.wall_texture and
    dr.left_wall_texture when dr.look_wall_textures is not empty.

    Called in the task's configure_episode. Depends only on the seed, not on placement retries.
    Weights are the look_* fields of AppearanceRandomizationCfg.
    """
    rng = random.Random(seed_for(seed, "look"))
    dr.texture = rng.choice(dr.look_textures)
    weights = dr.look_decor_count_weights
    dr.decor_count = rng.choices(range(len(weights)), weights=weights)[0]
    unknown = sorted(set(dr.look_strong_weights) - set(STRONG_MODES))
    if unknown:
        raise ValueError(
            f"look_strong_weights has unknown keys {unknown}; available: {list(STRONG_MODES)}"
        )
    strong_weights = [dr.look_strong_weights.get(mode, 0) for mode in STRONG_MODES]
    if sum(strong_weights) <= 0:
        raise ValueError("look_strong_weights must sum to more than 0")
    uses_strong_light = any(
        weight > 0 and "strong_light" in STRONG_MODES[mode]
        for mode, weight in zip(STRONG_MODES, strong_weights, strict=False)
    )
    if uses_strong_light and (
        dr.look_strong_lighting not in dr.light_presets or dr.look_strong_lighting == "original"
    ):
        raise ValueError(
            f"look_strong_lighting={dr.look_strong_lighting!r} is invalid: it must be one of "
            "light_presets and not original (no side lights, so strong light has no effect)"
        )
    strong_parts = STRONG_MODES[rng.choices(list(STRONG_MODES), weights=strong_weights)[0]]
    if "strong_light" in strong_parts:
        dr.lighting = dr.look_strong_lighting
    else:
        lights = dr.look_lighting_weights
        dr.lighting = rng.choices(list(lights), weights=list(lights.values()))[0]
    dr.appearance_parts = ("texture", "light", "decor", *strong_parts)
    # Drawn last, and only for tasks with candidate rooms, wall textures or basket looks: tasks
    # without them draw exactly the values they drew before these parts existed, for the same seed.
    look_walls = tuple(getattr(dr, "look_walls", ()) or ())
    if look_walls:
        dr.wall = rng.choice(look_walls)
        dr.appearance_parts += ("wall",)
    look_wall_textures = tuple(getattr(dr, "look_wall_textures", ()) or ())
    if look_wall_textures:
        dr.wall_texture = rng.choice(look_wall_textures)
        if len(look_wall_textures) > 1 and rng.random() < getattr(dr, "wall_independent_prob", 0.5):
            others = [name for name in look_wall_textures if name != dr.wall_texture]
            dr.left_wall_texture = rng.choice(others)
        else:
            dr.left_wall_texture = dr.wall_texture
        dr.appearance_parts += ("wall_texture",)
    if getattr(dr, "basket_appearance", False):
        dr.appearance_parts += ("basket",)


def randomize_appearance(env, env_ids, keep_clear=None):
    """keep_clear: function (env, env index) -> list of [x, y] points on the table that decor must
    avoid (usually object and container positions).

    The task passes it via params when registering this event; if omitted, decor avoids nothing.
    """
    from pxr import UsdGeom

    stage, dr = env.sim.stage, env.cfg.dr
    if not hasattr(env, "_look_baseline"):
        env._look_baseline = {}
    rows = []
    for i, root in workcell_roots(env, env_ids):
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(root + TABLE_SURFACE))
        if i not in env._look_baseline:
            env._look_baseline[i] = _capture_baseline(stage, root, mesh)
        _restore_baseline(stage, root, mesh, env._look_baseline[i])
        if "appearance" not in dr.active_terms:
            rows.append({"env": i, "parts": [], "table": "calibrated wood", "lights": "authored"})
            continue
        parts = dr.appearance_parts
        row = {"env": i, "parts": list(parts)}
        surface_rng = _rng(
            env, "surface", i
        )  # strong surface: picks texture first, then roughness, scale, color
        if "texture" in parts or "surface" in parts:
            _check_look_textures(dr)
            texture = _other_texture(dr, surface_rng) if "surface" in parts else dr.texture
            table_rng = _rng(env, "table_uv", i)
            row["table"] = _bind_table(
                stage,
                mesh,
                texture,
                root,
                dr=dr,
                rng=table_rng,
                uv_mode="stretch",
                material_prefix="Table",
                allow_tint=bool(getattr(dr, "table_tint_prob", 0.0) > 0.0),
            )
        if "wall" in parts:
            row["walls"] = _bind_walls(stage, dr.wall, root)
        if "wall_texture" in parts:
            _check_wall_textures(dr)
            row["wall_textures"] = _bind_wall_textures(
                stage, dr, _rng(env, "wall_texture", i), root
            )
        if "basket" in parts:
            row["basket"] = _bind_basket(stage, env, i, dr, _rng(env, "basket", i), root)
        if "light" in parts or "strong_light" in parts:
            row["lights"] = _bind_lights(stage, dr, _rng(env, "light", i), root)
        if "decor" in parts:
            decor_rng = _rng(env, "decor", i)
            props = _sample_decor(dr, decor_rng)
            points = [list(point) for point in keep_clear(env, i)] if keep_clear else []
            row["decor"] = _place_decor(stage, mesh, dr, props, decor_rng, points, root)
        if "strong_light" in parts:
            row["strong_light"] = _strong_light(stage, dr, row, _rng(env, "strong_light", i))
        if "surface" in parts:
            row["surface"] = _strong_surface(stage, mesh, dr, row, surface_rng, root)
        rows.append(row)
    report(env, "appearance", rows)


# -- restore assets as authored --


def _basket_visual_path(root: str) -> str:
    env_root = root.rsplit("/", 1)[0]
    return f"{env_root}/{BASKET_VISUAL_REL}"


def _capture_baseline(stage, root, mesh):
    from pxr import UsdGeom, UsdShade

    materials = {
        path: str(
            UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(root + path))
            .ComputeBoundMaterial()[0]
            .GetPath()
        )
        for path in SURFACES
    }
    lamps = {
        path: (
            stage.GetPrimAtPath(root + path).IsActive(),
            stage.GetPrimAtPath(root + path).GetAttribute("inputs:intensity").Get(),
        )
        for path in STATION_LIGHTS
    }
    uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    basket_path = _basket_visual_path(root)
    basket_prim = stage.GetPrimAtPath(basket_path)
    basket_mat = ""
    # The basket's authored texture coordinates (value, interpolation, indices), or None when it
    # has none: a basket texture overwrites them with its own box projection.
    basket_uv = None
    if basket_prim and basket_prim.IsValid():
        bound_mat = UsdShade.MaterialBindingAPI(basket_prim).ComputeBoundMaterial()[0]
        basket_mat = str(bound_mat.GetPath()) if bound_mat else ""
        basket_st = UsdGeom.PrimvarsAPI(basket_prim).GetPrimvar("st")
        if basket_st and basket_st.Get() is not None:
            basket_uv = (
                basket_st.Get(),
                basket_st.GetInterpolation(),
                basket_st.GetIndices() if basket_st.IsIndexed() else None,
            )
    return (
        materials,
        lamps,
        uv.Get() if uv else None,
        uv.GetInterpolation() if uv else None,
        uv.GetIndices() if uv and uv.IsIndexed() else None,
        basket_path,
        basket_mat,
        basket_uv,
    )


def _restore_baseline(stage, root, mesh, baseline):
    from pxr import UsdGeom, UsdShade

    (
        materials,
        lamps,
        uv_value,
        uv_interpolation,
        uv_indices,
        basket_path,
        basket_mat,
        basket_uv,
    ) = baseline
    stage.RemovePrim(root + LOOK_SCOPE)
    uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    if uv_value is not None:
        uv.Set(uv_value)
        uv.SetInterpolation(uv_interpolation)
        if uv_indices is not None:
            uv.SetIndices(uv_indices)
        else:
            uv.BlockIndices()
    for path, material in materials.items():
        binding = UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(root + path))
        if material:
            binding.Bind(UsdShade.Material(stage.GetPrimAtPath(material)))
        else:
            binding.UnbindAllBindings()
    basket_prim = stage.GetPrimAtPath(basket_path)
    if basket_prim and basket_prim.IsValid():
        binding = UsdShade.MaterialBindingAPI.Apply(basket_prim)
        if basket_mat:
            binding.Bind(UsdShade.Material(stage.GetPrimAtPath(basket_mat)))
        else:
            binding.UnbindAllBindings()
        pvars = UsdGeom.PrimvarsAPI(basket_prim)
        if basket_uv is None:
            if pvars.HasPrimvar("st"):
                pvars.RemovePrimvar("st")
        else:
            value, interpolation, indices = basket_uv
            basket_st = pvars.GetPrimvar("st")
            basket_st.Set(value)
            basket_st.SetInterpolation(interpolation)
            if indices is not None:
                basket_st.SetIndices(indices)
            else:
                basket_st.BlockIndices()
    for path, (active, intensity) in lamps.items():
        prim = stage.GetPrimAtPath(root + path)
        prim.SetActive(True)
        prim.GetAttribute("inputs:intensity").Set(intensity)
        prim.SetActive(active)


# -- table & PBR texture catalog --

_CATALOG_CACHE: tuple[Path, int, dict] | None = None


def texture_catalog() -> dict:
    """Texture name -> {file, roughness, ...}. Catalog: table_textures/catalog.json in the scene,
    cached until the file's modification time changes."""
    global _CATALOG_CACHE
    path = SCENE.table_textures / "catalog.json"
    mtime = path.stat().st_mtime_ns
    if _CATALOG_CACHE is None or _CATALOG_CACHE[0] != path or _CATALOG_CACHE[1] != mtime:
        _CATALOG_CACHE = (path, mtime, json.loads(path.read_text())["materials"])
    return _CATALOG_CACHE[2]


def missing_textures(names, catalog: dict | None = None) -> list[str]:
    """The names among `names` that the catalog lacks or whose image file is not in place."""
    catalog = texture_catalog() if catalog is None else catalog
    missing = []
    for name in dict.fromkeys(names):
        entry = catalog.get(name)
        if entry is None or not (SCENE.table_textures / entry["file"]).is_file():
            missing.append(name)
    return missing


def require_textures(names) -> None:
    """Raise ValueError naming every texture in `names` that is not prepared, and how to add it."""
    missing = missing_textures(names)
    if missing:
        raise ValueError(
            f"textures missing from {SCENE.table_textures / 'catalog.json'} or its folder: "
            f"{', '.join(missing)}. {TEXTURE_HELP}"
        )


_CHECKED_LOOKS: set = set()


def _check_look_textures(dr) -> None:
    """Every texture the task may draw is prepared; checked once per set of names and process, so
    a missing one fails the first reset with all missing names, not a later one with the first."""
    walls = [name for room in dr.look_walls for name in wall_textures(room).values()]
    baskets = dr.look_basket_textures if getattr(dr, "basket_appearance", False) else ()
    names = tuple(dict.fromkeys((*dr.look_textures, dr.texture, *walls, *baskets)))
    if names not in _CHECKED_LOOKS:
        require_textures(names)
        _CHECKED_LOOKS.add(names)


def _check_wall_textures(dr) -> None:
    """As _check_look_textures, for the seamless wall textures the task may draw."""
    pool = getattr(dr, "look_wall_textures", ())
    names = tuple(dict.fromkeys((*pool, dr.wall_texture, dr.left_wall_texture)))
    names = tuple(n for n in names if n)
    if names and names not in _CHECKED_LOOKS:
        require_textures(names)
        _CHECKED_LOOKS.add(names)


def _short_tag(*parts) -> str:
    """Eight hex digits that name a material path after the values that make it differ."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:8]


def _build_pbr_material(
    stage,
    base_path: str,
    entry: dict,
    use_pbr_maps: bool = False,
    roughness_floor: float = 0.22,
    normal_strength: float = 0.85,
    tint: tuple[float, float, float] | None = None,
    repeat: bool = False,
):
    """Define a UsdPreviewSurface material that reads its color from the image of a catalog entry.

    With use_pbr_maps the entry's roughness_map, normal_map and metallic_map are connected as well
    when the entry names them and the files are in place; the roughness map is rescaled so that it
    never goes below roughness_floor. tint multiplies the color, repeat tiles the images. Returns
    (material, shader, image path, names of the PBR maps connected).
    """
    from pxr import Gf, Sdf, UsdShade

    file = (SCENE.table_textures / entry["file"]).resolve()
    material = UsdShade.Material.Define(stage, base_path)
    shader = UsdShade.Shader.Define(stage, base_path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")

    base_rough = float(entry["roughness"])
    if use_pbr_maps:
        base_rough = max(base_rough, roughness_floor)
    rough_in = shader.CreateInput("roughness", Sdf.ValueTypeNames.Float)
    rough_in.Set(base_rough)
    color_in = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    color_in.Set(Gf.Vec3f(0.7, 0.7, 0.7))

    reader = UsdShade.Shader.Define(stage, base_path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def make_uv_tex(child_name: str, img_path: Path, colorspace: str):
        tex = UsdShade.Shader.Define(stage, base_path + "/" + child_name)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(img_path.as_posix()))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colorspace)
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        if repeat:
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        return tex

    diff_tex = make_uv_tex("Texture", file, "sRGB")
    if tint is not None:
        diff_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*tint, 1.0))
    diff_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    color_in.ConnectToSource(diff_tex.ConnectableAPI(), "rgb")

    pbr_used = []
    if use_pbr_maps:
        rmap = entry.get("roughness_map")
        if rmap:
            rfile = (SCENE.table_textures / rmap).resolve()
            if rfile.is_file():
                r_tex = make_uv_tex("RoughnessTexture", rfile, "raw")
                span = max(0.0, 1.0 - roughness_floor)
                r_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(span, span, span, 1.0)
                )
                r_tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(roughness_floor, roughness_floor, roughness_floor, 0.0)
                )
                r_tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
                rough_in.ConnectToSource(r_tex.ConnectableAPI(), "r")
                pbr_used.append("roughness")

        nmap = entry.get("normal_map")
        if nmap and normal_strength > 0.0:
            nfile = (SCENE.table_textures / nmap).resolve()
            if nfile.is_file():
                n_tex = make_uv_tex("NormalTexture", nfile, "raw")
                s = float(normal_strength)
                n_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(2.0 * s, 2.0 * s, 2.0, 1.0)
                )
                n_tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(-s, -s, -1.0, 0.0)
                )
                n_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                    n_tex.ConnectableAPI(), "rgb"
                )
                pbr_used.append("normal")

        mmap = entry.get("metallic_map")
        if mmap:
            mfile = (SCENE.table_textures / mmap).resolve()
            if mfile.is_file():
                m_tex = make_uv_tex("MetallicTexture", mfile, "raw")
                m_tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
                shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(
                    m_tex.ConnectableAPI(), "r"
                )
                pbr_used.append("metallic")

    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material, shader, file, pbr_used


def _bind_table(
    stage,
    mesh,
    name: str,
    root: str,
    *,
    dr=None,
    rng=None,
    uv_mode: str = "stretch",
    material_prefix: str = "Table",
    tile_m: float = 1.0,
    allow_tint: bool = False,
) -> dict:
    """Apply a texture to the tabletop mesh (or to a wall panel), create a new material, and bind
    it. Returns the record.

    uv_mode "stretch" stretches the image over the mesh's own x/y extent; when dr sets a
    table_uv_* range the image is also scaled, rotated and offset (and then repeats). uv_mode
    "tile_m" repeats the image every tile_m meters, for the seamless wall textures. With
    dr.use_pbr_maps the PBR maps of the catalog entry are connected as well.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    require_textures([name])
    entry = texture_catalog()[name]
    pts = [(float(point[0]), float(point[1])) for point in mesh.GetPointsAttr().Get()]
    xs, ys = zip(*pts, strict=False)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    dx, dy = max_x - min_x, max_y - min_y
    if min(dx, dy) <= 0:
        raise ValueError(f"table mesh {mesh.GetPath()} has zero x or y extent; cannot texture it")

    use_pbr = bool(dr is not None and getattr(dr, "use_pbr_maps", False))
    uv_scale = 1.0
    uv_rot_deg = 0.0
    uv_offset = (0.0, 0.0)
    tint = None
    repeat = False

    if uv_mode == "tile_m":
        repeat = True
        if dr is not None and rng is not None:
            uv_scale = rng.uniform(*getattr(dr, "wall_uv_scale_range", (0.85, 1.35)))
            uv_offset = (rng.random(), rng.random())
        eff_tile = max(0.15, float(tile_m) / uv_scale)
        xy = [
            Gf.Vec2f((u - min_x) / eff_tile + uv_offset[0], (v - min_y) / eff_tile + uv_offset[1])
            for u, v in pts
        ]
    else:
        scale_lo, scale_hi = getattr(dr, "table_uv_scale_range", (1.0, 1.0)) if dr else (1.0, 1.0)
        do_rot = bool(getattr(dr, "table_uv_rotate", False)) if dr else False
        do_off = bool(getattr(dr, "table_uv_offset", False)) if dr else False
        transform_active = rng is not None and (
            scale_lo != 1.0 or scale_hi != 1.0 or do_rot or do_off
        )
        if transform_active:
            repeat = True
            uv_scale = rng.uniform(scale_lo, scale_hi)
            uv_rot_deg = rng.uniform(0.0, 360.0) if do_rot else 0.0
            uv_offset = (rng.random(), rng.random()) if do_off else (0.0, 0.0)
            rad = math.radians(uv_rot_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            xy = []
            for u, v in pts:
                nu = (u - min_x) / dx - 0.5
                nv = (v - min_y) / dy - 0.5
                ru = (nu * ca - nv * sa) * uv_scale + 0.5 + uv_offset[0]
                rv = (nu * sa + nv * ca) * uv_scale + 0.5 + uv_offset[1]
                xy.append(Gf.Vec2f(ru, rv))
        else:
            xy = [Gf.Vec2f((u - min_x) / dx, (v - min_y) / dy) for u, v in pts]

    if (
        allow_tint
        and dr is not None
        and rng is not None
        and rng.random() < getattr(dr, "table_tint_prob", 0.0)
    ):
        lo, hi = getattr(dr, "table_tint_range", (0.80, 1.15))
        tint = tuple(round(rng.uniform(lo, hi), 3) for _ in range(3))

    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    uv.BlockIndices()
    uv.Set(Vt.Vec2fArray(xy))

    # Each unique texture/tint gets its own material path so Hydra never reuses a stale shader.
    suffix = f"_{_short_tag(tint, use_pbr)}" if (tint is not None or use_pbr) else ""
    base = f"{root}{LOOK_SCOPE}/{material_prefix}_{name}{suffix}"
    material, _, file, pbr_used = _build_pbr_material(
        stage,
        base,
        entry,
        use_pbr_maps=use_pbr,
        roughness_floor=float(getattr(dr, "pbr_roughness_floor", 0.22)) if dr else 0.22,
        normal_strength=float(getattr(dr, "pbr_normal_strength", 0.85)) if dr else 0.85,
        tint=tint,
        repeat=repeat,
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    # Read back: verify image path and UV primvar connection.
    bound = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    surface = bound.ComputeSurfaceSource()[0]
    sampled = UsdShade.Shader(surface.GetInput("diffuseColor").GetConnectedSource()[0].GetPrim())
    uv_reader = UsdShade.Shader(sampled.GetInput("st").GetConnectedSource()[0].GetPrim())
    resolved = Path(sampled.GetInput("file").Get().resolvedPath).resolve()
    if (
        resolved != file
        or list(uv.ComputeFlattened()) != xy
        or uv_reader.GetInput("varname").Get() != "st"
    ):
        raise ValueError(f"table texture {name} bound incorrectly: image path or UVs do not match")

    record = {
        "name": name,
        "category": entry.get("category", "base"),
        "file": entry["file"],
        "resolved_file": str(resolved),
        "material": str(bound.GetPath()),
        "shader": str(surface.GetPath()),
        "roughness": float(surface.GetInput("roughness").Get()),
        "colorspace": sampled.GetInput("sourceColorSpace").Get(),
        "uv_primvar": "st",
        "uv_vertex_count": len(xy),
        "local_xy_extent_m": [dx, dy],
    }
    if use_pbr or repeat or tint is not None:
        record.update(
            pbr_maps=pbr_used,
            uv_scale=round(uv_scale, 4),
            uv_rot_deg=round(uv_rot_deg, 2),
            uv_offset=[round(v, 4) for v in uv_offset],
        )
        if tint is not None:
            record["rgb_gain_linear"] = list(tint)
    return record


# -- wall images (legacy panoramic room walls + seamless PBR wall textures) --


_WARNED_ROOMS: set = set()


def wall_textures(room: str) -> dict:
    """Wall part (back, left) -> texture name of one room's wall image, wall_<room>_<part>."""
    return {part: f"wall_{room}_{part}" for part, _, _ in WALL_FACES.values()}


def _make_wall_panel(
    stage, scene_root, bounds, root: str, wall_path: str, part: str, right, normal, normals=False
):
    """A panel of the size of one wall, WALL_PANEL_OFFSET_M in front of the side that faces the
    table. The walls are Cubes without texture coordinates, so the wall parts texture this panel
    instead. It sits under LOOK_SCOPE, is deleted with it on restore and has no collider.

    normals authors vertex normals, which the normal maps of the seamless wall textures need; the
    wall-image panels keep none, as before those textures existed.
    """
    from pxr import Gf, UsdGeom

    # In the scene root's frame, the frame of the panels' parent (LOOK_SCOPE has no transform).
    wall = stage.GetPrimAtPath(root + wall_path)
    box = bounds.ComputeRelativeBound(wall, scene_root).ComputeAlignedRange()
    low, high = box.GetMin(), box.GetMax()
    across = right.index(1)  # the root axis along the panel's x axis
    depth = [abs(value) for value in normal].index(1)  # the root axis along the normal
    origin = [0.0, 0.0, 0.0]
    origin[depth] = (low if normal[depth] < 0 else high)[depth] + normal[
        depth
    ] * WALL_PANEL_OFFSET_M
    panel = UsdGeom.Mesh.Define(stage, f"{root}{LOOK_SCOPE}/Wall_{part}")
    corners = (
        (low[across], low[2]),
        (high[across], low[2]),
        (high[across], high[2]),
        (low[across], high[2]),
    )
    panel.CreatePointsAttr([Gf.Vec3f(u, v, 0.0) for u, v in corners])
    if normals:
        panel.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 4)
        panel.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    panel.CreateFaceVertexCountsAttr([4])
    panel.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    panel.CreateDoubleSidedAttr(True)
    # Panel x, y, z map to right, up and normal; the translation is along the normal only.
    UsdGeom.Xformable(panel).AddTransformOp().Set(
        Gf.Matrix4d(*right, 0, 0, 0, 1, 0, *normal, 0, *origin, 1)
    )
    return panel


def _bind_walls(stage, room: str, root: str) -> dict:
    """Cover the backdrop and the left panel with the wall images of one room.

    Each wall gets a panel (_make_wall_panel) textured with _bind_table (texture names
    wall_<room>_back and wall_<room>_left, see tools/collect/import_ood_textures.py).

    When the catalog lacks an image of the room, nothing is placed: a warning names the missing
    entries (once per room and process) and the record says so; the rest of the look (table
    texture, lights) is applied as usual.
    """
    names = wall_textures(room)
    missing = missing_textures(names.values())
    if missing:
        if room not in _WARNED_ROOMS:
            _WARNED_ROOMS.add(room)
            logger.warning(
                "wall images of room %r are missing (%s) from %s; the walls keep their authored "
                "look. %s",
                room,
                ", ".join(missing),
                SCENE.table_textures / "catalog.json",
                TEXTURE_HELP,
            )
        return {"room": room, "applied": False, "missing": missing}
    from pxr import Usd, UsdGeom

    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    scene_root = stage.GetPrimAtPath(root)
    panels = []
    for path, (part, right, normal) in WALL_FACES.items():
        panel = _make_wall_panel(stage, scene_root, bounds, root, path, part, right, normal)
        record = _bind_table(stage, panel, names[part], root)
        panels.append({"wall": root + path, "panel": str(panel.GetPath()), **record})
    return {"room": room, "applied": True, "panels": panels}


def _bind_wall_textures(stage, dr, rng, root: str) -> dict:
    """Cover the backdrop and the left panel with seamless textures tiled in meters:
    dr.wall_texture on the backdrop and dr.left_wall_texture on the left panel (sample_look makes
    them the same texture or two different ones). Each wall gets a panel (_make_wall_panel)
    textured with _bind_table; scale and offset of the tiling come from rng."""
    from pxr import Usd, UsdGeom

    part_textures = {
        "back": dr.wall_texture,
        "left": dr.left_wall_texture or dr.wall_texture,
    }
    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    scene_root = stage.GetPrimAtPath(root)
    tile_m = float(getattr(dr, "wall_uv_tile_m", 1.0))
    panels = []
    for path, (part, right, normal) in WALL_FACES.items():
        tex_name = part_textures[part]
        panel = _make_wall_panel(
            stage, scene_root, bounds, root, path, part, right, normal, normals=True
        )
        record = _bind_table(
            stage,
            panel,
            tex_name,
            root,
            dr=dr,
            rng=rng,
            uv_mode="tile_m",
            material_prefix=f"WallMat_{part}",
            tile_m=tile_m,
            allow_tint=False,
        )
        panels.append({"wall": root + path, "panel": str(panel.GetPath()), **record})
    return {
        "applied": True,
        "back_texture": part_textures["back"],
        "left_texture": part_textures["left"],
        "same_walls": part_textures["back"] == part_textures["left"],
        "panels": panels,
    }


# -- basket appearance randomization --


def _basket_box_uv_base(mesh) -> np.ndarray:
    """Box-projected face-varying UVs, in meters, of a triangulated basket mesh: every triangle is
    projected along the axis its normal is closest to."""
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)  # (V, 3)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    if not np.all(counts == 3):
        raise ValueError("basket visual mesh must be triangulated for box UV projection")
    tris = idx.reshape(-1, 3)  # (F, 3)
    p0, p1, p2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    dom = np.argmax(np.abs(normals), axis=1)  # (F,) 0=X, 1=Y, 2=Z
    tri_pts = pts[tris]  # (F, 3, 3)

    uv = np.empty((len(tris), 3, 2), dtype=np.float32)
    m_z = dom == 2
    m_x = dom == 0
    m_y = dom == 1
    uv[m_z, :, 0] = tri_pts[m_z, :, 0]
    uv[m_z, :, 1] = tri_pts[m_z, :, 1]
    uv[m_x, :, 0] = tri_pts[m_x, :, 1]
    uv[m_x, :, 1] = tri_pts[m_x, :, 2]
    uv[m_y, :, 0] = tri_pts[m_y, :, 0]
    uv[m_y, :, 1] = tri_pts[m_y, :, 2]
    return uv.reshape(-1, 2)


def _bind_basket(stage, env, env_index: int, dr, rng, root: str) -> dict:
    """Randomize the basket visual material while keeping colliders and PhysicsPlastic untouched."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    basket_path = _basket_visual_path(root)
    prim = stage.GetPrimAtPath(basket_path)
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
        return {"applied": False, "prim": basket_path, "reason": "missing_mesh"}

    # Preserve original warm-white basket with probability basket_white_prob (default 35%).
    if rng.random() < float(getattr(dr, "basket_white_prob", 0.35)):
        return {"applied": True, "prim": basket_path, "mode": "original_white"}

    mesh = UsdGeom.Mesh(prim)
    basket_textures = tuple(getattr(dr, "look_basket_textures", ()) or ())
    if basket_textures and rng.random() < float(getattr(dr, "basket_texture_prob", 0.30)):
        tex_name = rng.choice(basket_textures)
        require_textures([tex_name])
        entry = texture_catalog()[tex_name]

        cache = getattr(env, "_basket_box_uv_cache", None)
        if cache is None:
            cache = {}
            env._basket_box_uv_cache = cache
        if env_index not in cache:
            cache[env_index] = _basket_box_uv_base(mesh)
        base_uv = cache[env_index]
        tile_m = rng.uniform(0.22, 0.42)
        du, dv = rng.random(), rng.random()
        scaled = base_uv / np.float32(tile_m) + np.array([du, dv], dtype=np.float32)
        uv_pvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        uv_pvar.BlockIndices()
        uv_pvar.Set(Vt.Vec2fArray.FromNumpy(scaled))

        base_path = f"{root}{LOOK_SCOPE}/BasketTex_{tex_name}_{_short_tag(tile_m, du, dv)}"
        material, _, _, pbr_used = _build_pbr_material(
            stage,
            base_path,
            entry,
            use_pbr_maps=bool(getattr(dr, "use_pbr_maps", False)),
            roughness_floor=float(getattr(dr, "pbr_roughness_floor", 0.22)),
            normal_strength=float(getattr(dr, "pbr_normal_strength", 0.85)) * 0.7,
            tint=None,
            repeat=True,
        )
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        return {
            "applied": True,
            "prim": basket_path,
            "mode": "pbr_texture",
            "texture": tex_name,
            "category": entry.get("category", "unknown"),
            "file": entry["file"],
            "tile_m": round(tile_m, 4),
            "pbr_maps": pbr_used,
            "material": str(material.GetPath()),
        }

    # Solid colored plastic / glossy clearcoat / brushed metallic finish.
    base_rgb = rng.choice(dr.basket_colors)
    rgb = tuple(round(min(0.96, max(0.03, c * rng.uniform(0.86, 1.14))), 4) for c in base_rgb)
    roll = rng.random()
    metallic_p = float(getattr(dr, "basket_metallic_prob", 0.12))
    clearcoat_p = float(getattr(dr, "basket_clearcoat_prob", 0.25))
    metallic = 0.0
    clearcoat = 0.0
    clearcoat_rough = 0.15
    if roll < metallic_p:
        finish = "metallic"
        metallic = round(rng.uniform(0.65, 0.90), 3)
        roughness = round(rng.uniform(0.28, 0.55), 3)
    elif roll < metallic_p + clearcoat_p:
        finish = "glossy_clearcoat"
        roughness = round(rng.uniform(0.20, 0.36), 3)
        clearcoat = round(rng.uniform(0.45, 0.85), 3)
        clearcoat_rough = round(rng.uniform(0.10, 0.22), 3)
    else:
        finish = "plastic_matte_satin"
        roughness = round(rng.uniform(*getattr(dr, "basket_roughness_range", (0.28, 0.85))), 3)

    tag = _short_tag(rgb, finish, roughness, metallic, clearcoat)
    mat_path = f"{root}{LOOK_SCOPE}/BasketSolid_{tag}"
    material = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, mat_path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    if clearcoat > 0.0:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(clearcoat)
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(clearcoat_rough)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    return {
        "applied": True,
        "prim": basket_path,
        "mode": "solid_material",
        "finish": finish,
        "rgb_linear": list(rgb),
        "roughness": roughness,
        "metallic": metallic,
        "clearcoat": clearcoat,
        "material": str(material.GetPath()),
    }


# -- lighting --


def _lamp_levels(dr, preset: str, rng):
    """Intensity factors of the four lights and the colors of the last three for this preset,
    with jitter applied. Colors are color temperatures (K), or RGB tuples for RANDOM_RGB."""
    if preset not in dr.light_presets:
        raise ValueError(f"unknown light preset {preset!r}; available: {sorted(dr.light_presets)}")
    gains, colors = dr.light_presets[preset]
    levels = [round(gain * rng.uniform(*dr.light_gain_jitter), 5) for gain in gains]
    if isinstance(colors, str):
        if colors != RANDOM_RGB:
            raise ValueError(
                f"light preset {preset!r}: colors must be color temperatures or {RANDOM_RGB!r}"
            )
        return levels, [tuple(round(rng.random(), 5) for _ in range(3)) for _ in range(3)]
    jitter = dr.light_temperature_jitter_k
    return levels, [temperature + rng.randint(-jitter, jitter) for temperature in colors]


def _bind_lights(stage, dr, rng, root: str) -> dict:
    """Turn off the scene's built-in lights and create a new set from the preset dr.lighting.
    Returns the record; its fixtures hold the actual parameters of each new light."""
    from pxr import Gf, Usd, UsdGeom, UsdLux

    for path in STATION_LIGHTS:
        prim = stage.GetPrimAtPath(root + path)
        if not prim.IsValid():
            raise ValueError(f"built-in light {root + path} missing (scene_cfg.STATION_LIGHTS)")
        if prim.IsA(UsdLux.DomeLight) and not prim.IsActive():
            continue  # environment light is already off
        light = UsdLux.LightAPI(prim)
        light.GetIntensityAttr().Set(0)
        if prim.IsA(UsdLux.DomeLight):
            prim.SetActive(False)  # the renderer allows only one active dome light
    preset = dr.lighting
    levels, colors = _lamp_levels(dr, preset, rng)
    original = preset == "original"
    scope = root + LOOK_SCOPE
    dome = UsdLux.DomeLight.Define(stage, scope + "/Environment")
    dome.CreateIntensityAttr(
        dr.light_environment_intensity if original else dr.light_environment_intensity * levels[0]
    )
    fill = UsdLux.SphereLight.Define(stage, scope + "/CaptureFill")
    fill.CreateRadiusAttr(FILL_LIGHT["radius_m"])
    fill.CreateNormalizeAttr(False)
    fill.CreateIntensityAttr(dr.light_fill_intensity if original else 0.0)
    UsdGeom.XformCommonAPI(fill).SetTranslate(Gf.Vec3d(*FILL_LIGHT["position_m"]))
    lamps = [dome, fill]
    if not original:
        key = UsdLux.DistantLight.Define(stage, scope + "/Key")
        key.CreateAngleAttr(KEY_LIGHT["angle_deg"])
        UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(*KEY_LIGHT["rotation_deg"]))
        lamps.append(key)
        for label, sign in (("Left", -1), ("Right", 1)):
            lamp = UsdLux.SphereLight.Define(stage, f"{scope}/{label}")
            lamp.CreateRadiusAttr(SIDE_LIGHT["radius_m"])
            UsdGeom.XformCommonAPI(lamp).SetTranslate(
                Gf.Vec3d(sign * SIDE_LIGHT["x_m"], SIDE_LIGHT["y_m"], SIDE_LIGHT["z_m"])
            )
            lamps.append(lamp)
        bases = (dr.light_key_intensity, dr.light_side_intensity, dr.light_side_intensity)
        for lamp, gain, color, base in zip(lamps[2:], levels[1:], colors, bases, strict=False):
            light = UsdLux.LightAPI(lamp)
            light.CreateIntensityAttr(base * gain)
            if isinstance(color, tuple):  # RANDOM_RGB preset
                light.CreateColorAttr(Gf.Vec3f(*color))
            else:
                light.CreateEnableColorTemperatureAttr(True)
                light.CreateColorTemperatureAttr(color)
    fixtures = []
    for lamp in lamps:
        prim = lamp.GetPrim()
        light = UsdLux.LightAPI(prim)
        position = (
            UsdGeom.Xformable(prim)
            .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            .ExtractTranslation()
        )
        colored = light.GetEnableColorTemperatureAttr().Get()
        fixture = {
            "prim": str(prim.GetPath()),
            "type": prim.GetTypeName(),
            "position_m": list(position),
            "intensity": float(light.GetIntensityAttr().Get()),
            "temperature_K": float(light.GetColorTemperatureAttr().Get()) if colored else None,
            "radius_m": prim.GetAttribute("inputs:radius").Get(),
            "angle_deg": prim.GetAttribute("inputs:angle").Get(),
        }
        if light.GetColorAttr().HasAuthoredValue():  # RANDOM_RGB preset only
            fixture["color_rgb"] = [float(value) for value in light.GetColorAttr().Get()]
        fixtures.append(fixture)
    return {
        "preset": preset,
        "ambient": fixtures[0]["intensity"],
        "fill": fixtures[1]["intensity"],
        "new_lights": fixtures[2:],
        "fixtures": fixtures,
        "station_lights_muted": [root + path for path in STATION_LIGHTS],
    }


# -- decor --


def _sample_decor(dr, rng) -> list:
    """Draw dr.decor_count decor items, one slot each, then their offset, shape, yaw, and color."""
    slots = dr.decor_slots_x_m
    if dr.decor_count > len(slots):
        raise ValueError(
            f"decor count {dr.decor_count} exceeds slot count {len(slots)} (decor_slots_x_m)"
        )
    if dr.decor_x_jitter_m > DECOR_SLOT_HALF_WIDTH_M:
        raise ValueError(f"decor_x_jitter_m exceeds slot half-width {DECOR_SLOT_HALF_WIDTH_M} m")
    props = []
    for x in rng.sample(slots, dr.decor_count):
        props.append(
            {
                "x_m": x + rng.uniform(-dr.decor_x_jitter_m, dr.decor_x_jitter_m),
                "y_m": rng.uniform(*dr.decor_y_m),
                "shape": rng.choice(dr.decor_shapes),
                "size_m": rng.choice(dr.decor_sizes_m),
                "height_m": rng.choice(dr.decor_heights_m),
                "yaw_deg": rng.uniform(-dr.decor_yaw_deg, dr.decor_yaw_deg),
                "rgb": rng.choice(dr.decor_colors),
            }
        )
    return props


def _half_extents(shape: str, width: float, yaw: float):
    """Half-extents in x and y of a decor item rotated by yaw. For tin both equal the radius."""
    if shape == "tin":
        return width * 0.5, width * 0.5
    cos, sin = abs(math.cos(yaw)), abs(math.sin(yaw))
    return 0.5 * width * (cos + DECOR_BOX_DEPTH_RATIO * sin), 0.5 * width * (
        sin + DECOR_BOX_DEPTH_RATIO * cos
    )


def _place_decor(stage, mesh, dr, props: list, rng, keep_clear: list, root: str) -> list:
    """Place the sampled decor on the table. Items that do not fit their slot move to a free slot;
    items too close to a keep-clear point are pushed back. Returns one record per decor item.

    keep_clear holds the task's keep-clear points [[x, y], ...]. Avoidance considers only y: if a
    decor item's y is within decor_clearance_m of any keep-clear point, it is pushed behind all
    keep-clear points; if it also overlaps in x with the band spanned by those points, it is pushed
    back by a further half of its own depth.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    table = bounds.ComputeWorldBound(mesh.GetPrim()).ComputeAlignedRange()
    low, high = table.GetMin(), table.GetMax()
    slots, clearance = dr.decor_slots_x_m, dr.decor_clearance_m
    planned = [min(slots, key=lambda slot: abs(slot - prop["x_m"])) for prop in props]
    if len(planned) != len(set(planned)):
        raise ValueError("two decor items landed in the same slot")
    rows, occupied = [], set()
    for index, prop in enumerate(props):
        shape, width, height = prop["shape"], prop["size_m"], prop["height_m"]
        if shape not in ("tin", "case", "notepad"):
            raise ValueError(f"unknown decor shape {shape!r}; available: tin, case, notepad")
        requested_x, y = prop["x_m"], prop["y_m"]
        half_x, half_y = _half_extents(shape, width, math.radians(prop["yaw_deg"]))
        planned_slot = planned[index]
        if abs(requested_x - planned_slot) > DECOR_SLOT_HALF_WIDTH_M + 1e-6:
            raise ValueError(
                f"decor x={requested_x:.3f} is over {DECOR_SLOT_HALF_WIDTH_M} m from nearest slot"
            )
        # Prefer the sampled slot; if the table cannot fit the item there, use the nearest slot
        # that is neither used nor reserved, breaking distance ties by seed.
        spare = [slot for slot in slots if slot not in planned and slot not in occupied]
        rng.shuffle(spare)
        spare.sort(key=lambda slot: abs(slot - planned_slot))
        for slot in [planned_slot, *spare]:
            left = max(low[0] + half_x + DECOR_EDGE_MARGIN_M, slot - DECOR_SLOT_HALF_WIDTH_M)
            right = min(high[0] - half_x - DECOR_EDGE_MARGIN_M, slot + DECOR_SLOT_HALF_WIDTH_M)
            if left <= right:
                x = min(max(slot + requested_x - planned_slot, left), right)
                occupied.add(slot)
                break
        else:
            raise ValueError("no free slot can fit this decor item")
        requested_y, adjusted = y, False
        if any(abs(y - point[1]) <= clearance for point in keep_clear):
            x_min = min(point[0] for point in keep_clear) - clearance
            x_max = max(point[0] for point in keep_clear) + clearance
            crosses = x + half_x >= x_min and x - half_x <= x_max
            y = max(
                y,
                max(point[1] for point in keep_clear)
                + (clearance + 0.001)
                + (half_y if crosses else 0.0),
            )
            if not (
                low[1] + half_y + DECOR_EDGE_MARGIN_M <= y <= high[1] - half_y - DECOR_EDGE_MARGIN_M
            ):
                raise ValueError("decor falls off the table after avoiding objects and containers")
            adjusted = True
        if any(abs(y - point[1]) <= clearance for point in keep_clear):
            raise ValueError("decor too close to an object or container")
        if shape == "notepad":
            height = height * DECOR_NOTEPAD_HEIGHT_RATIO
        path = f"{root}{LOOK_SCOPE}/Prop{index}"
        if shape == "tin":
            geometry = UsdGeom.Cylinder.Define(stage, path)
            geometry.CreateAxisAttr(UsdGeom.Tokens.z)
            geometry.CreateHeightAttr(height)
            geometry.CreateRadiusAttr(width / 2)
        else:
            geometry = UsdGeom.Cube.Define(stage, path)
            geometry.CreateSizeAttr(1.0)
        xform = UsdGeom.XformCommonAPI(geometry)
        xform.SetTranslate(Gf.Vec3d(x, y, high[2] + height / 2))
        xform.SetRotate(Gf.Vec3f(0, 0, prop["yaw_deg"]))
        if shape != "tin":
            xform.SetScale(Gf.Vec3f(width, width * DECOR_BOX_DEPTH_RATIO, height))
        geometry.CreateDisplayColorAttr([Gf.Vec3f(*prop["rgb"])])
        geometry.CreateDisplayOpacityAttr([1.0])
        prim = geometry.GetPrim()
        rows.append(
            {
                "prim": path,
                "shape": shape,
                "requested_x_m": requested_x,
                "requested_slot_m": planned_slot,
                "actual_slot_m": slot,
                "xyz_m": [x, y, high[2] + height / 2],
                "requested_y_m": requested_y,
                "resolved_y_m": y,
                "decor_y_adjusted": adjusted,
                "rgb": list(geometry.GetDisplayColorAttr().Get()[0]),
                "opacity": float(geometry.GetDisplayOpacityAttr().Get()[0]),
                "collision": prim.HasAPI(UsdPhysics.CollisionAPI),
                "rigid_body": prim.HasAPI(UsdPhysics.RigidBodyAPI),
            }
        )
    return rows


# -- strong light --


def _strong_light(stage, dr, row: dict, rng) -> dict:
    """Modify the lights created by _bind_lights: brighten and move one side closer, dim the
    other, with one side cool and the other warm. Rewrites the record in row["lights"]."""
    from pxr import Gf, UsdGeom, UsdLux

    bright = rng.choice(("Left", "Right"))
    bright_is_warm = rng.choice((True, False))
    scales = {
        "Environment": rng.uniform(*dr.strong_environment_scale),
        "Key": rng.uniform(*dr.strong_key_scale),
    }
    for side in ("Left", "Right"):
        scales[side] = (
            rng.uniform(*dr.strong_bright_scale)
            if side == bright
            else rng.uniform(*dr.strong_dim_scale)
        )
    for fixture in row["lights"]["fixtures"]:
        prim = stage.GetPrimAtPath(fixture["prim"])
        name = prim.GetName()
        if name not in scales:
            continue
        light = UsdLux.LightAPI(prim)
        fixture["intensity"] *= scales[name]
        light.GetIntensityAttr().Set(fixture["intensity"])
        if name in ("Left", "Right"):
            warm = (name == bright) == bright_is_warm
            temperature = rng.randint(*dr.strong_warm_k) if warm else rng.randint(*dr.strong_cool_k)
            fixture["temperature_K"] = temperature
            light.GetColorTemperatureAttr().Set(temperature)
        if name == bright:
            x = -dr.strong_bright_x_m if name == "Left" else dr.strong_bright_x_m
            position = Gf.Vec3d(
                x, rng.uniform(*dr.strong_bright_y_m), rng.uniform(*dr.strong_bright_z_m)
            )
            radius = rng.uniform(*dr.strong_bright_radius_m)
            UsdGeom.XformCommonAPI(prim).SetTranslate(position)
            UsdLux.SphereLight(prim).GetRadiusAttr().Set(radius)
            fixture.update(position_m=list(position), radius_m=radius)
    row["lights"]["ambient"] = next(
        fixture["intensity"]
        for fixture in row["lights"]["fixtures"]
        if fixture["type"] == "DomeLight"
    )
    return {"dominant_side": bright, "intensity_scale": scales}


# -- strong surface --


def _other_texture(dr, rng) -> str:
    """Table texture for strong surface: one from look_textures that differs from dr.texture."""
    others = [name for name in dr.look_textures if name != dr.texture]
    return rng.choice(others) if others else dr.texture


def _strong_surface(stage, mesh, dr, row: dict, rng, root: str) -> dict:
    """Change the tabletop material's roughness, texture scale, and tint, and recolor the backdrop
    and left panel. Rewrites the record in row["table"]."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    roughness = rng.uniform(*dr.strong_roughness)
    uv_scale = rng.uniform(*dr.strong_uv_scale)
    tint = rng.choice(dr.strong_tints)
    table = row["table"]
    shader = UsdShade.Shader(stage.GetPrimAtPath(table["shader"]))
    shader.GetInput("roughness").Set(roughness)
    texture = UsdShade.Shader(shader.GetInput("diffuseColor").GetConnectedSource()[0].GetPrim())
    texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*tint, 1.0))
    for axis in ("wrapS", "wrapT"):
        texture.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("repeat")
    uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    centre = Gf.Vec2f(0.5, 0.5)
    uv.Set(
        Vt.Vec2fArray(
            [Gf.Vec2f(*((point - centre) * uv_scale + centre)) for point in uv.ComputeFlattened()]
        )
    )
    table.update(roughness=roughness, uv_scale=uv_scale, rgb_gain_linear=list(tint))

    wall_color = rng.choice(dr.strong_wall_colors)
    material = UsdShade.Material.Define(stage, f"{root}{LOOK_SCOPE}/StrongDRWall")
    wall_shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
    wall_shader.CreateIdAttr("UsdPreviewSurface")
    wall_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*wall_color))
    wall_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(dr.strong_wall_roughness)
    wall_shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(wall_shader.ConnectableAPI(), "surface")
    walls = []
    for path in WALLS:
        prim = stage.GetPrimAtPath(root + path)
        if prim and prim.IsA(UsdGeom.Gprim):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
            walls.append(root + path)
    if not walls:
        raise ValueError("scene has no backdrop or panel to recolor")
    row["wall_override"] = True
    return {"walls": walls, "wall_rgb_linear": list(wall_color)}
