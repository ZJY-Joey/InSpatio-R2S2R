"""Offline tests for rich PBR visual domain randomization in training and evaluation.

They import Isaac Lab task configs and USD, so they run in Isaac Sim's Python
(tools/collect/isaac.sh -m pytest tests/unit/collect -m isaac) and are skipped where Isaac Lab is
not installed. No simulator is started and no texture image is read.
"""

from __future__ import annotations

import collections
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("isaaclab")

from r2s2r.collect.pipeline.plan import config_hash, make_specs, parse_only, spec_seed
from r2s2r.simulators.isaac.assets.scenes.workcell_sh import scene_cfg
from r2s2r.simulators.isaac.assets.scenes.workcell_sh.mdp import appearance
from r2s2r.simulators.isaac.assets.scenes.workcell_sh.mdp.appearance import (
    RANDOM_RGB,
    sample_look,
)
from r2s2r.tasks.pick_place_basket.task_cfg import (
    APPEARANCE_OOD_BASKET_TEXTURES,
    APPEARANCE_OOD_TEXTURES,
    APPEARANCE_OOD_WALLS,
)
from r2s2r.tasks.registry import get_task, task_entry

pytestmark = pytest.mark.isaac

ENV = "/World/envs/env_0"
ROOT = ENV + "/Workcell"  # the scene root of one environment


def test_rich_dr_lockfile_disjoint_from_ood_and_clean_table_pool():
    lock_path = Path(scene_cfg.__file__).resolve().parent / "rich_textures_lock.json"
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    assert data["license"] == "CC0-1.0"
    assets = data["assets"]
    ood = (
        set(APPEARANCE_OOD_TEXTURES)
        | set(APPEARANCE_OOD_BASKET_TEXTURES)
        | set(APPEARANCE_OOD_WALLS)
    )
    assert not (set(assets) & ood)
    table_names = [n for n, m in assets.items() if "table" in m["roles"]]
    wall_names = [n for n, m in assets.items() if "wall" in m["roles"]]
    assert len(table_names) >= 150
    assert len(wall_names) >= 100
    assert all("wall" not in n.lower() for n in table_names)


def test_legacy_train_task_unchanged():
    base = get_task("pick_place_basket_train")()
    assert not base.dr.use_pbr_maps
    assert not base.dr.basket_appearance
    assert base.dr.look_wall_textures == ()
    assert len(base.dr.look_textures) == 6
    assert tuple(base.variation["visual_mode"]) == ("clean", "random")
    sample_look(base.dr, 12345)
    assert "wall_texture" not in base.dr.appearance_parts
    assert "basket" not in base.dr.appearance_parts


def test_rich_dr_task_registration_and_30_70_split():
    cls = get_task("pick_place_basket_train_rich_dr")
    module, _, cls_name = task_entry("pick_place_basket_train_rich_dr").partition(":")
    assert cls.__module__ == module and cls.__name__ == cls_name

    cfg = cls()
    assert config_hash(cfg) == config_hash(cls())
    assert cfg.dr.use_pbr_maps is True
    assert cfg.dr.basket_appearance is True
    assert cfg.dr.light_presets["random_rgb"][1] == RANDOM_RGB

    ood = (
        set(APPEARANCE_OOD_TEXTURES)
        | set(APPEARANCE_OOD_BASKET_TEXTURES)
        | set(APPEARANCE_OOD_WALLS)
    )
    assert not (set(cfg.dr.look_textures) & ood)
    assert not (set(cfg.dr.look_wall_textures) & ood)
    assert not (set(cfg.dr.look_basket_textures) & ood)

    # Exact 30% clean / 70% random across 4,400 episodes (60 clean + 140 random per SKU).
    specs, _ = make_specs(cls, count=4400, seed=20261209)
    per_sku = collections.Counter((s.variant["sku"], s.variant["visual_mode"]) for s in specs)
    for sku in cfg.skus:
        assert per_sku[(sku, "clean")] == 60
        assert per_sku[(sku, "random")] == 140

    # `--only` filter still isolates either visual_mode cleanly.
    only_rand, _ = make_specs(
        cls, count=44, seed=1, only=parse_only(["visual_mode=random"], cfg.variation)
    )
    assert {s.variant["visual_mode"] for s in only_rand} == {"random"}
    only_clean, _ = make_specs(
        cls, count=44, seed=1, only=parse_only(["visual_mode=clean"], cfg.variation)
    )
    assert {s.variant["visual_mode"] for s in only_clean} == {"clean"}


def test_rich_dr_sample_look_distribution():
    cfg = get_task("pick_place_basket_train_rich_dr")()
    n = 4000
    rgb_n = strong_n = same_wall_n = 0
    for i in range(n):
        sample_look(cfg.dr, spec_seed("pick_place_basket_train_rich_dr", 20261209, i))
        if cfg.dr.lighting == "random_rgb":
            rgb_n += 1
        if "strong_light" in cfg.dr.appearance_parts:
            strong_n += 1
        if cfg.dr.wall_texture == cfg.dr.left_wall_texture:
            same_wall_n += 1
        assert "wall_texture" in cfg.dr.appearance_parts
        assert "basket" in cfg.dr.appearance_parts
        assert "surface" not in cfg.dr.appearance_parts

    assert 0.12 <= rgb_n / n <= 0.18
    assert 0.17 <= strong_n / n <= 0.23
    assert 0.45 <= same_wall_n / n <= 0.55


# -- the USD the event authors, on a stage built here (no simulator, no images) --


@pytest.fixture
def workcell(tmp_path, monkeypatch):
    """A stage with the prims the appearance event touches and a texture folder of its own: a
    tabletop quad, the two walls, the two built-in lights and a two-triangle basket bound to a
    material of its own."""
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

    folder = tmp_path / "table_textures"
    folder.mkdir()
    names = ("oak", "plaster", "wall_room_back", "wall_room_left")
    materials = {name: {"file": f"{name}.png", "roughness": 0.5} for name in names}
    (folder / "catalog.json").write_text(json.dumps({"materials": materials}), encoding="utf-8")
    for name in names:
        (folder / f"{name}.png").write_bytes(b"")
    monkeypatch.setattr(appearance, "SCENE", SimpleNamespace(table_textures=folder))

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, ROOT)
    table = UsdGeom.Mesh.Define(stage, ROOT + scene_cfg.TABLE_SURFACE)
    corners = ((-0.6, -0.4), (0.6, -0.4), (0.6, 0.4), (-0.6, 0.4))
    table.CreatePointsAttr([Gf.Vec3f(x, y, 0.0) for x, y in corners])
    table.CreateFaceVertexCountsAttr([4])
    table.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    for wall in scene_cfg.WALLS:
        UsdGeom.Cube.Define(stage, ROOT + wall)
    for light in scene_cfg.STATION_LIGHTS:
        UsdLux.SphereLight.Define(stage, ROOT + light).CreateIntensityAttr(1000.0)
    white = UsdShade.Material.Define(stage, "/World/Looks/BasketWhite")
    basket = UsdGeom.Mesh.Define(stage, f"{ENV}/{scene_cfg.BASKET_VISUAL_REL}")
    basket.CreatePointsAttr(
        [Gf.Vec3f(x, y, 0.0) for x, y in ((0.0, 0.0), (0.3, 0.0), (0.3, 0.2), (0.0, 0.2))]
    )
    basket.CreateFaceVertexCountsAttr([3, 3])
    basket.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(basket.GetPrim()).Bind(white)
    return SimpleNamespace(stage=stage, table=table, basket=basket, basket_material=white)


def basket_dr(**changes) -> SimpleNamespace:
    """The basket fields of AppearanceRandomizationCfg, set so that a texture is always drawn."""
    fields = {
        "basket_white_prob": 0.0,
        "basket_texture_prob": 1.0,
        "look_basket_textures": ("oak",),
        "use_pbr_maps": False,
        "pbr_roughness_floor": 0.22,
        "pbr_normal_strength": 0.85,
        "basket_colors": ((0.5, 0.1, 0.1),),
        "basket_roughness_range": (0.3, 0.8),
        "basket_metallic_prob": 0.0,
        "basket_clearcoat_prob": 0.0,
    }
    fields.update(changes)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize("authored_uv", [True, False])
def test_basket_look_is_undone_by_the_next_reset(workcell, authored_uv):
    """A basket texture replaces the basket's material and its texture coordinates. Restoring
    brings back the authored material and coordinates, or removes the coordinates when the basket
    had none."""
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    stage, table, basket = workcell.stage, workcell.table, workcell.basket
    primvars = UsdGeom.PrimvarsAPI(basket)
    authored = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    if authored_uv:
        primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            Vt.Vec2fArray(authored)
        )
    baseline = appearance._capture_baseline(stage, ROOT, table)

    record = appearance._bind_basket(
        stage, SimpleNamespace(), 0, basket_dr(), random.Random(0), ROOT
    )
    assert record["mode"] == "pbr_texture" and record["texture"] == "oak"
    uv = primvars.GetPrimvar("st")
    assert uv.GetInterpolation() == UsdGeom.Tokens.faceVarying and len(uv.Get()) == 6
    bound = UsdShade.MaterialBindingAPI(basket).ComputeBoundMaterial()[0]
    assert str(bound.GetPath()).startswith(ROOT + scene_cfg.LOOK_SCOPE)

    appearance._restore_baseline(stage, ROOT, table, baseline)
    bound = UsdShade.MaterialBindingAPI(basket).ComputeBoundMaterial()[0]
    assert bound.GetPath() == workcell.basket_material.GetPath()
    assert not stage.GetPrimAtPath(ROOT + scene_cfg.LOOK_SCOPE)
    if authored_uv:
        uv = primvars.GetPrimvar("st")
        assert uv.GetInterpolation() == UsdGeom.Tokens.vertex
        assert [tuple(value) for value in uv.Get()] == authored
    else:
        assert not primvars.HasPrimvar("st")


def test_basket_solid_color_leaves_the_texture_coordinates_alone(workcell):
    stage, table, basket = workcell.stage, workcell.table, workcell.basket
    from pxr import UsdGeom, UsdShade

    baseline = appearance._capture_baseline(stage, ROOT, table)
    dr = basket_dr(basket_texture_prob=0.0)
    record = appearance._bind_basket(stage, SimpleNamespace(), 0, dr, random.Random(0), ROOT)
    assert record["mode"] == "solid_material" and record["finish"] == "plastic_matte_satin"
    assert not UsdGeom.PrimvarsAPI(basket).HasPrimvar("st")
    bound = UsdShade.MaterialBindingAPI(basket).ComputeBoundMaterial()[0]
    assert str(bound.GetPath()) == record["material"]
    # the original basket: nothing is bound, the record says so
    record = appearance._bind_basket(
        stage, SimpleNamespace(), 0, basket_dr(basket_white_prob=1.0), random.Random(0), ROOT
    )
    assert record == {
        "applied": True,
        "prim": f"{ENV}/{scene_cfg.BASKET_VISUAL_REL}",
        "mode": "original_white",
    }
    appearance._restore_baseline(stage, ROOT, table, baseline)
    bound = UsdShade.MaterialBindingAPI(basket).ComputeBoundMaterial()[0]
    assert bound.GetPath() == workcell.basket_material.GetPath()


def test_plain_table_texture_is_bound_as_before_pbr_maps(workcell):
    """With the defaults of AppearanceRandomizationCfg (no PBR maps, UV transform or tint) the
    tabletop gets the material the collection tasks always had: one image stretched over the table
    under the same prim path, no further shader inputs, and no random draw."""
    from pxr import UsdGeom, UsdShade

    stage, table = workcell.stage, workcell.table
    dr = SimpleNamespace(
        use_pbr_maps=False,
        table_uv_scale_range=(1.0, 1.0),
        table_uv_rotate=False,
        table_uv_offset=False,
        table_tint_prob=0.0,
    )
    rng = random.Random(0)
    state = rng.getstate()
    record = appearance._bind_table(stage, table, "oak", ROOT, dr=dr, rng=rng, allow_tint=False)
    assert rng.getstate() == state
    assert record["material"] == f"{ROOT}{scene_cfg.LOOK_SCOPE}/Table_oak"
    assert record["file"] == "oak.png" and record["category"] == "base"
    assert not {"pbr_maps", "uv_scale", "uv_rot_deg", "uv_offset", "rgb_gain_linear"} & set(record)
    material = stage.GetPrimAtPath(record["material"])
    assert sorted(child.GetName() for child in material.GetChildren()) == [
        "Surface",
        "Texture",
        "UV",
    ]
    surface = UsdShade.Shader(stage.GetPrimAtPath(record["shader"]))
    assert sorted(i.GetBaseName() for i in surface.GetInputs()) == ["diffuseColor", "roughness"]
    texture = UsdShade.Shader(material.GetChild("Texture"))
    assert sorted(i.GetBaseName() for i in texture.GetInputs()) == [
        "file",
        "sourceColorSpace",
        "st",
    ]
    uv = UsdGeom.PrimvarsAPI(table).GetPrimvar("st")
    assert [tuple(value) for value in uv.Get()] == [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


def test_only_the_seamless_wall_panels_have_normals(workcell):
    """The wall-image panels of the appearance OOD task are authored as before the seamless wall
    textures existed; only the panels of those textures get vertex normals, for their normal
    maps."""
    from pxr import UsdGeom

    stage, table = workcell.stage, workcell.table
    baseline = appearance._capture_baseline(stage, ROOT, table)
    record = appearance._bind_walls(stage, "room", ROOT)
    assert record["applied"] and len(record["panels"]) == 2
    for panel in record["panels"]:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(panel["panel"]))
        assert not mesh.GetNormalsAttr().HasAuthoredValue()
        assert panel["material"] == f"{ROOT}{scene_cfg.LOOK_SCOPE}/Table_{panel['name']}"
    appearance._restore_baseline(stage, ROOT, table, baseline)

    dr = SimpleNamespace(
        wall_texture="plaster",
        left_wall_texture="plaster",
        wall_uv_tile_m=1.0,
        wall_uv_scale_range=(0.75, 1.45),
        use_pbr_maps=True,
        pbr_roughness_floor=0.22,
        pbr_normal_strength=0.85,
    )
    record = appearance._bind_wall_textures(stage, dr, random.Random(0), ROOT)
    assert record["same_walls"] and len(record["panels"]) == 2
    for panel in record["panels"]:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(panel["panel"]))
        assert len(mesh.GetNormalsAttr().Get()) == 4
        assert mesh.GetNormalsInterpolation() == UsdGeom.Tokens.vertex
        assert 0.75 <= panel["uv_scale"] <= 1.45


@pytest.mark.parametrize("seed", (2026, 2027, 2028))
def test_object_ood_plan(seed):
    cls = get_task("pick_place_basket_eval_object_ood")
    cfg = cls()
    assert cfg.dataset_split == "test"
    assert cfg.dr.use_pbr_maps and cfg.dr.basket_appearance
    assert len(set(cfg.skus)) == len(cfg.skus) == 10
    assert set(cfg.skus).isdisjoint(get_task("pick_place_basket_train_rich_dr")().skus)
    specs, _ = make_specs(cls, count=100, seed=seed)
    assert collections.Counter((s.variant["sku"], s.variant["visual_mode"]) for s in specs) == {
        (sku, mode): 5 for sku in cfg.skus for mode in ("clean", "random")
    }


@pytest.mark.parametrize(("split", "per_sku"), [("smoke", 1), ("dev", 4), ("sealed", 8)])
def test_object_ood_expert_plan(split, per_sku):
    from tools.collect.expert_eval.run_eval import _resolve_specs

    cfg, specs, _, _ = _resolve_specs("pick_place_basket_eval_object_ood", split, None, None, [])
    assert collections.Counter((s.variant["sku"], s.variant["visual_mode"]) for s in specs) == {
        (sku, "clean"): per_sku for sku in cfg.skus
    }
