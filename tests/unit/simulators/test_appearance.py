"""The workcell appearance randomization without Isaac Sim: the look a seed draws, wall images, OOD
textures and colored lights.

appearance.py imports the scene config (Isaac Lab) at the top, so it is loaded here from its file
with two stand-ins: a scene config holding the names it reads, and the real, dependency-free
events.base. The golden values were drawn by sample_look before wall images existed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import r2s2r

pytestmark = pytest.mark.fast

SRC = Path(r2s2r.__file__).resolve().parent
APPEARANCE = SRC / "simulators/isaac/assets/scenes/workcell_sh/mdp/appearance.py"
EVENTS = "r2s2r.simulators.isaac.common.mdp.events"
SCENE_CFG = "r2s2r.simulators.isaac.assets.scenes.workcell_sh.scene_cfg"
WALL_FACES = {
    "/Backdrop": ("back", (1, 0, 0), (0, -1, 0)),
    "/LeftWall": ("left", (0, 1, 0), (1, 0, 0)),
}
COLLECTION_TEXTURES = (
    "gray_laminate",
    "natural_maple",
    "sand_composite",
    "pale_slate",
    "soft_gray",
    "white_oak",
)


@pytest.fixture
def textures(tmp_path) -> Path:
    """A table_textures/ folder with the six collection textures and their catalog."""
    folder = tmp_path / "table_textures"
    folder.mkdir()
    write_catalog(folder, COLLECTION_TEXTURES)
    return folder


def write_catalog(folder: Path, names, files=True) -> None:
    materials = {name: {"file": f"{name}.png", "roughness": 0.5} for name in names}
    (folder / "catalog.json").write_text(json.dumps({"materials": materials}), encoding="utf-8")
    if files:
        for name in names:
            (folder / f"{name}.png").write_bytes(b"png")


@pytest.fixture
def appearance(monkeypatch, textures):
    """appearance.py loaded with a stand-in scene config whose table textures are `textures`."""
    events = types.ModuleType(EVENTS)
    events.__path__ = []
    spec = importlib.util.spec_from_file_location(
        f"{EVENTS}.base", SRC / "simulators/isaac/common/mdp/events/base.py"
    )
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    scene_cfg = types.ModuleType(SCENE_CFG)
    scene_cfg.__dict__.update(
        BASKET_VISUAL_REL="Basket/Visual",
        LOOK_SCOPE="/DomainRandomization",
        SCENE=SimpleNamespace(table_textures=textures),
        STATION_LIGHTS=("/Lights/Ambient", "/Lights/Softbox"),
        SURFACES=("/TableSurface", "/Backdrop", "/LeftWall"),
        TABLE_SURFACE="/TableSurface",
        WALL_FACES=WALL_FACES,
        WALLS=("/Backdrop", "/LeftWall"),
    )
    monkeypatch.setitem(sys.modules, EVENTS, events)
    monkeypatch.setitem(sys.modules, f"{EVENTS}.base", base)
    monkeypatch.setitem(sys.modules, SCENE_CFG, scene_cfg)
    spec = importlib.util.spec_from_file_location("appearance_under_test", APPEARANCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scene_dr(**changes) -> SimpleNamespace:
    """The sampling fields of scene_cfg.AppearanceRandomizationCfg, with their defaults."""
    fields = {
        "look_textures": COLLECTION_TEXTURES,
        "look_lighting_weights": {"original": 5, "neutral": 13, "warm_left": 6, "cool_right": 6},
        "look_decor_count_weights": (6, 9, 9, 6),
        "look_strong_weights": {"none": 80, "light": 0, "surface": 0, "both": 20},
        "look_strong_lighting": "neutral",
        "light_presets": {
            "original": ((1, 1, 1, 1), (6500, 6500, 6500)),
            "neutral": ((0.86, 0.92, 0.86, 0.86), (6500, 6500, 6500)),
            "warm_left": ((0.9, 0.92, 1.18, 0.66), (6100, 4600, 6500)),
            "cool_right": ((0.92, 0.94, 0.66, 1.18), (6600, 6500, 8200)),
        },
        "light_gain_jitter": (0.94, 1.06),
        "light_temperature_jitter_k": 100,
        "look_walls": (),
        "texture": "natural_maple",
        "wall": "",
    }
    fields.update(changes)
    return SimpleNamespace(**fields)


def task_dr(**changes) -> SimpleNamespace:
    """pick_place_basket's dr: no decor."""
    return scene_dr(look_decor_count_weights=(1, 0, 0, 0), **changes)


STRONG = ["texture", "light", "decor", "strong_light", "surface"]
PLAIN = ["texture", "light", "decor"]
# (seed, texture, lighting, decor count, parts) drawn before wall images existed.
GOLDEN_SCENE = [
    (0, "white_oak", "neutral", 3, STRONG),
    (1, "white_oak", "original", 1, PLAIN),
    (2, "sand_composite", "neutral", 2, PLAIN),
    (7, "pale_slate", "neutral", 0, PLAIN),
    (42, "soft_gray", "original", 0, PLAIN),
    (2026, "pale_slate", "neutral", 0, PLAIN),
    (123456789, "sand_composite", "neutral", 2, PLAIN),
    (4294967295, "natural_maple", "neutral", 2, PLAIN),
]
GOLDEN_DIGEST = {
    "scene": "a6a51b3e4e5c8cfbae7596f1a04f74ba2c517646e7db0969f91662e2bc54ca34",
    "task": "3b069725d06bb109416fe19bbf5d0e777090098990d0916c7a3d4a79110916c9",
}


def look(appearance, dr, seed: int) -> tuple:
    appearance.sample_look(dr, seed)
    return dr.texture, dr.lighting, dr.decor_count, list(dr.appearance_parts)


def test_collection_looks_are_unchanged_for_the_same_seed(appearance):
    """Tasks without wall images (look_walls empty) draw what they drew before walls existed."""
    for seed, *expected in GOLDEN_SCENE:
        assert look(appearance, scene_dr(), seed) == tuple(expected)
        task = look(appearance, task_dr(), seed)
        assert task == (expected[0], expected[1], 0, expected[3])
    for name, make in (("scene", scene_dr), ("task", task_dr)):
        digest = hashlib.sha256()
        for seed in range(2000):
            dr = make()
            appearance.sample_look(dr, seed)
            row = (seed, dr.texture, dr.lighting, dr.decor_count, tuple(dr.appearance_parts))
            digest.update(repr(row).encode())
        assert digest.hexdigest() == GOLDEN_DIGEST[name], name
        assert make().wall == ""


def test_walls_are_drawn_last_and_leave_the_other_values_alone(appearance):
    rooms = ("bindery", "ceramics", "radio", "linen", "tea", "printshop")
    seen = set()
    for seed in range(300):
        plain = look(appearance, task_dr(), seed)
        dr = task_dr(look_walls=rooms)
        walled = look(appearance, dr, seed)
        assert walled[:3] == plain[:3] and walled[3] == [*plain[3], "wall"]
        assert dr.wall in rooms
        seen.add(dr.wall)
        assert look(appearance, task_dr(look_walls=rooms), seed) == walled  # deterministic
    assert seen == set(rooms)


def test_wall_textures_and_basket_are_drawn_last_and_leave_the_other_values_alone(appearance):
    """The parts of the rich visual randomization come after everything else, so a task with them
    draws the same texture, lighting, decor and strong parts as one without."""
    pool = ("brick_a", "brick_b", "plaster_c", "wood_d")
    same = different = 0
    for seed in range(300):
        plain = look(appearance, task_dr(), seed)
        dr = task_dr(look_wall_textures=pool, basket_appearance=True)
        rich = look(appearance, dr, seed)
        assert rich[:3] == plain[:3] and rich[3] == [*plain[3], "wall_texture", "basket"]
        assert dr.wall_texture in pool and dr.left_wall_texture in pool
        same += dr.wall_texture == dr.left_wall_texture
        different += dr.wall_texture != dr.left_wall_texture
        again = task_dr(look_wall_textures=pool, basket_appearance=True)
        assert look(appearance, again, seed) == rich  # deterministic
        assert (again.wall_texture, again.left_wall_texture) == (
            dr.wall_texture,
            dr.left_wall_texture,
        )
    assert same and different  # the two walls share a texture in some looks and differ in others
    dr = task_dr(look_wall_textures=pool[:1])  # a single candidate goes on both walls
    appearance.sample_look(dr, 7)
    assert dr.wall_texture == dr.left_wall_texture == pool[0]
    assert "basket" not in dr.appearance_parts


def test_missing_wall_images_are_skipped_with_one_warning(appearance, textures, caplog):
    caplog.set_level(logging.WARNING)
    first = appearance._bind_walls(None, "bindery", "/World/envs/env_0/Workcell")
    again = appearance._bind_walls(None, "bindery", "/World/envs/env_0/Workcell")
    assert (
        first
        == again
        == {
            "room": "bindery",
            "applied": False,
            "missing": ["wall_bindery_back", "wall_bindery_left"],
        }
    )
    warnings = [r for r in caplog.records if "wall images of room 'bindery'" in r.getMessage()]
    assert len(warnings) == 1 and "import_ood_textures.py" in warnings[0].getMessage()
    # One image of the room in the catalog is not enough: both are needed.
    write_catalog(textures, (*COLLECTION_TEXTURES, "wall_tea_back"))
    partial = appearance._bind_walls(None, "tea", "/World/envs/env_0/Workcell")
    assert partial["applied"] is False and partial["missing"] == ["wall_tea_left"]


def test_wall_texture_names(appearance):
    assert appearance.wall_textures("linen") == {
        "back": "wall_linen_back",
        "left": "wall_linen_left",
    }


@pytest.mark.parametrize("files", [False, True])
def test_unprepared_textures_are_named_with_the_way_to_prepare_them(appearance, textures, files):
    names = ("walnut_veneer", "marble_01")
    if files:  # catalog entry without its image counts as missing too
        write_catalog(textures, (*COLLECTION_TEXTURES, *names), files=False)
    assert appearance.missing_textures(COLLECTION_TEXTURES) == []
    assert appearance.missing_textures((*names, "white_oak")) == list(names)
    with pytest.raises(ValueError, match="walnut_veneer, marble_01") as error:
        appearance.require_textures(names)
    assert "tools/collect/import_ood_textures.py" in str(error.value)
    dr = task_dr(look_textures=names, texture="walnut_veneer")
    with pytest.raises(ValueError, match="walnut_veneer, marble_01"):
        appearance._check_look_textures(dr)
    appearance._check_look_textures(task_dr())  # the collection textures are in place


def test_environment_ood_requires_all_wall_and_basket_images(appearance):
    dr = task_dr(
        look_walls=("tea",), basket_appearance=True, look_basket_textures=("basket_wicker",)
    )
    with pytest.raises(ValueError) as error:
        appearance._check_look_textures(dr)
    for name in ("wall_tea_left", "wall_tea_back", "basket_wicker"):
        assert name in str(error.value)


def test_random_rgb_lights_and_unchanged_color_temperatures(appearance):
    dr = scene_dr(light_presets={"random_rgb": ((1.0, 1.0, 1.0, 1.0), appearance.RANDOM_RGB)})
    levels, colors = appearance._lamp_levels(dr, "random_rgb", random.Random(3))
    assert len(levels) == 4 and len(colors) == 3
    assert all(len(color) == 3 and all(0 <= c < 1 for c in color) for color in colors)
    assert len({tuple(color) for color in colors}) == 3
    # Color-temperature presets draw exactly as before: gains first, then one jitter per light.
    dr, rng, reference = scene_dr(), random.Random(11), random.Random(11)
    levels, kelvin = appearance._lamp_levels(dr, "warm_left", rng)
    gains, temperatures = dr.light_presets["warm_left"]
    assert levels == [round(g * reference.uniform(0.94, 1.06), 5) for g in gains]
    assert kelvin == [t + reference.randint(-100, 100) for t in temperatures]
    with pytest.raises(ValueError, match="color temperatures"):
        appearance._lamp_levels(scene_dr(light_presets={"x": ((1, 1, 1, 1), "rgb")}), "x", rng)
