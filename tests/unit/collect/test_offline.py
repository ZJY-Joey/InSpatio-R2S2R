"""Collection tests without a running simulator, on the real assets and task configs.

They import Isaac Lab task configs and pinocchio, so they run in Isaac Sim's Python with the asset
data in place (tools/collect/isaac.sh -m pytest tests/unit/collect -m isaac) and are skipped where
Isaac Lab is not installed. Where it is installed, a missing pinocchio is an error, not a skip.
"""

import pytest

pytest.importorskip("isaaclab")

import hashlib
import json
import random
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from r2s2r.collect.experts.adapters import OpenLoopPolicy, reactive
from r2s2r.collect.experts.context import (
    CamerasUnavailable,
    EpisodeSpec,
    ExpertContext,
    LayoutInfeasible,
    load_entry,
    wants_cameras,
)
from r2s2r.collect.experts.planning.kinematics import ArmKinematics, IKError, grasp_frame, make_pose
from r2s2r.collect.pipeline.plan import config_hash, make_specs, variant_grid
from r2s2r.collect.pipeline.robot import load_robot_info
from r2s2r.datasets import schema
from r2s2r.datasets.writer import (
    BackgroundVideoWriter,
    VideoWriter,
    count_video_frames,
)
from r2s2r.simulators.isaac.assets.registry import (
    ROOT,
    get_container,
    get_object,
    get_robot,
    get_scene,
    list_objects,
    manifest,
)
from r2s2r.simulators.isaac.common.mdp.events.placement import yaw_pose
from r2s2r.simulators.isaac.common.timing import resolve_timing
from r2s2r.tasks.pick_place_basket import OBJECT_OOD_SKUS
from r2s2r.tasks.pick_place_basket.mdp.layout import (
    basket_outline,
    footprint_gap,
    head_camera,
    object_outline,
    rest_faces,
    sample_layout,
    station_frame,
)
from r2s2r.tasks.pick_place_basket.task_cfg import RandomizationCfg
from r2s2r.tasks.registry import get_task, list_tasks, task_entry

from .fake_context import FakeContext

pytestmark = pytest.mark.isaac

VARIANT = {"sku": "Capture_RI_023", "visual_mode": "clean"}


# -- timing --


def test_timing_default():
    timing = resolve_timing(20, 200, 100)
    assert (timing.decimation, timing.interp_steps, timing.physics_per_interp) == (10, 5, 2)
    assert [timing.fraction(i) for i in range(10)] == [
        0.2,
        0.2,
        0.4,
        0.4,
        0.6,
        0.6,
        0.8,
        0.8,
        1.0,
        1.0,
    ]
    assert resolve_timing(20, 400, 100).decimation == 20


@pytest.mark.parametrize(
    "frequencies", [(20, 250, 100), (20, 200, 30), (30, 200, 100), (20, 200, 150), (0, 200, 100)]
)
def test_timing_rejects_non_divisible(frequencies):
    with pytest.raises(ValueError):
        resolve_timing(*frequencies)


# -- assets --


def test_manifest_files_exist_and_match_hashes():
    for record in manifest()["files"]:
        path = ROOT / record["path"]
        assert path.is_file(), record["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], record["path"]


@pytest.mark.parametrize("explicit", [False, True])
def test_patch_workcell_updates_hash_through_asset_root_alias(tmp_path, monkeypatch, explicit):
    import sys

    from tools.collect import patch_workcell_gripper as patcher

    from r2s2r.simulators.isaac.assets import registry

    rel = "assets/robots/piper_dual/robot.usdc"
    root = tmp_path / "cache"
    robot = root / rel
    robot.parent.mkdir(parents=True)
    target = tmp_path / "source.usdc"
    target.write_bytes(b"unpatched")
    robot.symlink_to(target)
    manifest_file = root / "assets/asset_manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "robots": {
                    "piper_dual": {
                        "usd": rel,
                        "kinematics": "kinematics",
                        "calibration": "calibration",
                    }
                },
                "files": [{"path": rel, "sha256": "0" * 64}],
            }
        )
    )
    (tmp_path / "alias").symlink_to(root, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("R2S2R_ASSET_ROOT", "~/alias" if explicit else "alias")
    monkeypatch.setattr(sys, "argv", ["patch"] + (["~/alias/" + rel] if explicit else []))
    monkeypatch.setattr(patcher, "patch", lambda target: target.write_bytes(b"patched"))
    patcher.main()
    assert registry.asset_root() == root.resolve()
    assert (
        json.loads(manifest_file.read_text())["files"][0]["sha256"]
        == hashlib.sha256(b"patched").hexdigest()
    )


def test_registry():
    base = {f"Capture_RI_{i:03d}" for i in range(1, 28)}
    assert list_objects() in (sorted(base), sorted(base.union(OBJECT_OOD_SKUS)))
    item = get_object("Capture_RI_023")
    assert item.usd.is_file() and item.hull_m.shape[1] == 3 and item.default_pose.shape == (4, 4)
    assert get_scene().usd.is_file() and get_container().usd.is_file()
    robot = get_robot()
    assert (
        robot.usd.is_file()
        and set(robot.description()["arms"]) == {"left", "right"}
        and "cameras" in robot.camera_rig()
    )
    with pytest.raises(KeyError, match="Capture_RI_023"):  # the error lists the available names
        get_object("no_such_object")


# -- tasks and plans --


def test_task_registry_and_instruction():
    assert list_tasks() == [
        "pick_place_basket_eval_object_ood",
        "pick_place_basket_train",
        "pick_place_basket_train_appearance_ood",
        "pick_place_basket_train_rich_dr",
        "pick_place_basket_train_small",
        "pick_place_basket_train_without_physical_visual_randomization",
    ]
    cfg = get_task("pick_place_basket_train")()
    assert (cfg.sim.dt, cfg.decimation) == (0.005, 10)
    text = cfg.instruction(VARIANT)
    assert text["en"] == "Pick up the object and place it in the basket."
    assert text["zh"] == "抓起物体\uff0c放入收纳筐\u3002"
    with pytest.raises(KeyError, match="pick_place_basket_train"):
        get_task("no_such_task")


def test_task_entries_name_the_registered_classes():
    """`task_entry` reads the registrations from the source files, for callers outside Isaac Sim's
    Python. They must be the classes that importing the task configs registers."""
    import importlib

    for name in list_tasks():
        module, _, cls = task_entry(name).partition(":")
        assert getattr(importlib.import_module(module), cls) is get_task(name)


def test_environment_ood_downloads_verified_color_maps(tmp_path, monkeypatch):
    import io
    import zipfile

    from tools.collect import import_ood_textures as ood
    from tools.collect import import_rich_textures as rich

    assert set(ood.POLY_HAVEN) | set(ood.IMAGES) == set(ood.APPEARANCE_OOD_TEXTURES) | set(
        ood.APPEARANCE_OOD_BASKET_TEXTURES
    )
    data = b"base color"
    digest = hashlib.sha256(data).hexdigest()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("Wicker001_1K-JPG_Roughness.jpg", b"roughness")
        bundle.writestr("Wicker001_1K-JPG_Color.jpg", data)
    monkeypatch.setattr(ood, "POLY_HAVEN", {"table": (digest, 0.3)})
    monkeypatch.setattr(
        ood,
        "IMAGES",
        {
            "basket": ("https://ambientcg.com/view?id=Wicker001", digest, 0.7),
            "wood": ("https://3d.freegameui.net/en/materials/wood", digest, 0.7),
        },
    )
    monkeypatch.setattr(
        rich, "fetch_bytes", lambda url: archive.getvalue() if url.endswith(".zip") else data
    )
    ood.download_surfaces(tmp_path)
    for filename in ("table/albedo.jpg", "basket.jpg", "wood.png"):
        assert (tmp_path / filename).read_bytes() == data
    with pytest.raises(ValueError, match="SHA-256"):
        ood.verify_color("table", b"wrong", digest)


def test_environment_ood_mirror_copies_only_registered_images(tmp_path, monkeypatch):
    from PIL import Image
    from tools.collect import import_ood_textures as ood

    monkeypatch.setattr(ood, "APPEARANCE_OOD_TEXTURES", ("table",))
    monkeypatch.setattr(ood, "APPEARANCE_OOD_BASKET_TEXTURES", ())
    monkeypatch.setattr(ood, "APPEARANCE_OOD_WALLS", ())
    out = tmp_path / "out"
    out.mkdir()
    Image.new("RGB", (2, 1)).save(tmp_path / "table.png")
    entry = {"file": "table.png", "dimensions": [2, 1], "roughness": 0.6}
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"materials": {"table": entry, "extra": {}}}))
    catalog = {"materials": {}}
    assert ood.import_from_mirror(tmp_path, catalog, out) == [out / "table.png"]
    assert catalog == {"materials": {"table": entry}}
    entry["file"] = "../table.png"
    path.write_text(json.dumps({"materials": {"table": entry}}))
    with pytest.raises(ValueError, match="Unexpected file"):
        ood.import_from_mirror(tmp_path, catalog, out)


def test_environment_ood_mirror_preserves_catalog_order(tmp_path, monkeypatch):
    """The generated catalog is hashed as bytes when a layout is planned."""
    from PIL import Image
    from tools.collect import import_ood_textures as ood

    monkeypatch.setattr(ood, "APPEARANCE_OOD_TEXTURES", ("table",))
    monkeypatch.setattr(ood, "APPEARANCE_OOD_BASKET_TEXTURES", ("basket",))
    monkeypatch.setattr(ood, "APPEARANCE_OOD_WALLS", ("room",))
    out = tmp_path / "out"
    out.mkdir()
    materials = {"base": {"file": "base.png"}}
    catalog = {"materials": materials.copy()}
    # The non-mirror importer writes walls before tabletops and baskets.
    for name in ("wall_room_back", "wall_room_left", "table", "basket"):
        filename = f"{name}.png"
        Image.new("RGB", (2, 1)).save(tmp_path / filename)
        materials[name] = {"file": filename, "dimensions": [2, 1], "roughness": 0.6}
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"materials": materials}, indent=2) + "\n")
    ood.import_from_mirror(tmp_path, catalog, out)
    assert (json.dumps(catalog, indent=2) + "\n").encode() == path.read_bytes()
    del materials["wall_room_left"]
    path.write_text(json.dumps({"materials": materials}))
    with pytest.raises(ValueError, match="wall_room_left"):
        ood.import_from_mirror(tmp_path, catalog, out)


def test_appearance_ood_task_changes_only_the_look():
    """The appearance OOD evaluation task: training products, layouts and physics; table textures,
    basket textures, wall backgrounds and colored lights the collection never draws; the random look
    only."""
    from r2s2r.simulators.isaac.assets.scenes.workcell_sh.mdp.appearance import (
        RANDOM_RGB,
        sample_look,
    )
    from r2s2r.tasks.pick_place_basket.task_cfg import (
        APPEARANCE_OOD_BASKET_TEXTURES,
        APPEARANCE_OOD_TEXTURES,
        APPEARANCE_OOD_WALLS,
    )

    base = get_task("pick_place_basket_train")()
    cfg = get_task("pick_place_basket_train_appearance_ood")()
    assert tuple(cfg.skus) == tuple(base.skus)
    assert tuple(cfg.variation["visual_mode"]) == ("random",)
    assert not set(cfg.dr.look_textures) & set(base.dr.look_textures)
    assert tuple(cfg.dr.look_walls) == APPEARANCE_OOD_WALLS and tuple(base.dr.look_walls) == ()
    assert tuple(cfg.dr.look_basket_textures) == APPEARANCE_OOD_BASKET_TEXTURES
    assert (cfg.dr.basket_white_prob, cfg.dr.basket_texture_prob) == (0.0, 1.0)
    assert [colors for _, colors in cfg.dr.light_presets.values()] == [RANDOM_RGB]
    assert cfg.dr.object_zone == base.dr.object_zone and cfg.dr.basket_zone == base.dr.basket_zone
    assert cfg.events.mass is not None and cfg.events.contact is not None  # physics as trained
    for seed in range(50):
        sample_look(cfg.dr, seed)
        assert cfg.dr.texture in APPEARANCE_OOD_TEXTURES and cfg.dr.wall in APPEARANCE_OOD_WALLS
        assert cfg.dr.lighting == "random_rgb" and cfg.dr.decor_count == 0
        assert tuple(cfg.dr.appearance_parts) == ("texture", "light", "decor", "wall", "basket")


def test_basket_task_without_physical_visual_randomization():
    """The layout-only training task: products and splits of the training set, every visual and
    physics randomization term off, so mass, centre of mass and friction are those of the assets."""
    base = get_task("pick_place_basket_train")()
    cfg = get_task("pick_place_basket_train_without_physical_visual_randomization")()
    assert cfg.variation == {"sku": base.variation["sku"], "visual_mode": ("clean",)}
    assert cfg.to_dict()["dataset_split"] == "train"
    assert set(base.event_names()) - set(cfg.event_names()) == {
        "appearance",
        "camera",
        "sensor",
        "mass",
        "contact",
        "com",
        "basket_mass",
        "basket_contact",
    }
    assert "layout" in cfg.event_names()
    # The main task scales the friction each asset authored; restitution is an absolute range.
    for term, entity in (("contact", "target"), ("basket_contact", "basket")):
        params = getattr(base.events, term).params
        assert params["term"] == term and params["asset_cfg"].name == entity
        low, high = params["friction_scale"]
        assert 0 < low < 1 < high
        assert 0 <= params["restitution_range"][0] < params["restitution_range"][1] <= 1
    # The table's contact material is the scene's, bound once at build; both tasks keep it.
    for task in (base, cfg):
        assert "table_contact" in task.event_names()
        assert task.events.table_contact.mode == "prestartup"
        assert task.events.table_contact.params == {
            "static_friction": 0.9,
            "dynamic_friction": 0.8,
            "restitution": 0.0,
        }
    specs, _ = make_specs(
        get_task("pick_place_basket_train_without_physical_visual_randomization"), 44
    )
    assert {spec.variant["visual_mode"] for spec in specs} == {"clean"}


def test_basket_task_asset_pools():
    pools = {}
    for group, size, split in (
        ("train_small", 6, "train"),
        ("train", 22, "train"),
        ("eval_object_ood", 10, "test"),
    ):
        task = f"pick_place_basket_{group}"
        cfg = get_task(task)()
        pool = set(cfg.variation["sku"])
        assert len(pool) == size and cfg.objects["target"] in pool
        assert cfg.to_dict()["dataset_split"] == split
        specs, _ = make_specs(get_task(task), size, only={"visual_mode": ("clean",)})
        assert {spec.variant["sku"] for spec in specs} == pool
        assert all(spec.variant["visual_mode"] == "clean" for spec in specs)
        outside = sorted(set(list_objects()) - pool)[0]
        with pytest.raises(ValueError, match=outside):
            make_specs(get_task(task), 1, only={"sku": (outside,)})
        pools[group] = pool
    assert pools["train_small"] == {f"Capture_RI_{n:03d}" for n in (3, 6, 8, 9, 20, 23)}
    assert pools["eval_object_ood"] == set(OBJECT_OOD_SKUS)
    assert pools["eval_object_ood"].isdisjoint(pools["train"])
    assert pools["train_small"] < pools["train"]
    assert pools["train"] == {
        f"Capture_RI_{i:03d}" for i in range(1, 28) if i not in (7, 10, 13, 16, 22)
    }


def test_config_hash_tracks_configuration():
    cfg = get_task("pick_place_basket_train")()
    other = get_task("pick_place_basket_train")()
    assert config_hash(cfg) == config_hash(other)
    other.physics_hz = 400
    other.apply_timing()
    assert config_hash(cfg) != config_hash(other)

    alt_render = get_task("pick_place_basket_train")()
    alt_render.render_mode = "RealTimePathTracing"
    assert config_hash(cfg) != config_hash(alt_render)

    alt_spp = get_task("pick_place_basket_train")()
    alt_spp.render_pt_spp = 8
    assert config_hash(cfg) != config_hash(alt_spp)


def test_apply_render_settings_modes(monkeypatch):
    import sys
    import types

    from r2s2r.collect.pipeline.physics import _apply_render_settings

    recorded = {}

    class _Settings:
        def set(self, key, value):
            recorded[key] = value

    fake_carb = types.SimpleNamespace(
        settings=types.SimpleNamespace(get_settings=lambda: _Settings())
    )
    monkeypatch.setitem(sys.modules, "carb", fake_carb)

    cfg = get_task("pick_place_basket_train")()
    _apply_render_settings(cfg)
    assert recorded == {
        "/rtx/post/dlss/execMode": 0,
        "/rtx/rendermode": "PathTracing",
        "/rtx/pathtracing/maxBounces": 8,
        "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 8,
        "/rtx/pathtracing/spp": 4,
        "/rtx/pathtracing/totalSpp": 4,
        "/rtx/pathtracing/clampSpp": 4,
        "/rtx/pathtracing/optixDenoiser/enabled": True,
    }

    recorded.clear()
    cfg.render_mode = "RealTimePathTracing"
    _apply_render_settings(cfg)
    assert recorded == {
        "/rtx/post/dlss/execMode": 0,
        "/rtx/rendermode": "RealTimePathTracing",
        "/rtx/translucency/enabled": True,
        "/rtx/reflections/enabled": True,
        "/rtx/rtpt/maxBounces": 8,
        "/rtx/rtpt/maxSpecularAndTransmissionBounces": 8,
        "/rtx/translucency/maxRefractionBounces": 8,
    }

    cfg.render_mode = "UnknownRenderer"
    with pytest.raises(ValueError, match="unsupported render_mode"):
        _apply_render_settings(cfg)


def test_plan_is_deterministic_and_balanced():
    specs, digest = make_specs(get_task("pick_place_basket_train"), 440, seed=3)
    again, _ = make_specs(get_task("pick_place_basket_train"), 440, seed=3)
    assert specs == again and len({spec.episode_id for spec in specs}) == 440
    assert len({spec.seed for spec in specs}) == 440 and all(
        spec.config_hash == digest for spec in specs
    )
    counts = {}
    for spec in specs:  # 440: every combination (22 products x 2 visual modes) 10 times
        counts[json.dumps(spec.variant, sort_keys=True)] = (
            counts.get(json.dumps(spec.variant, sort_keys=True), 0) + 1
        )
    assert len(counts) == 44 and set(counts.values()) == {10}
    assert make_specs(get_task("pick_place_basket_train"), 5, seed=4)[0] != specs[:5]
    restricted, _ = make_specs(
        get_task("pick_place_basket_train"),
        10,
        only={"sku": ("Capture_RI_023",), "visual_mode": ("clean",)},
    )
    assert {(spec.variant["sku"], spec.variant["visual_mode"]) for spec in restricted} == {
        ("Capture_RI_023", "clean")
    }
    with pytest.raises(ValueError):
        variant_grid({"arm": ("auto",)}, {"arm": ("middle",)})


def test_episode_spec_roundtrip():
    spec = EpisodeSpec(
        "ep_000001", "pick_place_basket_train", 42, VARIANT, attempt=2, config_hash="abc"
    )
    assert EpisodeSpec.from_json(spec.to_json()) == spec


# -- layouts --


def _layout(seed=7, attempt=0, sku="Capture_RI_023", dr=None):
    dr = dr or RandomizationCfg()
    dr.seed, dr.attempt = seed, attempt
    return sample_layout(dr, sku, get_container(), get_scene(), head_camera())


def test_station_frame_is_centred_between_the_arm_bases():
    origin, x_axis, y_axis, _, frame_bases = station_frame()
    bases = {side: arm.base_pose[:2, 3] for side, arm in load_robot_info().arms.items()}
    assert all(np.allclose(frame_bases[side], bases[side]) for side in bases)
    assert np.allclose((bases["left"] - origin) @ y_axis, 0, atol=1e-9) and np.allclose(
        (bases["right"] - origin) @ y_axis, 0, atol=1e-9
    )
    assert (
        -0.32 < (bases["left"] - origin) @ x_axis < -0.28
        and 0.28 < (bases["right"] - origin) @ x_axis < 0.32
    )
    assert y_axis[1] > 0.99  # y points into the table (world +y)


@pytest.mark.parametrize("sku", ["Capture_RI_023", "Capture_RI_008", "Capture_RI_027"])
def test_layout_is_deterministic_and_in_range(sku):
    dr = RandomizationCfg()
    zone, basket = dr.object_zone, dr.basket_zone
    for seed in range(20):
        position, item_rot, basket_xyz, basket_yaw, record = _layout(seed=seed, sku=sku)
        assert record == _layout(seed=seed, sku=sku)[4]
        (x, y), station_yaw = record["station_xy_m"], record["station_yaw_deg"]
        assert zone["x_m"][0] <= x <= zone["x_m"][1] and zone["y_m"][0] <= y <= zone["y_m"][1]
        assert zone["yaw_deg"][0] <= station_yaw <= zone["yaw_deg"][1]
        (bx, by), basket_station_yaw = (
            record["basket_station_xy_m"],
            record["basket_station_yaw_deg"],
        )
        assert (
            basket["x_m"][0] <= bx <= basket["x_m"][1]
            and basket["y_m"][0] <= by <= basket["y_m"][1]
        )
        assert basket["yaw_deg"][0] <= basket_station_yaw <= basket["yaw_deg"][1]
        assert item_rot.shape == (3, 3) and np.isclose(np.linalg.det(item_rot), 1.0, atol=1e-6)
        hull_world = get_object(sku).hull_m @ item_rot.T + position
        gap = footprint_gap(
            object_outline(hull_world), basket_outline(get_container(), basket_xyz[:2], basket_yaw)
        )
        assert gap >= dr.min_gap_m and np.isclose(gap, record["gap_m"])
        assert any(
            dr.object_base_dist_m[0]
            <= record["object_base_dist_m"][side]
            <= dr.object_base_dist_m[1]
            and dr.basket_base_dist_m[0]
            <= record["basket_base_dist_m"][side]
            <= dr.basket_base_dist_m[1]
            for side in ("left", "right")
        )
    assert (
        _layout(attempt=1)[4]["xy_m"] != _layout()[4]["xy_m"]
        and _layout(seed=8)[4]["xy_m"] != _layout()[4]["xy_m"]
    )


def test_rest_face_is_drawn_per_seed_from_the_products_own_faces():
    seen = set()
    for seed in range(40):  # boxes: all four rest faces occur; a layout retry keeps the face
        _, item_rot, _, _, record = _layout(seed=seed, sku="Capture_RI_023")
        assert (
            record["rest_face"]
            == _layout(seed=seed, attempt=3, sku="Capture_RI_023")[4]["rest_face"]
        )
        assert np.isclose(abs(item_rot[2, 2]), 1.0) == (
            record["rest_face"] in ("upright", "alt")
        )  # side_a and side_b lie on their side
        seen.add(record["rest_face"])
    assert seen == set(rest_faces("Capture_RI_023")) == {"upright", "side_a", "side_b", "alt"}
    seen = set()
    for seed in range(10):
        _, rotation, _, _, record = _layout(seed=seed, sku="Capture_RI_024")
        face = record["rest_face"]
        assert np.isclose(rotation[2, 2], {"upright": 1, "flipped": -1}[face])
        assert face == _layout(seed=seed, attempt=1, sku="Capture_RI_024")[4]["rest_face"]
        seen.add(face)
    assert seen == {"upright", "flipped"}
    cfg = get_task("pick_place_basket_train")()
    spec = EpisodeSpec(
        "ep_000000",
        "pick_place_basket_train",
        seed,
        {"sku": "Capture_RI_024", "visual_mode": "clean"},
    )
    for face in ("upright", "flipped"):
        cfg.configure_episode(
            EpisodeSpec(spec.episode_id, spec.task, seed, {**spec.variant, "rest_face": face}),
            "render",
        )
        assert (
            sample_layout(cfg.dr, spec.variant["sku"], get_container(), get_scene(), head_camera())[
                4
            ]["rest_face"]
            == face
        )
    cfg.configure_episode(spec, "physics")
    assert cfg.dr.replay_rest_face is None
    for sku in ("Capture_RI_008", "Capture_RI_027"):
        assert {_layout(seed=seed, sku=sku)[4]["rest_face"] for seed in range(10)} == {"upright"}


# -- kinematics --


@pytest.mark.parametrize("side", ["left", "right"])
def test_fk_matches_scene_and_ik_roundtrip(side):
    robot = load_robot_info()
    arm = robot.arms[side]
    kinematics = ArmKinematics(arm)
    recorded = json.loads((arm.urdf.parent / "robot.json").read_text())["arms"][side][
        "usd_link_poses_in_base"
    ]
    for link in ("link3", "link6", "gripper_base"):
        expected = arm.base_pose @ np.asarray(recorded[link])
        assert np.allclose(kinematics.link_pose(np.zeros(6), link), expected, atol=2e-3), link
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.uniform(kinematics.lower, kinematics.upper)
        pose = kinematics.tcp_pose(q)
        solved = kinematics.solve(pose, q + rng.normal(0, 0.1, 6))
        reached = kinematics.tcp_pose(solved)
        assert np.linalg.norm(reached[:3, 3] - pose[:3, 3]) < 1e-3
        assert Rotation.from_matrix(reached[:3, :3].T @ pose[:3, :3]).magnitude() < 1e-2
        assert np.all(solved >= arm.joint_limits[:, 0]) and np.all(solved <= arm.joint_limits[:, 1])
    far = make_pose(arm.base_pose[:3, 3] + [0.0, 2.0, 0.3], grasp_frame([0, 0, -1], [1, 0, 0]))
    with pytest.raises(IKError):
        kinematics.solve(far, np.zeros(6))


# -- expert interface (fake environment) --


def _fake_context(seed=7, attempt=0, **variant):
    position, item_rot, basket_xyz, basket_yaw, _ = _layout(seed=seed, attempt=attempt)
    spec = EpisodeSpec(
        "fake", "pick_place_basket_train", seed, dict(VARIANT, **variant), attempt=attempt
    )
    return FakeContext(spec, make_pose(position, item_rot), yaw_pose(basket_xyz, basket_yaw))


def _run_like_collector(seed, **variant):
    """Like the collector: an expert that has not moved yet may declare a layout infeasible, and
    the next layout is tried. Returns the finished fake context."""
    expert = load_entry(get_task("pick_place_basket_train")().expert)
    for attempt in range(20):
        ctx = _fake_context(seed=seed, attempt=attempt, **variant)
        try:
            expert(ctx)
            return ctx
        except LayoutInfeasible:
            assert not ctx.actions  # an infeasible layout executed no row
    raise AssertionError("all 20 layouts were declared infeasible")


def test_fake_context_satisfies_protocol():
    assert isinstance(_fake_context(), ExpertContext)


@pytest.mark.parametrize("seed", [7, 11])
def test_pick_place_expert_on_fake_context(seed):
    ctx = _run_like_collector(seed)
    assert ctx.success().success
    phases = [
        phase
        for index, phase in enumerate(ctx.phases)
        if index == 0 or phase != ctx.phases[index - 1]
    ]
    assert phases == [
        "pregrasp",
        "approach",
        "close",
        "lift",
        "lift_hold",
        "transfer",
        "lower",
        "release",
        "retreat",
        "home",
    ]
    actions, robot = np.asarray(ctx.actions), ctx.robot
    arm = max(
        ("left", "right"), key=lambda side: np.ptp(actions[:, robot.arm_slice(side)], axis=0).max()
    )  # the arm the expert chose
    other = robot.arm_slice("right" if arm == "left" else "left")
    assert np.allclose(actions[:, other], actions[0, other])  # the other arm does not move
    assert (
        np.abs(np.diff(actions[:, robot.arm_slice(arm)], axis=0)).max() < 0.12
    )  # bounded joint change per row


def test_reactive_adapter_equals_active_loop():
    actions = np.tile(load_robot_info().home_qpos, (12, 1)).astype(
        np.float32
    )  # the adapter uses float32 inside
    actions[:, 0] = np.linspace(0, 0.3, 12)
    active, wrapped = _fake_context(), _fake_context()
    for action in actions:
        active.step(action, "replay")
    reactive(OpenLoopPolicy(actions))(wrapped)
    assert np.array_equal(active.actions, wrapped.actions) and active.phases == wrapped.phases
    with pytest.raises(ValueError):
        load_entry("not_an_entry")


def test_expert_declares_cameras():
    """An expert declares with needs_cameras that it reads images; the reactive adapter carries a
    policy's declaration over to the function it wraps."""
    import dummy_experts

    assert not wants_cameras(
        load_entry(get_task("pick_place_basket_train")().expert)
    )  # the baseline expert reads no images
    assert not wants_cameras(dummy_experts.wave) and wants_cameras(dummy_experts.look)

    class Seeing(OpenLoopPolicy):
        needs_cameras = True

    assert wants_cameras(reactive(Seeing([]))) and not wants_cameras(reactive(OpenLoopPolicy([])))
    with pytest.raises(CamerasUnavailable):
        _fake_context().images()


def test_expert_entry_loads_without_simulator():
    """The collector loads an expert and asks whether it needs cameras before it starts the
    simulator, so an expert module must not import the simulator."""
    import subprocess
    import sys

    entry = get_task("pick_place_basket_train")().expert
    code = (
        f"import sys; from r2s2r.collect.experts.context import load_entry, wants_cameras; wants_cameras(load_entry({entry!r})); "
        "bad = sorted(name for name in sys.modules if name.split('.')[0] in ('isaaclab', 'isaacsim', 'omni', 'pxr', 'carb')); "
        "assert not bad, bad"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[3],
    )
    assert done.returncode == 0, done.stderr[-2000:]


# -- datasets --


def test_background_video_writer_matches_inline(tmp_path):
    """Image perturbation and encoding in the worker thread give the same video file and image
    statistics as doing them frame by frame in the caller's thread."""
    from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp import transform_rgb

    rng = np.random.default_rng(7)
    frames = [rng.integers(0, 256, schema.IMAGE_SHAPE, dtype=np.uint8) for _ in range(24)]
    profile = {
        "seed": 11,
        "stream": 1,
        "ev": 0.2,
        "gain_rgb": [1.02, 0.98, 1.01],
        "noise_dn": 1.25,
        "blur_sigma_px": 0.5,
        "jpeg_quality": 90,
    }
    inline = VideoWriter(tmp_path / "inline.mp4", fps=20)
    for index, frame in enumerate(frames):
        inline.append(transform_rgb(frame, profile, index))
    expected = inline.close()

    # A queue of only 2 frames: the caller queues faster than the thread works and must wait, but
    # no frame may be dropped or reordered
    background = BackgroundVideoWriter(
        tmp_path / "background.mp4",
        fps=20,
        queue_size=2,
        transform=lambda rgb, frame: transform_rgb(rgb, profile, frame),
    )
    for frame in frames:
        background.append(frame)
    actual = background.close()
    assert background.frames == len(frames)
    assert (tmp_path / "background.mp4").read_bytes() == (tmp_path / "inline.mp4").read_bytes()
    assert all(np.array_equal(actual[key], expected[key]) for key in expected)

    plain = BackgroundVideoWriter(tmp_path / "plain.mp4", fps=20)  # no transform: written as is
    for frame in frames[:5]:
        plain.append(frame)
    plain.close()
    assert count_video_frames(tmp_path / "plain.mp4") == 5
    with pytest.raises(RuntimeError):
        plain.append(frames[0])


# -- equivalence after the move --


def test_layout_covers_all_products():
    """Every registered product gets a stable layout, reproducible with the same seed; tall round
    bottles and cans stay upright."""
    from r2s2r.tasks.pick_place_basket.tall_round import is_tall_round

    for idx, sku in enumerate(list_objects()):
        obj = get_object(sku)
        pos1, rot1, bxyz1, byaw1, rec1 = _layout(seed=6900 + idx, sku=sku)
        pos2, rot2, bxyz2, byaw2, rec2 = _layout(seed=6900 + idx, sku=sku)
        assert np.allclose(pos1, pos2) and np.allclose(rot1, rot2) and rec1 == rec2
        assert np.allclose(bxyz1, bxyz2) and np.isclose(byaw1, byaw2)
        if is_tall_round(obj.bounds_m):
            assert float(rot1[2, 2]) > 0.99, f"{sku} tall-round bottle must stay upright"


# -- rigid perturbation of camera groups --


def test_rigid_group_poses_keep_rig_rigid():
    """After moving a group: the camera pose equals C @ delta; the poses of the group's prims
    relative to the camera stay; with delta the identity nothing moves."""
    from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp.camera import rigid_group_poses

    rng = np.random.default_rng(3)

    def random_pose(scale):
        return make_pose(
            rng.normal(0, scale, 3), Rotation.from_rotvec(rng.normal(0, 1.0, 3)).as_matrix()
        )

    for _ in range(20):
        mount, housing = (
            random_pose(0.5),
            random_pose(0.5),
        )  # base poses of two group prims in their parent
        camera_in_mount = random_pose(0.05)  # the camera hangs under the first prim
        camera = mount @ camera_in_mount  # C
        delta = make_pose(
            rng.uniform(-0.005, 0.005, 3),
            Rotation.from_euler("xyz", rng.uniform(-1, 1, 3), degrees=True).as_matrix(),
        )
        moved_mount, moved_housing = rigid_group_poses(camera, delta, [mount, housing])
        moved_camera = moved_mount @ camera_in_mount
        assert np.allclose(moved_camera, camera @ delta, atol=1e-12)
        assert np.allclose(
            np.linalg.inv(moved_camera) @ moved_housing, np.linalg.inv(camera) @ housing, atol=1e-12
        )
        same = rigid_group_poses(camera, np.eye(4), [mount, housing])
        assert np.allclose(same[0], mount, atol=1e-12) and np.allclose(same[1], housing, atol=1e-12)


def test_camera_rig_table_matches_calibration():
    from r2s2r.simulators.isaac.assets.robots.piper_dual.robot_cfg import (
        CAMERA_NEAR_CLIP_M,
        CAMERA_PRIMS,
        CAMERA_RIGS,
        HEAD_CAMERA,
    )

    rig = get_robot().camera_rig()["cameras"]
    assert set(CAMERA_RIGS) == set(rig) == set(CAMERA_PRIMS)
    assert HEAD_CAMERA == "top" and [
        name for name, entry in CAMERA_RIGS.items() if entry["role"] == "head"
    ] == ["top"]
    assert set(schema.CAMERAS) == set(
        CAMERA_RIGS
    )  # the dataset's three images are the robot's three cameras
    for name, entry in CAMERA_RIGS.items():
        assert entry["role"] in ("head", "wrist")
        assert (
            "/World/" + entry["frame"] == rig[name]["profiles"]["vga"]["prim_path"]
        )  # the calibration file holds the upstream model's paths
        assert (
            len({path.rsplit("/", 1)[0] if "/" in path else "" for path in entry["move"]}) == 1
        )  # the same parent prim
        assert any(entry["frame"].startswith(path + "/") for path in entry["move"])
    assert CAMERA_NEAR_CLIP_M == 0.02


# -- scene look and colliders --


def test_workcell_scene_has_lab_look_and_wall_colliders():
    """The left partition is white, the table has the lab wood grain, the backdrop is black; table,
    left partition and backdrop have colliders. The old collection code did this at run time; here it
    is fixed in the assets."""
    from pxr import Usd, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(get_scene().usd))

    def surface(path):
        material = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()[0]
        return material.GetPath().name, material.ComputeSurfaceSource()[0]

    name, shader = surface("/World/LeftWall")
    assert name == "WhitePartition"
    assert np.allclose(shader.GetInput("diffuseColor").Get(), (0.85, 0.83, 0.80), atol=1e-6)
    assert surface("/World/TableSurface")[0] == "TABLE_M_2"
    assert max(surface("/World/Backdrop")[1].GetInput("diffuseColor").Get()) < 0.01
    for path in ("/World/Table", "/World/LeftWall", "/World/Backdrop"):
        prim = stage.GetPrimAtPath(path)
        assert prim.HasAPI(UsdPhysics.CollisionAPI) and not prim.HasAPI(UsdPhysics.RigidBodyAPI), (
            path
        )
        assert prim.GetAttribute("physics:collisionEnabled").Get() is True, path


def test_registered_wall_and_basket_numbers_match_the_usd_files():
    """The registered positions of the left partition and backdrop and the basket outline match the
    USD files (layouts and the experts' collision checks use these numbers)."""
    from pxr import Usd, UsdGeom

    def bounds(usd, path):
        stage = Usd.Stage.Open(str(usd))  # keep the reference, or the prims become invalid at once
        purposes = [
            UsdGeom.Tokens.default_,
            UsdGeom.Tokens.render,
            UsdGeom.Tokens.proxy,
            UsdGeom.Tokens.guide,
        ]  # collision boxes are guides
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes)
        box = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        return np.array(box.GetMin()), np.array(box.GetMax())

    scene, basket = get_scene(), get_container()
    assert (
        abs(bounds(scene.usd, "/World/LeftWall")[1][0] - scene.left_wall_x_m) < 1e-3
    )  # the partition face towards the table
    assert (
        abs(bounds(scene.usd, "/World/Backdrop")[0][1] - scene.backdrop_y_m) < 1e-3
    )  # the backdrop face towards the table
    low, high = bounds(basket.usd, "/Bin/Visual")
    assert np.allclose(high[:2], basket.outer_half_extent_m, atol=1e-4) and np.allclose(
        low[:2], -basket.outer_half_extent_m, atol=1e-4
    )
    assert abs(high[2] - basket.rim_height_m) < 1e-4
    inner_wall = bounds(basket.usd, "/Bin/Colliders/WallXp")[0][0]
    assert abs(inner_wall - basket.inner_half_extent_m[0]) < 1e-4
    assert np.all(
        basket.inner_half_extent_m + basket.wall_thickness_m >= basket.outer_half_extent_m
    )  # the planning outer wall is not smaller than the visual outline


def test_robot_has_gripper_task_layer():
    """The three task-layer gripper changes are in the robot file: the palm collider is a convex
    decomposition, the fingers have the contact material, the main gripper joints have a 20 N max force.

    A re-import of the reference USD can silently drop these settings and weaken grasps:
    a palm hull fills the concave palm, so objects a few millimetres away count as contact; fingers
    with the default friction 0.5 slip more; each finger grips with only about 5 N.
    If this fails, run tools/collect/patch_workcell_gripper.py.
    """
    from pxr import Usd, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(get_robot().usd))
    material = stage.GetPrimAtPath("/Robot/PickbinTaskMaterials/FingerContact")
    assert material.IsValid(), (
        "the robot file has no finger contact material /Robot/PickbinTaskMaterials/FingerContact"
    )
    friction = UsdPhysics.MaterialAPI(material)
    values = (
        friction.GetStaticFrictionAttr().Get(),
        friction.GetDynamicFrictionAttr().Get(),
        friction.GetRestitutionAttr().Get(),
    )
    assert np.allclose(values, (0.7, 0.55, 0.05), atol=1e-6), values
    for robot in ("/Robot/LeftRobot", "/Robot/RightRobot"):
        palm = stage.GetPrimAtPath(robot + "/gripper_base/collisions/source_stl")
        assert palm.GetAttribute("physics:approximation").Get() == "convexDecomposition", robot
        assert palm.GetAttribute("physxConvexDecompositionCollision:maxConvexHulls").Get() == 64, (
            robot
        )
        for finger in ("gripper_link1", "gripper_link2"):
            colliders = [
                prim
                for prim in Usd.PrimRange(stage.GetPrimAtPath(f"{robot}/{finger}"))
                if prim.HasAPI(UsdPhysics.CollisionAPI)
            ]
            assert colliders, f"{robot}/{finger} has no collider"
            for collider in colliders:
                bound = (
                    UsdShade.MaterialBindingAPI(collider)
                    .GetDirectBinding("physics")
                    .GetMaterialPath()
                )
                assert str(bound) == str(material.GetPath()), (str(collider.GetPath()), str(bound))
        drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(robot + "/joints/gripper_joint1"), "linear")
        assert drive.GetMaxForceAttr().Get() == 20.0, robot


# -- assets after splitting robot and scene --


def test_robot_and_scene_files_are_independent():
    """The robot file and the scene file do not reference each other: no sublayers, no external
    references and no relationships into the other's prims."""
    from pxr import Sdf
    from tools.collect.split_workcell import dangling_targets

    for path in (get_robot().usd, get_scene().usd):
        layer = Sdf.Layer.FindOrOpen(str(path))
        assert not layer.GetCompositionAssetDependencies(), path.name
        assert dangling_targets(layer) == [], path.name


def test_mount_file_matches_record():
    """The mount file matches mounts.json: the recorded mounting pose on the robot root and all
    collision-free pairs. If not, rerun tools/collect/build_mount.py."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from r2s2r.simulators.isaac.assets.registry import ROBOT_PRIM

    scene, robot = get_scene(), get_robot()
    mount = scene.mount(robot.name)
    assert np.array_equal(
        mount.T_scene_robot, np.eye(4)
    )  # the current pair: robot frame = scene frame
    stage = Usd.Stage.Open(str(mount.usd))
    robot_root = f"/World/{ROBOT_PRIM}"
    transform = np.array(
        UsdGeom.Xformable(stage.GetPrimAtPath(robot_root)).GetLocalTransformation()
    ).T
    assert np.allclose(transform, mount.T_scene_robot, atol=1e-12)
    pairs = set()
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI) and not path.startswith(robot_root + "/"):
            for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets():
                assert (
                    str(target).startswith(robot_root + "/")
                    and stage.GetPrimAtPath(target).IsValid()
                ), str(target)
                pairs.add((path[len("/World/") :], str(target)[len(robot_root) + 1 :]))
    assert pairs == set(mount.no_collision)
    # Prims of both scene and robot are there: table top, left arm base, head camera
    for path in (
        "/World/Table",
        f"{robot_root}/LeftRobot/base_link",
        f"{robot_root}/top_Mount/OpticalFrame/Camera_640x480",
    ):
        assert stage.GetPrimAtPath(path).IsValid(), path
    # The root poses of both arms in robot.json match the robot file
    robot_stage = Usd.Stage.Open(str(robot.usd))
    for side, arm in robot.description()["arms"].items():
        prim = robot_stage.GetPrimAtPath(f"/{ROBOT_PRIM}/{arm['prim']}/world")
        pose = np.array(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        ).T
        assert np.allclose(pose[:3, 3], arm["root_pose"][:3], atol=1e-9), side
        assert np.allclose(
            pose[:3, :3], Rotation.from_quat(arm["root_pose"][3:]).as_matrix(), atol=1e-6
        ), side


def test_mount_moves_robot_data_into_scene_frame():
    """With a mounting pose other than the identity, base poses and camera extrinsics move to the
    scene frame; with the identity they come back unchanged."""
    from pathlib import Path

    from r2s2r.simulators.isaac.assets.registry import Mount

    identity = get_scene().mount()
    camera = get_robot().camera_rig()["cameras"]["top"]
    base = np.asarray(get_robot().description()["arms"]["left"]["base_pose"])
    assert identity.camera_in_scene(camera) is camera and np.array_equal(
        identity.to_scene(base), base
    )
    assert np.array_equal(load_robot_info().arms["left"].base_pose, base)

    shift = make_pose([0.10, -0.05, 0.02], Rotation.from_euler("z", 15, degrees=True).as_matrix())
    moved = Mount("scene", "robot", Path("unused.usda"), shift, ())
    assert np.allclose(moved.to_scene(base), shift @ base, atol=1e-12)
    in_scene = moved.camera_in_scene(camera)
    assert np.allclose(
        in_scene["T_world_optical"], shift @ np.asarray(camera["T_world_optical"]), atol=1e-12
    )
    assert np.allclose(
        np.asarray(in_scene["T_world_optical"]) @ np.asarray(in_scene["T_optical_world"]),
        np.eye(4),
        atol=1e-9,
    )
    pose7 = get_robot().description()["arms"]["left"]["root_pose"]
    moved7 = moved.pose7_to_scene(pose7)
    expected = shift @ make_pose(pose7[:3], Rotation.from_quat(pose7[3:]).as_matrix())
    assert np.allclose(moved7[:3], expected[:3, 3], atol=1e-12)
    assert np.allclose(Rotation.from_quat(moved7[3:]).as_matrix(), expected[:3, :3], atol=1e-9)
    assert identity.pose7_to_scene(pose7) == tuple(pose7)


def test_appearance_ranges_are_consistent():
    """The default scene-appearance randomization is consistent: every texture is in the manifest
    and its image exists; every lighting in the weights has a preset; no more props than slots."""
    from r2s2r.simulators.isaac.assets.scenes.workcell_sh.mdp.appearance import (
        DECOR_SLOT_HALF_WIDTH_M,
        sample_look,
        texture_catalog,
    )

    dr, catalog = RandomizationCfg(), texture_catalog()
    for name in dr.look_textures:
        assert name in catalog and (get_scene().table_textures / catalog[name]["file"]).is_file(), (
            name
        )
    assert set(dr.look_lighting_weights) <= set(dr.light_presets)
    for gains, kelvin in dr.light_presets.values():
        assert len(gains) == 4 and len(kelvin) == 3
    assert len(dr.look_decor_count_weights) - 1 <= len(dr.decor_slots_x_m)
    assert dr.decor_x_jitter_m <= DECOR_SLOT_HALF_WIDTH_M
    assert set(dr.decor_shapes) <= {"tin", "case", "notepad"}
    # The same seed draws the same look; every drawn value is in the configured set
    seen = set()
    for seed in range(200):
        first, again = RandomizationCfg(), RandomizationCfg()
        sample_look(first, seed)
        sample_look(again, seed)
        look = (first.texture, first.lighting, first.decor_count, first.appearance_parts)
        assert look == (again.texture, again.lighting, again.decor_count, again.appearance_parts)
        assert first.texture in dr.look_textures and first.lighting in dr.light_presets
        assert 0 <= first.decor_count < len(dr.look_decor_count_weights)
        if "strong_light" in first.appearance_parts:
            assert first.lighting == "neutral" and "surface" in first.appearance_parts
        seen.add("strong_light" in first.appearance_parts)
    assert seen == {True, False}  # default weights: only "neither" and "both"


def test_strong_look_weights():
    """The four strong-look cases are drawn by weight; entries with strong lighting fix the lighting
    preset and draw the rest as usual; with the default weights the draws equal the old "20% both"
    rule."""
    from collections import Counter

    from r2s2r.simulators.isaac.assets.scenes.workcell_sh.mdp.appearance import sample_look
    from r2s2r.simulators.isaac.common.mdp.events.base import seed_for

    def old_rule(dr, seed):  # how it was written before the weights
        rng = random.Random(seed_for(seed, "look"))
        texture = rng.choice(dr.look_textures)
        weights = dr.look_decor_count_weights
        count = rng.choices(range(len(weights)), weights=weights)[0]
        if rng.random() < 0.2:
            return (
                texture,
                "neutral",
                count,
                ("texture", "light", "decor", "strong_light", "surface"),
            )
        lights = dr.look_lighting_weights
        return (
            texture,
            rng.choices(list(lights), weights=list(lights.values()))[0],
            count,
            ("texture", "light", "decor"),
        )

    dr = RandomizationCfg()
    for seed in range(20000):
        sample_look(dr, seed)
        assert (dr.texture, dr.lighting, dr.decor_count, dr.appearance_parts) == old_rule(
            dr, seed
        ), seed

    counts, lightings = Counter(), {False: set(), True: set()}
    dr.look_strong_weights = {"none": 40, "light": 25, "surface": 25, "both": 10}
    dr.look_strong_lighting = "warm_left"
    for seed in range(4000):
        sample_look(dr, seed)
        extra = tuple(part for part in dr.appearance_parts if part in ("strong_light", "surface"))
        assert dr.appearance_parts[:3] == ("texture", "light", "decor")
        counts[extra] += 1
        lightings["strong_light" in extra].add(dr.lighting)
    for extra, share in (
        ((), 0.40),
        (("strong_light",), 0.25),
        (("surface",), 0.25),
        (("strong_light", "surface"), 0.10),
    ):
        assert abs(counts[extra] / 4000 - share) < 0.03, (extra, counts[extra])
    assert lightings[True] == {"warm_left"} and lightings[False] == set(dr.look_lighting_weights)

    dr.look_strong_weights = {"none": 1}  # strong look off: missing keys count as 0
    for seed in range(300):
        sample_look(dr, seed)
        assert dr.appearance_parts == ("texture", "light", "decor")
    for bad in ({"both": 1, "everything": 1}, {"none": 0}):
        dr.look_strong_weights = bad
        with pytest.raises(ValueError):
            sample_look(dr, 0)
    dr.look_strong_weights = {"light": 1}
    for bad in ("original", "no_such_preset"):
        dr.look_strong_lighting = bad
        with pytest.raises(ValueError):
            sample_look(dr, 0)
