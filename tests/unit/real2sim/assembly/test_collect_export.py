"""Tests for Stage-1 to Stage-2 split robot/scene/object collect export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from r2s2r.cli.__main__ import main as cli_main
from r2s2r.contracts.collect_assets import AssetManifestFile
from r2s2r.real2sim.assembly import collect_export, primitives, station_layer, world
from r2s2r.real2sim.importers import object_asset, robot_description, station_rig
from r2s2r.simulators.isaac.assets import registry

pytestmark = pytest.mark.fast

REPO_ROOT = Path(__file__).resolve().parents[4]
PIPER_SIMULATION = REPO_ROOT / "stations/piper_dual/simulation.json"


def _quat_xyzw_to_rotmat(quat) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        float,
    )


def _write_station(world_parts, folder: Path, *, extra_sim: dict | None = None) -> Path:
    cal_path = folder / "calibration.json"
    cal_path.write_text(
        json.dumps(world_parts.calibration_record(station_rig.sha256_file(world_parts.ARM_URDF))),
        encoding="utf-8",
    )
    urdfs = dict.fromkeys(("left", "right"), world_parts.ARM_URDF)
    rig = station_rig.load_calibration(cal_path, urdfs)
    simulation = json.loads(json.dumps(world_parts.SIMULATION))
    simulation["robot"]["gripper"]["tcp_point_m"] = [0.0, 0.0, 0.138]
    simulation["robot"]["gripper"]["max_opening_m"] = 0.1
    simulation["robot"]["gripper"]["palm_link"] = "hand_link"
    simulation["robot"]["gripper"]["palm_decomposition"] = {"max_convex_hulls": 64}
    simulation["robot"]["gripper"]["finger_contact"] = {
        "static_friction": 0.7,
        "dynamic_friction": 0.55,
        "restitution": 0.05,
    }
    simulation["table"] = {
        "frame": "bases",
        "corners_m": [[-0.54, -0.15], [0.59, -0.15], [0.59, 1.116], [-0.54, 1.116]],
    }
    simulation["collect"] = {
        "origin_in_bases_m": [0.0, 0.52],
        "robot_name": "test_dual",
        "scene_name": "test_workcell",
        "arm_prims": {"left": "LeftRobot", "right": "RightRobot"},
        "camera_names": {"front": "top", "left": "left_wrist", "right": "right_wrist"},
        "wrist_camera_mount_link": "hand_link",
    }
    if extra_sim:
        simulation.update(extra_sim)

    station_dir = folder / "station"
    station_dir.mkdir(parents=True, exist_ok=True)
    fake_robot_usd = station_dir / "robot.usda"
    fake_robot_usd.write_text("#usda 1.0\n", encoding="utf-8")
    tex_path = station_dir / "table.png"
    tex_path.write_bytes(b"fake-png-bytes")
    record = station_layer.describe(
        rig,
        simulation,
        urdfs,
        dict.fromkeys(("left", "right"), fake_robot_usd),
        station_dir,
        table_texture="./table.png",
    )
    station_json = station_dir / "station.json"
    station_json.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return station_json


def _write_task_and_poses(folder: Path) -> tuple[Path, Path]:
    obj_dir = folder / "assets_src/soap_box"
    obj_usd = obj_dir / "model.usda"
    obj_dir.mkdir(parents=True, exist_ok=True)
    obj_usd.write_text("#usda 1.0\n", encoding="utf-8")
    physics_obj = {
        "mass_kg": 0.11,
        "static_friction": 0.6,
        "dynamic_friction": 0.5,
        "restitution": 0.0,
        "source": dict.fromkeys(object_asset.PHYSICS_KEYS, "vlm_prior"),
        "in_asset": {"rigid_body": False, "colliders": 0},
    }
    object_asset.write_record(
        obj_dir,
        "Soap_Box",
        obj_usd,
        primitives.box_hull([0.10, 0.04, 0.06]),
        physics_obj,
        "external",
        180.0,
        [obj_usd],
        role="object",
        labels={"zh": "皂盒", "en": "soap box"},
    )

    bin_dir = folder / "assets_src/basket"
    bin_usd = bin_dir / "shallow.usda"
    bin_dir.mkdir(parents=True, exist_ok=True)
    bin_usd.write_text("#usda 1.0\n", encoding="utf-8")
    physics_bin = {
        "mass_kg": 0.25,
        "static_friction": 0.5,
        "dynamic_friction": 0.4,
        "restitution": 0.05,
        "source": dict.fromkeys(object_asset.PHYSICS_KEYS, "measured"),
        "in_asset": {"rigid_body": False, "colliders": 0},
    }
    object_asset.write_record(
        bin_dir,
        "basket_shallow",
        bin_usd,
        primitives.box_hull([0.26, 0.18, 0.095]),
        physics_bin,
        "external",
        180.0,
        [bin_usd],
        role="container",
        collider_mode="convexDecomposition",
        container={
            "inner_half_extent_m": [0.1193, 0.0793],
            "rim_height_m": 0.095,
            "floor_top_m": 0.0024,
        },
    )

    task_path = folder / "task.json"
    task_path.write_text(
        json.dumps(
            {
                "spec": world.TASK_SPEC,
                "objects": {
                    "Soap_Box": {"asset": "assets_src/soap_box"},
                    "basket_shallow": {"asset": "assets_src/basket"},
                },
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    poses_path = folder / "poses.json"
    poses_path.write_text(
        json.dumps(
            {
                "objects": {
                    "Soap_Box": {"final": {"x": -0.2, "y": 0.45, "z": 0.03, "yaw_deg": 30.0}},
                    "basket_shallow": {
                        "final": {"x": 0.15, "y": 0.40, "z": 0.0475, "yaw_deg": 0.0}
                    },
                }
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    return task_path, poses_path


def test_prepare_export_produces_collect_v2_manifest_kinematics_and_rig(world_parts, tmp_path):
    station_json = _write_station(world_parts, tmp_path)
    task_json, poses_json = _write_task_and_poses(tmp_path)
    export_dir = tmp_path / "exported"

    summary = collect_export.prepare_export(
        station_json, export_dir, task=task_json, poses=poses_json
    )
    assert summary["robot_name"] == "test_dual"
    assert summary["scene_name"] == "test_workcell"
    assert summary["objects"] == ["Soap_Box"]
    assert summary["containers"] == ["basket_shallow"]

    # 1. Manifest schema + file hashes
    manifest = json.loads((export_dir / "assets/asset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "inspatio.assets/v2"
    assert "test_workcell" in manifest["scenes"]
    assert "test_dual" in manifest["robots"]
    assert "Soap_Box" in manifest["objects"]
    assert "basket_shallow" in manifest["containers"]
    for entry in manifest["files"]:
        file_path = export_dir / entry["path"]
        assert file_path.is_file(), entry["path"]
        assert hashlib.sha256(file_path.read_bytes()).hexdigest() == entry["sha256"]

    # 2. Scene table bounds shifted into canonical table-centered frame
    scene_entry = manifest["scenes"]["test_workcell"]
    assert scene_entry["table_top_z_m"] == 0.0
    bounds = np.asarray(scene_entry["table_bounds_m"], float)
    assert np.allclose(bounds[0], [-0.54, -0.67, -0.025], atol=1e-6)
    assert np.allclose(bounds[1], [0.59, 0.596, 0.0], atol=1e-6)
    catalog = json.loads(
        (export_dir / scene_entry["table_textures"] / "catalog.json").read_text(encoding="utf-8")
    )
    assert "calibrated_table" in catalog["materials"]

    # 3. Mounts schema
    mounts = json.loads((export_dir / scene_entry["mounts"]).read_text(encoding="utf-8"))
    assert mounts["schema"] == "inspatio.mounts/v1"
    mount_entry = mounts["robots"]["test_dual"]
    assert mount_entry["usd"] == "mount_test_dual.usda"
    assert np.allclose(mount_entry["T_scene_robot"], np.eye(4))
    assert mount_entry["no_collision"] == [
        ["Table", "LeftRobot/pedestal"],
        ["Table", "RightRobot/pedestal"],
    ]

    # 4. Kinematics URDF + robot.json FK consistency
    robot_entry = manifest["robots"]["test_dual"]
    kin_dir = export_dir / robot_entry["kinematics"]
    robot_json = json.loads((kin_dir / "robot.json").read_text(encoding="utf-8"))
    assert robot_json["arm_joints"] == ["shoulder_pan", "shoulder_lift", "elbow"]
    assert robot_json["gripper_joints"] == ["jaw_a_slide", "jaw_b_slide"]
    assert robot_json["gripper_max_opening_m"] == 0.1
    assert robot_json["tcp"]["link"] == "palm"
    assert robot_json["tcp"]["offset_m"] == [0.0, 0.0, 0.138]

    for side in ("left", "right"):
        arm_info = robot_json["arms"][side]
        urdf_path = kin_dir / arm_info["urdf"]
        assert urdf_path.is_file()
        exported_desc = robot_description.Description(urdf_path)
        assert exported_desc.root == "pedestal"
        for link, recorded_pose in arm_info["usd_link_poses_in_base"].items():
            fk = exported_desc.pose(link, {}, 1)[0]
            assert np.allclose(fk, np.asarray(recorded_pose, float), atol=1e-9), link
        # root_pose XYZW matches base_pose (since mount_base is at root in synthetic URDF)
        root_pose = arm_info["root_pose"]
        rot = _quat_xyzw_to_rotmat(root_pose[3:])
        base_pose = np.asarray(arm_info["base_pose"], float)
        assert np.allclose(root_pose[:3], base_pose[:3, 3], atol=1e-9)
        assert np.allclose(rot, base_pose[:3, :3], atol=1e-9)
        # Canonical base y lands around -0.52 m behind the table center
        assert base_pose[1, 3] == pytest.approx(-0.52, abs=1e-6)
        assert (base_pose[0, 3] < 0) if side == "left" else (base_pose[0, 3] > 0)

    # 5. Camera rig matches collect-2 conventions and inverse identity
    cal_dir = export_dir / robot_entry["calibration"]
    rig = json.loads((cal_dir / "camera_rig.json").read_text(encoding="utf-8"))
    assert set(rig["cameras"]) == {"top", "left_wrist", "right_wrist"}
    for name, cam in rig["cameras"].items():
        t_wo = np.asarray(cam["T_world_optical"], float)
        t_ow = np.asarray(cam["T_optical_world"], float)
        assert np.allclose(t_wo @ t_ow, np.eye(4), atol=1e-9), name
        vga = cam["profiles"]["vga"]
        assert vga["resolution_wh"] == [640, 480]
        if name == "top":
            expected_frame = "top_Mount/OpticalFrame/Camera_640x480"
        else:
            arm = {"left_wrist": "LeftRobot", "right_wrist": "RightRobot"}[name]
            expected_frame = f"{arm}/hand_link/SensorRig/OpticalFrame/Camera_640x480"
        assert vga["prim_path"] == f"/World/Robot/{expected_frame}"
        assert vga["render_clipping_range_m"] == [0.02, 20.0]

    # 6. Objects and containers match collect-2 manifest fields
    obj_entry = manifest["objects"]["Soap_Box"]
    assert obj_entry["label_zh"] == "皂盒" and obj_entry["label_en"] == "soap box"
    assert obj_entry["mass_kg"] == 0.11 and obj_entry["collision_matches_release"] is True
    assert np.asarray(obj_entry["default_pose"]).shape == (4, 4)
    assert np.asarray(obj_entry["bounds_m"]).shape == (2, 3)

    bin_entry = manifest["containers"]["basket_shallow"]
    assert bin_entry["inner_half_extent_m"] == [0.1193, 0.0793]
    assert bin_entry["rim_height_m"] == 0.095 and bin_entry["floor_top_m"] == 0.0024
    assert bin_entry["mass_kg"] == 0.25

    plan = json.loads((export_dir / "export-plan.json").read_text(encoding="utf-8"))
    assert plan["objects"]["basket_shallow"]["collider_mode"] == "convexDecomposition"
    assert plan["objects"]["Soap_Box"]["collider_mode"] == "convexHull"


def test_wall_assignment_maps_configured_panels_and_creates_fallbacks():
    bounds = [[-0.54, -0.67, -0.025], [0.59, 0.596, 0.0]]
    walls_cfg = {"left": "LeftWall", "back": "Backdrop"}

    # No configured panels -> safe fallbacks for both walls
    assigned, extras, sources = collect_export._assign_wall_panels([], bounds, walls_cfg)
    assert set(assigned) == {"LeftWall", "Backdrop"}
    assert extras == []
    assert sources == {"LeftWall": "fallback", "Backdrop": "fallback"}

    # Configured left partition -> LeftWall configured, Backdrop fallback
    panels = [{"foot_m": [[-0.54, -0.67], [-0.54, 0.59]], "height_m": 0.5, "rgb": [0.8, 0.8, 0.8]}]
    assigned, extras, sources = collect_export._assign_wall_panels(panels, bounds, walls_cfg)
    assert sources == {"LeftWall": "configured", "Backdrop": "fallback"}
    assert assigned["LeftWall"]["height_m"] == 0.5


@pytest.mark.parametrize("flatten", [False, True], ids=["linked", "standalone"])
def test_shipped_root_collider_and_external_material_reach_world_and_collect(
    tmp_path, world_parts, flatten
):
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    from r2s2r.real2sim.qc.reconstruction_usd import publish

    source = tmp_path / "body.usda"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    cube = UsdGeom.Cube.Define(stage, "/Body")
    cube.CreateSizeAttr(0.08)
    body = cube.GetPrim()
    stage.SetDefaultPrim(body)
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(0.25)
    UsdPhysics.CollisionAPI.Apply(body)
    # An unbound material inside the object must not win by traversal order.
    unused = UsdShade.Material.Define(stage, "/Body/Unused")
    UsdPhysics.MaterialAPI.Apply(unused.GetPrim()).CreateStaticFrictionAttr(0.12)
    surface = UsdShade.Material.Define(stage, "/Surface")
    contact = UsdPhysics.MaterialAPI.Apply(surface.GetPrim())
    contact.CreateStaticFrictionAttr(0.73)
    contact.CreateDynamicFrictionAttr(0.48)
    contact.CreateRestitutionAttr(0.02)
    UsdShade.MaterialBindingAPI.Apply(body).Bind(surface, materialPurpose="physics")
    stage.GetRootLayer().Save()
    publish(source, tmp_path / "shipment")
    shipped = tmp_path / "shipment/model.usdc"
    digest = station_rig.sha256_file(shipped)
    record = object_asset.inspect_usd(str(shipped), str(tmp_path / "asset"), "block")
    assert record["physics"]["static_friction"] == pytest.approx(0.73)
    assert record["physics"]["source"]["static_friction"] == "asset"

    station = _write_station(world_parts, tmp_path)
    robot = REPO_ROOT / "tests/fixtures/instanced_hand.usda"
    (station.parent / "robot.usda").write_bytes(robot.read_bytes())
    (station.parent / "station.usda").write_text('#usda 1.0\ndef Xform "World" {}\n')
    station.write_text(json.dumps({**json.loads(station.read_bytes()), "usd": "station.usda"}))
    task, poses = tmp_path / "task.json", tmp_path / "poses.json"
    task.write_text(json.dumps({"spec": world.TASK_SPEC, "objects": {"block": {"asset": "asset"}}}))
    start = {"x": 0.1, "y": 0.3, "z": 0.04, "yaw_deg": 25.0}
    poses.write_text(json.dumps({"objects": {"block": {"final": start}}}))

    def check(path, prim_path, friction):
        loaded = Usd.Stage.Open(str(path))
        assert not loaded.GetCompositionErrors()
        prim = loaded.GetPrimAtPath(prim_path)
        assert prim.IsA(UsdGeom.Cube)
        assert UsdGeom.Cube(prim).GetSizeAttr().Get() == pytest.approx(0.08)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        api = UsdPhysics.MaterialAPI(material.GetPrim())
        assert api.GetStaticFrictionAttr().Get() == pytest.approx(friction)
        assert api.GetRestitutionAttr().Get() == pytest.approx(0.02)

    scene = tmp_path / "scene"
    result = world.compose(station, task, poses, scene, variants=True)
    assert result["objects"]["block"]["static_friction"] == pytest.approx(0.73)
    check(scene / "world.usda", "/World/Objects/block", 0.73)
    check(scene / "world_mu+25.usda", "/World/Objects/block", 0.73 * 1.25)
    out = tmp_path / "export"
    collect_export.prepare_export(station, out, task=task, poses=poses, flatten=flatten)
    shipment = collect_export.author_export(str(out / "export-plan.json"))
    check(shipment["objects"]["block"], "/block", 0.73)
    assert station_rig.sha256_file(shipped) == digest


def test_piper_dual_simulation_config_carries_collect_alignment_fields():
    sim = robot_description.load_simulation(PIPER_SIMULATION)
    gripper = sim["robot"]["gripper"]
    assert gripper["tcp_point_m"] == [0.0, 0.0, 0.138]
    assert gripper["max_opening_m"] == 0.1
    assert gripper["palm_decomposition"]["max_convex_hulls"] == 64
    assert gripper["finger_contact"] == {
        "static_friction": 0.7,
        "dynamic_friction": 0.55,
        "restitution": 0.05,
    }
    for side in ("left", "right"):
        for joint in gripper["fingers"]:
            assert sim["robot"]["drives"][side][joint]["max_force"] == 10.0
    assert sim["collect"]["origin_in_bases_m"] == [0.0, 0.52]
    assert sim["collect"]["arm_prims"] == {"left": "LeftRobot", "right": "RightRobot"}


def test_cli_world_export_prepare_only(world_parts, tmp_path, capsys, monkeypatch):
    station_json = _write_station(world_parts, tmp_path)
    export_dir = tmp_path / "cli_export"
    task, poses = _write_task_and_poses(tmp_path)
    code = cli_main(
        [
            "world",
            "export",
            "--station",
            str(station_json),
            "--out",
            str(export_dir),
            "--task",
            str(task),
            "--poses",
            str(poses),
            "--prepare-only",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["robot_name"] == "test_dual"
    assert (export_dir / "job-export.json").is_file()
    assert (export_dir / "export-plan.json").is_file()
    monkeypatch.setenv("R2S2R_ASSET_ROOT", str(export_dir))
    scene = registry.get_scene("test_workcell")
    assert scene.left_wall_x_m == pytest.approx(scene.table_bounds_m[0, 0] - 0.01)
    assert scene.backdrop_y_m == pytest.approx(scene.table_bounds_m[1, 1] + 0.01)
    basket = registry.get_container("basket_shallow")
    np.testing.assert_allclose(basket.outer_half_extent_m, [0.13, 0.09])
    assert basket.wall_thickness_m == pytest.approx(0.0107)


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("left_wall_x_m", float("nan")),
        ("backdrop_y_m", None),
        ("outer_half_extent_m", [0.1]),
        ("outer_half_extent_m", [0.08, 0.09]),
        ("wall_thickness_m", 0.001),
    ],
)
def test_manifest_rejects_invalid_collision_geometry(key, bad_value):
    scene = {"left_wall_x_m": -0.5, "backdrop_y_m": 0.5}
    basket = {
        "inner_half_extent_m": [0.09, 0.08],
        "outer_half_extent_m": [0.10, 0.09],
        "wall_thickness_m": 0.01,
    }
    if key in scene:
        scene[key] = bad_value
    else:
        basket[key] = bad_value
    with pytest.raises(ValueError):
        AssetManifestFile.model_validate(
            {"provenance": {}, "robots": {}, "scenes": {"s": scene}, "containers": {"b": basket}}
        )


def test_move_articulation_root_preserves_unregistered_usd_apis():
    usd = pytest.importorskip("pxr.Usd")
    from pxr import Sdf

    stage = usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/Arm", "Xform")
    child = stage.DefinePrim("/Arm/Base", "Xform")
    child.AddAppliedSchema("PhysxArticulationAPI")
    child.AddAppliedSchema("NewtonArticulationRootAPI")
    child.CreateAttribute(
        "physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int
    ).Set(9)
    child.CreateAttribute("newton:custom", Sdf.ValueTypeNames.Int).Set(2)
    for _ in range(2):
        collect_export._move_articulation_root(root)
        for schema in ("PhysxArticulationAPI", "NewtonArticulationRootAPI"):
            assert schema in root.GetPrimTypeInfo().GetAppliedAPISchemas()
            assert schema not in child.GetPrimTypeInfo().GetAppliedAPISchemas()
        for key, expected in (
            ("physxArticulation:solverPositionIterationCount", 9),
            ("newton:custom", 2),
        ):
            assert root.GetAttribute(key).Get() == expected
            assert key not in {attr.GetName() for attr in child.GetAuthoredAttributes()}


def test_palm_excluded_subtrees_drops_camera_mount_branch_but_keeps_palm_and_tool():
    palm = "/Robot/LeftRobot/wrist_a"
    tool = f"{palm}/palm_body"
    fingers = [f"{tool}/jaw_left", f"{tool}/jaw_right"]

    # Case 1: camera stand is a sibling branch of palm_body under wrist_a -> exclude stand branch
    excluded = collect_export._palm_excluded_subtrees(
        palm,
        fingers,
        tool_path=tool,
        mount_path=f"{palm}/sensor_stand/sensor_mount",
    )
    assert excluded == {*fingers, f"{palm}/sensor_stand"}

    # Case 2: camera stand hangs off palm_body -> exclude stand only, never palm_body itself
    excluded_under_tool = collect_export._palm_excluded_subtrees(
        palm,
        fingers,
        tool_path=tool,
        mount_path=f"{tool}/sensor_stand/sensor_mount",
    )
    assert excluded_under_tool == {*fingers, f"{tool}/sensor_stand"}

    # Case 3: camera mount is wrist_a itself (equal to palm) -> only fingers excluded
    assert collect_export._palm_excluded_subtrees(
        palm, fingers, tool_path=tool, mount_path=palm
    ) == set(fingers)

    # Case 4: camera mount is palm_body itself -> never exclude palm_body
    assert collect_export._palm_excluded_subtrees(
        palm, fingers, tool_path=tool, mount_path=tool
    ) == set(fingers)


def test_pose_from_entry_supports_six_dof_matrix_quaternion_and_rpy(world_parts, tmp_path):
    # 90-deg roll around X: Y -> Z, Z -> -Y
    roll90 = np.array(
        [[1, 0, 0, 0.1], [0, 0, -1, 0.2], [0, 1, 0, 0.05], [0, 0, 0, 1]],
        float,
    )
    assert np.allclose(collect_export._pose_from_entry({"matrix": roll90.tolist()}), roll90)
    assert np.allclose(
        collect_export._pose_from_entry({"x": 0.1, "y": 0.2, "z": 0.05, "roll_deg": 90.0}),
        roll90,
        atol=1e-9,
    )
    s2 = np.sqrt(0.5)
    assert np.allclose(
        collect_export._pose_from_entry(
            {"x": 0.1, "y": 0.2, "z": 0.05, "quat_xyzw": [s2, 0.0, 0.0, s2]}
        ),
        roll90,
        atol=1e-9,
    )
    assert np.allclose(
        collect_export._pose_from_entry(
            {"x": 0.1, "y": 0.2, "z": 0.05, "quat_wxyz": [s2, s2, 0.0, 0.0]}
        ),
        roll90,
        atol=1e-9,
    )
    with pytest.raises(ValueError, match="4x4"):
        collect_export._pose_from_entry({"matrix": [[1, 0], [0, 1]]})
    with pytest.raises(ValueError, match="quaternion"):
        collect_export._pose_from_entry({"x": 0, "y": 0, "z": 0, "quat_xyzw": [0.0, 0.0, 0.0, 0.0]})

    # End-to-end prepare_export preserves 6-DoF orientation in default_pose and records pose_source
    station_json = _write_station(world_parts, tmp_path)
    task_json, poses_json = _write_task_and_poses(tmp_path)
    poses_data = json.loads(poses_json.read_text(encoding="utf-8"))
    poses_data["objects"]["Soap_Box"]["final"] = {"matrix": roll90.tolist()}
    del poses_data["objects"]["basket_shallow"]
    poses_json.write_text(json.dumps(poses_data, indent=1) + "\n", encoding="utf-8")

    export_dir = tmp_path / "six_dof_export"
    collect_export.prepare_export(station_json, export_dir, task=task_json, poses=poses_json)
    manifest = json.loads((export_dir / "assets/asset_manifest.json").read_text(encoding="utf-8"))
    plan = json.loads((export_dir / "export-plan.json").read_text(encoding="utf-8"))
    default_pose = np.asarray(manifest["objects"]["Soap_Box"]["default_pose"], float)
    # Tilted 90 deg around X -> z-axis of the object is no longer parallel to world +Z.
    assert abs(default_pose[2, 2]) < 1e-6
    assert plan["objects"]["Soap_Box"]["pose_source"] == "registered"
    assert plan["objects"]["basket_shallow"]["pose_source"] == "default_fallback"
