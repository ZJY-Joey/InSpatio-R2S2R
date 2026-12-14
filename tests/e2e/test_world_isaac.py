"""`r2s2r world` end to end in Isaac Sim, on the default path: a station calibration as
``r2s2r piper solve`` writes it, a robot description imported unchanged, a built-in object, a
LeRobot v2.1 episode. Everything is synthetic and small (the generic arm of
``tests/fixtures/two_finger_arm.urdf``, primitive shapes only), so the test needs no assets
beyond this repository.

Needs Isaac Sim: set ``R2S2R_ISAAC_PYTHON`` to its Python (``python.sh``). Not run in CI.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from r2s2r.cli.__main__ import main
from r2s2r.real2sim.importers.station_rig import sha256_file

pytestmark = pytest.mark.isaac

ROOT = Path(__file__).resolve().parents[2]


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundle_roots_resolve_composed_schemas_in_instance_proxies():
    from pxr import Usd, UsdPhysics

    from r2s2r.real2sim.qc.collect_bundle import _inspect_articulation_roots

    stage = Usd.Stage.CreateInMemory()
    arm = stage.DefinePrim("/Arm", "Xform")
    model = stage.DefinePrim("/Model", "Xform")
    link = stage.DefinePrim("/Model/Link", "Xform")
    instance = stage.DefinePrim("/Arm/Imported", "Xform")
    instance.GetReferences().AddInternalReference(model.GetPath())
    instance.SetInstanceable(True)
    path = "/Arm/Imported/Link"
    assert stage.GetPrimAtPath(path).IsInstanceProxy()
    arm.AddAppliedSchema("ExampleMetadataAPI:NotAnArticulationRootAPI")
    assert _inspect_articulation_roots(arm) == ("FAIL", [], [])

    token = "ExampleArticulationRootAPI_2"
    link.AddAppliedSchema(token)
    unknown = [{"prim": path, "schema": token}]
    assert _inspect_articulation_roots(arm) == ("UNVERIFIED", [], unknown)
    UsdPhysics.ArticulationRootAPI.Apply(arm)
    assert _inspect_articulation_roots(arm) == ("UNVERIFIED", ["/Arm"], unknown)
    UsdPhysics.ArticulationRootAPI.Apply(link)
    assert _inspect_articulation_roots(arm) == ("FAIL", ["/Arm", path], unknown)

    stage.SetEditTarget(stage.GetSessionLayer())
    link.RemoveAppliedSchema(token)
    link.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    assert _inspect_articulation_roots(arm) == ("PASS", ["/Arm"], [])


def test_a_world_is_built_replayed_and_audited(tmp_path, capsys):
    python = os.environ.get("R2S2R_ISAAC_PYTHON")
    assert python, "set R2S2R_ISAAC_PYTHON to Isaac Sim's Python to run the isaac tests"
    parts = load(ROOT / "tests/unit/real2sim/conftest.py", "world_assembly_fixtures")
    dataset_of = load(ROOT / "tests/unit/cli/test_world.py", "world_cli_tests").write_dataset
    encode = load(ROOT / "tests/unit/conftest.py", "unit_fixtures").encode_video
    isaac = ["--isaac-python", python, "--start-timeout", "300", "--timeout", "900"]

    def cli(*args) -> dict:
        assert main(["world", *map(str, args)]) == 0
        return json.loads(capsys.readouterr().out)

    # The robot description, unchanged, into USD.
    imported = cli("robot", "--urdf", parts.ARM_URDF, "--out", tmp_path / "robot", *isaac)
    assert Path(imported["usd"]).is_file() and imported["result"]["settings"]["fix_base"] == "True"
    # The station layer from a calibration file.
    calibration, simulation = tmp_path / "calibration.json", tmp_path / "simulation.json"
    calibration.write_text(json.dumps(parts.calibration_record(sha256_file(parts.ARM_URDF))))
    looks = [{"material": "*grey*", "diffuse": [0.05, 0.05, 0.06], "roughness": 0.4}]
    robot = {**parts.SIMULATION["robot"], "looks": looks}
    simulation.write_text(json.dumps({**parts.SIMULATION, "robot": robot}))
    options = ["--urdf", parts.ARM_URDF, "--robot-usd", imported["usd"], "--simulation", simulation]
    station = cli(
        "station", "--calibration", calibration, *options, "--out", tmp_path / "station", *isaac
    )
    authored = station["result"]
    assert authored["composition_errors"] == [] and set(authored["prims"]["cameras"]) == {
        "view_front",
        "view_left",
        "view_right",
    }
    assert set(authored["prims"]["robots"]["right"]["joints"]) == set(
        parts.SIMULATION["robot"]["drives"]["right"]
    )
    assert (
        authored["prims"]["robots"]["left"]["looks"][0] > 0
    )  # the look reached materials of the arm
    # Two built-in boxes.
    task = {"spec": "r2s2r.world_task/v0", "objects": {}}
    for name in ("alpha", "beta"):
        box = [
            "--box",
            0.05,
            0.05,
            0.05,
            "--name",
            name,
            "--colour",
            0.6,
            0.1,
            0.1,
            "--mass",
            0.06,
            "--friction",
            0.9,
            0.8,
        ]
        record = cli("object", *box, "--out", tmp_path / "objects" / name, *isaac)["result"]
        assert record["source"] == "builtin:box" and record["yaw_symmetry_deg"] == 90.0
        cue = {
            "kind": "hsv",
            "hue": parts.OBJECTS[name]["hue"],
            "min_saturation": {"front": 100, "wrist": 100},
        }
        task["objects"][name] = {"asset": f"objects/{name}", "cue": cue}
    (tmp_path / "task.json").write_text(json.dumps(task))
    # An episode in which the right arm carries one box onto the other.
    from r2s2r.real2sim.assembly.station_layer import Station
    from r2s2r.real2sim.assembly.world import Task

    loaded, pair = Station(station["station"]), Task(tmp_path / "task.json")
    log, poses, reference, _ = parts.transfer_episode(loaded, pair)
    dataset = dataset_of(tmp_path / "dataset", loaded, log, None, encode)
    (tmp_path / "poses.json").write_text(json.dumps(poses))
    (tmp_path / "reference.json").write_text(json.dumps(reference))
    world = tmp_path / "world"
    common = [
        "--station",
        station["station"],
        "--task",
        tmp_path / "task.json",
        "--poses",
        tmp_path / "poses.json",
    ]
    composed = cli("compose", *common, "--variants", "--out", world, *isaac)["result"]
    assert composed["composition_errors"] == [] and len(composed["variants"]) == 9
    assert (
        composed["objects"]["alpha"]["added_in_world_layer"] == []
    )  # the built-in asset is complete
    episode = ["--dataset", dataset, "--episode", 0]
    replayed = cli("replay", "--world-dir", world, *episode, "--out", tmp_path / "run", *isaac)[
        "result"
    ]
    assert replayed["physics_hz"] == 250 and replayed["duration_s"] == pytest.approx(179 / 30 + 1.5)
    trace = np.load(tmp_path / "run/trace.npz")
    assert list(trace["objects"]) == ["alpha", "beta"] and trace["q"].shape[1:] == (2, 5)
    resting = trace["pos"][trace["t"] < 0][
        -1
    ]  # the boxes stay where they were put while it settles
    assert np.allclose(resting[:, 2], 0.025, atol=0.001)
    assert (
        np.degrees(np.abs(trace["q"][-1, 1, :3] - trace["target"][-1, 1, :3])).max() < 2.0
    )  # the arm follows
    audit = [
        "audit",
        "--world-dir",
        world,
        "--replay",
        tmp_path / "run",
        "--reference",
        tmp_path / "reference.json",
    ]
    verdict = cli(*audit, *episode)
    assert (
        verdict["checks_total"] == 19
        and "right: joint tracking RMSE against real feedback" not in verdict["failed"]
    )
    # One rendered frame of every camera, with labels.
    cli("compare", "--world-dir", world, *episode, "--out", tmp_path / "check", "--prepare-only")
    rendered = cli("run", tmp_path / "check/job-render.json", *isaac)["result"]
    assert rendered["states"] == 1 and set(rendered["cameras"]) == {
        "view_front",
        "view_left",
        "view_right",
    }
    import cv2

    labels = cv2.imread(
        str(tmp_path / "check/rendered/view_front/000000-labels.png"), cv2.IMREAD_GRAYSCALE
    )
    for name in (
        "alpha",
        "beta",
    ):  # both boxes show in the front view, where the camera model puts them
        seen = labels == 1 + rendered["classes"].index(name)
        assert seen.sum() > 500
        row, column = np.argwhere(seen).mean(axis=0)
        final = poses["objects"][name]["final"]
        from r2s2r.real2sim.assembly.silhouette import project

        expected = project(parts.KMAT, parts.FRONT, [[final["x"], final["y"], final["z"]]])[0][0]
        assert np.hypot(column - expected[0], row - expected[1]) < 4.0


@pytest.mark.parametrize("flatten", [True, False], ids=["standalone", "linked"])
def test_collect_export_of_instanced_colliders(tmp_path, capsys, flatten):
    python = os.environ["R2S2R_ISAAC_PYTHON"]
    parts = load(ROOT / "tests/unit/real2sim/conftest.py", "collect_station_fixtures")
    robot = ROOT / "tests/fixtures/instanced_hand.usda"
    calibration, simulation = tmp_path / "calibration.json", tmp_path / "simulation.json"
    calibration.write_text(json.dumps(parts.calibration_record(sha256_file(parts.ARM_URDF))))
    settings = deepcopy(parts.SIMULATION)
    settings["robot"]["gripper"].update(
        palm_link="palm",
        palm_decomposition={"max_convex_hulls": 8},
        finger_contact={"static_friction": 0.7, "dynamic_friction": 0.5, "restitution": 0.0},
    )
    simulation.write_text(json.dumps(settings))

    def cli(*args):
        assert main(["world", *map(str, args)]) == 0
        return json.loads(capsys.readouterr().out)

    station = cli(
        "station",
        "--calibration",
        calibration,
        "--simulation",
        simulation,
        "--urdf",
        parts.ARM_URDF,
        "--robot-usd",
        robot,
        "--out",
        tmp_path / "station",
        "--prepare-only",
    )
    out = tmp_path / "export"
    report = cli(
        "export",
        "--station",
        station["station"],
        "--out",
        out,
        "--isaac-python",
        python,
        *([] if flatten else ["--no-flatten"]),
    )["result"]
    robot_dir = Path(report["robot_usd"]).parent
    deps = report["robot_composition_deps"]
    if flatten:
        assert deps == []
    else:
        assert [(robot_dir / dep).resolve() for dep in deps] == [robot]
    assert report["scene_composition_deps"] == [] and report["mount_composition_errors"] == []
    # Open the mount and use the literal profile paths, just as a consumer would.
    subprocess.run(
        [
            python,
            "-c",
            """
import json, sys
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
stage = Usd.Stage.Open(sys.argv[1])
robot_dir = Path(sys.argv[2])
rig = json.loads((robot_dir / "calibration/camera_rig.json").read_text())
paths = json.loads((robot_dir / "collect_paths.json").read_text())
for name, camera in rig["cameras"].items():
    path = camera["profiles"]["vga"]["prim_path"]
    prim = stage.GetPrimAtPath(path)
    assert prim and prim.IsA(UsdGeom.Camera), path
    assert path == "/World/Robot/" + paths["camera_rigs"][name]["frame"]
for arm in paths["arms"].values():
    wrist = "/World/Robot/" + arm["wrist_rel"]
    for face in ("Inner", "Outer"):
        palm = stage.GetPrimAtPath(f"{wrist}/palm/Shell/{face}")
        assert UsdPhysics.MeshCollisionAPI(palm).GetApproximationAttr().Get() == "convexDecomposition"
        for finger in arm["finger_rels"]:
            pad = stage.GetPrimAtPath(f"/World/Robot/{finger}/Pad/{face}")
            material, _ = UsdShade.MaterialBindingAPI(pad).ComputeBoundMaterial("physics")
            assert str(material.GetPath()) == "/World/Robot/PickbinTaskMaterials/FingerContact"
""",
            report["mount_usd"],
            str(robot_dir),
        ],
        check=True,
    )


def test_collect_export_flattens_nested_rigid_bodies_and_bundles_textures(tmp_path, capsys):
    """Nested Isaac Sim 6.0.1 rigid-body articulation USDs are flattened under each arm root with
    contact reporting enabled on fingers, and standalone object textures are bundled."""
    python = os.environ["R2S2R_ISAAC_PYTHON"]
    parts = load(ROOT / "tests/unit/real2sim/conftest.py", "nested_export_fixtures")
    nested_robot = tmp_path / "nested_arm.usda"
    nested_robot.write_text(
        """#usda 1.0
(
    defaultPrim = "Arm"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Arm"
{
    def Scope "Geometry"
    {
        def Xform "world" (
            prepend apiSchemas = ["PhysicsArticulationRootAPI", "NewtonArticulationRootAPI"]
        )
        {
            bool newton:selfCollisionEnabled = 0
            def Xform "pedestal" (
                prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
            )
            {
                float physics:mass = 1.0
                double3 xformOp:translate = (0, 0, 0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
                def Xform "hand_link" (
                    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
                )
                {
                    float physics:mass = 0.5
                    double3 xformOp:translate = (0.28, 0, 0.16)
                    uniform token[] xformOpOrder = ["xformOp:translate"]
                    def Xform "palm" (
                        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
                    )
                    {
                        float physics:mass = 0.2
                        double3 xformOp:translate = (0.04, 0, 0)
                        uniform token[] xformOpOrder = ["xformOp:translate"]
                        def Xform "jaw_a" (
                            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
                        )
                        {
                            float physics:mass = 0.05
                            double3 xformOp:translate = (0.05, 0.02, 0)
                            uniform token[] xformOpOrder = ["xformOp:translate"]
                        }
                        def Xform "jaw_b" (
                            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
                        )
                        {
                            float physics:mass = 0.05
                            double3 xformOp:translate = (0.05, -0.02, 0)
                            uniform token[] xformOpOrder = ["xformOp:translate"]
                        }
                    }
                }
            }
        }
    }
    def Scope "Physics"
    {
        def PhysicsRevoluteJoint "shoulder_pan"
        {
            rel physics:body0 = </Arm/Geometry/world/pedestal>
            rel physics:body1 = </Arm/Geometry/world/pedestal/hand_link>
        }
        def PhysicsRevoluteJoint "shoulder_lift"
        {
            rel physics:body0 = </Arm/Geometry/world/pedestal>
            rel physics:body1 = </Arm/Geometry/world/pedestal/hand_link>
        }
        def PhysicsRevoluteJoint "elbow"
        {
            rel physics:body0 = </Arm/Geometry/world/pedestal/hand_link>
            rel physics:body1 = </Arm/Geometry/world/pedestal/hand_link/palm>
        }
        def PhysicsPrismaticJoint "jaw_a_slide"
        {
            rel physics:body0 = </Arm/Geometry/world/pedestal/hand_link/palm>
            rel physics:body1 = </Arm/Geometry/world/pedestal/hand_link/palm/jaw_a>
        }
        def PhysicsPrismaticJoint "jaw_b_slide"
        {
            rel physics:body0 = </Arm/Geometry/world/pedestal/hand_link/palm>
            rel physics:body1 = </Arm/Geometry/world/pedestal/hand_link/palm/jaw_b>
        }
    }
}
""",
        encoding="utf-8",
    )

    # Create a textured source object USD + PNG beside it.
    obj_src = tmp_path / "src_obj"
    obj_src.mkdir()
    import cv2

    assert cv2.imwrite(str(obj_src / "label.png"), np.full((2, 2, 3), 127, np.uint8))
    obj_usd = obj_src / "box.usda"
    obj_usd.write_text(
        """#usda 1.0
(
    defaultPrim = "Box"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Box"
{
    def Cube "Body"
    {
        double size = 0.05
    }
    def Material "Mat"
    {
        def Shader "Tex"
        {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./label.png@
        }
    }
}
""",
        encoding="utf-8",
    )
    from r2s2r.real2sim.assembly import primitives
    from r2s2r.real2sim.importers import object_asset

    obj_asset_dir = tmp_path / "asset_box"
    object_asset.write_record(
        obj_asset_dir,
        "TexturedBox",
        obj_usd,
        primitives.box_hull([0.05, 0.05, 0.05]),
        {
            "mass_kg": 0.1,
            "static_friction": 0.5,
            "dynamic_friction": 0.4,
            "restitution": 0.0,
            "source": dict.fromkeys(object_asset.PHYSICS_KEYS, "measured"),
            "in_asset": {"rigid_body": False, "colliders": 0},
        },
        "external",
        360.0,
        [obj_usd],
    )
    task_json = tmp_path / "task.json"
    task_json.write_text(
        json.dumps(
            {
                "spec": "r2s2r.world_task/v0",
                "objects": {"TexturedBox": {"asset": str(obj_asset_dir)}},
            }
        ),
        encoding="utf-8",
    )

    calibration, simulation = tmp_path / "calibration.json", tmp_path / "simulation.json"
    calibration.write_text(json.dumps(parts.calibration_record(sha256_file(parts.ARM_URDF))))
    settings = deepcopy(parts.SIMULATION)
    settings["collect"] = {
        "arm_prims": {"left": "LeftRobot", "right": "RightRobot"},
        "wrist_camera_mount_link": "hand_link",
    }
    simulation.write_text(json.dumps(settings))

    def cli(*args):
        assert main(["world", *map(str, args)]) == 0
        return json.loads(capsys.readouterr().out)

    station = cli(
        "station",
        "--calibration",
        calibration,
        "--simulation",
        simulation,
        "--urdf",
        parts.ARM_URDF,
        "--robot-usd",
        nested_robot,
        "--out",
        tmp_path / "station",
        "--prepare-only",
    )
    out = tmp_path / "export"
    report = cli(
        "export",
        "--station",
        station["station"],
        "--task",
        task_json,
        "--out",
        out,
        "--isaac-python",
        python,
    )["result"]
    assert report["mount_composition_errors"] == [] and report["robot_composition_deps"] == []

    subprocess.run(
        [
            python,
            "-c",
            """
import json, sys
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics
mount_stage = Usd.Stage.Open(sys.argv[1])
export_root = Path(sys.argv[2])
manifest = json.loads((export_root / "assets/asset_manifest.json").read_text())
for arm_name in ("LeftRobot", "RightRobot"):
    arm = mount_stage.GetPrimAtPath(f"/World/Robot/{arm_name}")
    assert arm.HasAPI(UsdPhysics.ArticulationRootAPI), arm_name
    assert not mount_stage.GetPrimAtPath(f"/World/Robot/{arm_name}/Geometry")
    for link in ("pedestal", "hand_link", "palm", "jaw_a", "jaw_b"):
        p = mount_stage.GetPrimAtPath(f"/World/Robot/{arm_name}/{link}")
        assert p and p.HasAPI(UsdPhysics.RigidBodyAPI), (arm_name, link)
    for finger in ("jaw_a", "jaw_b"):
        fp = mount_stage.GetPrimAtPath(f"/World/Robot/{arm_name}/{finger}")
        # This bare USD reader does not necessarily have the PhysX schema plugin loaded.
        assert "PhysxContactReportAPI" in fp.GetPrimTypeInfo().GetAppliedAPISchemas(), (arm_name, finger)
        assert fp.GetAttribute("physxContactReport:threshold").Get() == 0.0, (arm_name, finger)
    cam = mount_stage.GetPrimAtPath(
        f"/World/Robot/{arm_name}/hand_link/SensorRig/OpticalFrame/Camera_640x480"
    )
    assert cam and cam.IsA(UsdGeom.Camera), arm_name
    j = UsdPhysics.Joint(mount_stage.GetPrimAtPath(f"/World/Robot/{arm_name}/Physics/jaw_a_slide"))
    assert str(j.GetBody0Rel().GetTargets()[0]) == f"/World/Robot/{arm_name}/palm"
    assert str(j.GetBody1Rel().GetTargets()[0]) == f"/World/Robot/{arm_name}/jaw_a"

# Verify bundled texture is local and registered in asset_manifest.json
obj_rel = manifest["objects"]["TexturedBox"]["usd"]
obj_stage = Usd.Stage.Open(str(export_root / obj_rel))
tex_attr = obj_stage.GetPrimAtPath("/TexturedBox/Mat/Tex").GetAttribute("inputs:file").Get()
assert tex_attr.path == "./textures/label.png", tex_attr
assert (export_root / obj_rel).parent.joinpath("textures/label.png").is_file()
assert any(f["path"].endswith("textures/label.png") for f in manifest["files"])
""",
            report["mount_usd"],
            str(out),
        ],
        check=True,
    )
