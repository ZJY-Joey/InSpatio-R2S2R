"""A robot arm read from its description: joints, fingers, kinematics and finger geometry come
from the URDF and the simulation config, whatever the robot's names are."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from r2s2r.real2sim.importers.robot_description import (
    Arm,
    Description,
    audit_urdf_assets,
    inspect_collada,
    load_simulation,
    prepare_urdf_import,
    sanitize_collada,
)

pytestmark = pytest.mark.fast


def binding(world_parts, **changes) -> dict:
    gripper = world_parts.SIMULATION["robot"]["gripper"]
    return {"base_link": "pedestal", "wrist_link": "hand_link", **gripper, **changes}


def test_the_arm_joints_and_the_fingers_are_found_in_the_description(world_parts):
    arm = Arm(Description(world_parts.ARM_URDF), np.eye(4), binding(world_parts))
    assert arm.joints == ("shoulder_pan", "shoulder_lift", "elbow")
    assert arm.fingers == {"jaw_a_slide": 0.5, "jaw_b_slide": -0.5}
    assert arm.finger_links == ("jaw_a", "jaw_b")
    assert arm.dof_names == ("shoulder_pan", "shoulder_lift", "elbow", "jaw_a_slide", "jaw_b_slide")
    with pytest.raises(ValueError, match="movable joints below hand_link"):
        Arm(
            Description(world_parts.ARM_URDF),
            np.eye(4),
            binding(world_parts, fingers={"jaw_a_slide": 1.0}),
        )


def test_a_row_maps_to_joint_targets_and_back_to_an_opening(world_parts):
    arm = Arm(Description(world_parts.ARM_URDF), np.eye(4), binding(world_parts))
    targets = arm.targets([[0.1, 0.2, 0.3, 0.06], [0.0, 0.0, 0.0, 0.02]])
    assert targets == pytest.approx(
        np.array([[0.1, 0.2, 0.3, 0.03, -0.03], [0.0, 0.0, 0.0, 0.01, -0.01]])
    )
    assert arm.opening(targets[:, 3:]) == pytest.approx([0.06, 0.02])
    with pytest.raises(ValueError, match="values per row"):
        arm.targets([[0.0] * 7])


def test_links_move_as_the_description_says(world_parts):
    base = world_parts.BASES["left"]
    arm = Arm(Description(world_parts.ARM_URDF), base, binding(world_parts))
    rest = arm.link("hand_link", [0.0, 0.0, 0.0, 0.0])[0]
    assert np.allclose(
        rest, base @ np.array([[1, 0, 0, 0.28], [0, 1, 0, 0], [0, 0, 1, 0.16], [0, 0, 0, 1.0]])
    )
    lifted = arm.link("hand_link", [0.0, np.pi / 2, 0.0, 0.0])[0]  # about +y: the arm points down
    assert (np.linalg.inv(base) @ lifted)[:3, 3] == pytest.approx(
        [0.0, 0.0, 0.16 - 0.28], abs=1e-12
    )
    # The tool point sits between the fingers, and the fingers part by the opening.
    row = [0.3, 0.4, -0.2, 0.05]
    tool, palm = arm.tool(row)[0], arm.link("palm", row)[0]
    assert tool == pytest.approx(palm[:3, :3] @ [0.09, 0.0, 0.0] + palm[:3, 3])
    a, b = arm.link("jaw_a", row)[0], arm.link("jaw_b", row)[0]
    assert np.linalg.norm(a[:3, 3] - b[:3, 3]) == pytest.approx(0.05)
    triangles = arm.finger_triangles(row, frame="palm")
    assert triangles.shape == (24, 3, 3)  # two boxes of twelve triangles
    assert triangles[:, :, 1].max() == pytest.approx(0.025 + 0.008) and triangles[
        :, :, 1
    ].min() == pytest.approx(-0.033)
    assert arm.finger_triangles(row)[:, :, 2].min() < arm.link("hand_link", row)[0][2, 3]


def test_kinematics_agree_with_the_station_calibrations(world_parts):
    """The hand-eye of a calibration holds for the kinematics it was solved with: both readers
    of a description must place the wrist camera link at the same pose."""
    from r2s2r.real2sim.calibration.tour import Chain

    urdf = world_parts.ROOT / "tests/fixtures/piper_like_d435.urdf"
    chain, description = Chain.load(urdf), Description(urdf)
    rng = np.random.default_rng(3)
    q = rng.uniform(chain.limits[:, 0], chain.limits[:, 1], (5, chain.dof))
    values = dict(zip(chain.joints, q.T, strict=True))
    ours = np.linalg.inv(description.pose(chain.base, {}, 1)) @ description.pose(
        chain.tip, values, 5
    )
    assert np.allclose(ours, chain.frames(q, [chain.tip])[chain.tip], atol=1e-12)
    assert [
        j.name for j in description.path_to(chain.wrist, chain.base) if j.kind != "fixed"
    ] == list(chain.joints)


def test_finger_meshes_are_read_from_stl_files_wherever_the_package_is(tmp_path):
    triangle = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.02, 0]], "<f4")
    binary = (
        b"\0" * 80
        + struct.pack("<I", 1)
        + np.zeros(3, "<f4").tobytes()
        + triangle.tobytes()
        + b"\0\0"
    )
    package = tmp_path / "some_robot_description"
    (package / "meshes").mkdir(parents=True)
    (package / "urdf").mkdir()
    (package / "meshes/pad.stl").write_bytes(binary)
    ascii_stl = "solid pad\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 0.01 0 0\nvertex 0 0.02 0\nendloop\nendfacet\nendsolid\n"
    (package / "urdf/pad_ascii.stl").write_text(ascii_stl)
    urdf = package / "urdf/robot.urdf"
    urdf.write_text(
        """<robot name="r"><link name="root"/><link name="pad">
        <collision><origin xyz="0 0 0.1"/><geometry>
          <mesh filename="package://some_robot_description/meshes/pad.stl" scale="2 2 2"/></geometry></collision>
        <collision><geometry><mesh filename="pad_ascii.stl"/></geometry></collision></link>
        <joint name="slide" type="prismatic"><parent link="root"/><child link="pad"/><axis xyz="1 0 0"/></joint>
        </robot>"""
    )
    triangles = Description(urdf).collision_triangles("pad")
    assert triangles.shape == (2, 3, 3)
    assert triangles[0] == pytest.approx(2 * triangle + [0, 0, 0.1]) and triangles[
        1
    ] == pytest.approx(triangle)
    with pytest.raises(ValueError, match="no collision geometry"):
        Description(urdf).collision_triangles("root")


def test_the_simulation_config_is_checked(world_parts, tmp_path):
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps(world_parts.SIMULATION))
    assert load_simulation(path)["robot"]["base_link"] == "pedestal"
    path.write_text(json.dumps({**world_parts.SIMULATION, "spec": "other/v0"}))
    with pytest.raises(ValueError, match="expected spec"):
        load_simulation(path)
    robot = {k: v for k, v in world_parts.SIMULATION["robot"].items() if k != "drives"}
    path.write_text(json.dumps({**world_parts.SIMULATION, "robot": robot}))
    with pytest.raises(ValueError, match=r"robot\.drives"):
        load_simulation(path)


def test_the_reference_stations_config_fits_a_two_finger_gripper(world_parts):
    """The public reference config: every drive it lists has gains, its sources are stated
    without naming anything outside this repository, and it describes the station, not a room."""
    config = load_simulation(world_parts.ROOT / "stations/piper_dual/simulation.json")
    drives = config["robot"]["drives"]
    for arm in config["dataset"]["arms"]:
        assert set(config["robot"]["gripper"]["fingers"]) <= set(drives[arm])
        assert all(
            gains["stiffness"] > 0 and gains["damping"] > 0 for gains in drives[arm].values()
        )
    assert (
        "contact" in drives["source"] and sum(config["robot"]["gripper"]["fingers"].values()) == 0
    )
    # A wall belongs to a room: its panels go into a station's own copy, as in station.json.
    assert config["surroundings"]["panels"] == [] and config["table"]["frame"] == "bases"


BROKEN_COLLADA = """<?xml version="1.0" encoding="UTF-8"?>
<COLLADA version="1.4.1" xmlns="http://www.collada.org/2005/11/COLLADASchema">
  <library_geometries>
    <geometry id="ID3">
      <mesh>
        <source id="ID4">
          <float_array count="9" id="ID5">0 0 0 1 0 0 0 1 0</float_array>
          <technique_common>
            <accessor count="3" source="#ID5" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="ID6">
          <float_array count="9" id="ID7">0 0 1 0 0 1 0 0 1</float_array>
          <technique_common>
            <accessor count="3" source="#ID7" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="ID8"><input semantic="POSITION" source="#ID4"/></vertices>
        <triangles count="1" material="Material0">
          <input offset="0" semantic="VERTEX" source="#ID8"/>
          <p>0 1 2</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_materials>
    <material id="ID10"><instance_effect url="#ID9"/></material>
  </library_materials>
</COLLADA>
"""


def test_urdf_asset_audit_catches_missing_meshes_and_sanitizes_collada_non_destructively(tmp_path):
    pkg = tmp_path / "external_pkgs/sensor_pkg"
    (pkg / "meshes").mkdir(parents=True)
    dae = pkg / "meshes/sensor.dae"
    dae.write_text(BROKEN_COLLADA, encoding="utf-8")
    (pkg / "meshes/keep.stl").write_bytes(b"solid empty\nendsolid\n")
    original_bytes = dae.read_bytes()

    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        """<robot name="r">
          <link name="root">
            <visual><geometry><mesh filename="package://sensor_pkg/meshes/sensor.dae"/></geometry></visual>
            <collision><geometry><mesh filename="package://sensor_pkg/meshes/keep.stl"/></geometry></collision>
          </link>
        </robot>""",
        encoding="utf-8",
    )

    # Missing package mapping raises immediately with actionable hint
    with pytest.raises(FileNotFoundError, match=r"--package sensor_pkg=<dir>"):
        audit_urdf_assets(urdf, {})

    # With package mapped, audit detects all three COLLADA quirks without touching source
    audit = audit_urdf_assets(urdf, {"sensor_pkg": pkg})
    assert audit["meshes_checked"] == 2 and audit["collada_files_checked"] == 1
    assert len(audit["collada_issues"]) == 1
    issue = audit["collada_issues"][0]
    assert issue["missing_material_names"] == 1
    assert issue["missing_geometry_names"] == 1
    assert issue["unbound_normal_primitives"] == 1
    assert dae.read_bytes() == original_bytes

    # prepare_urdf_import stages a sanitized copy of sensor_pkg without altering original
    out_dir = tmp_path / "import_out"
    eff_urdf, eff_pkgs, prep = prepare_urdf_import(urdf, out_dir, {"sensor_pkg": pkg})
    assert eff_urdf == urdf.resolve()
    assert eff_pkgs["sensor_pkg"] != str(pkg.resolve())
    assert len(prep["sanitized"]) == 1 and prep["sanitized"][0]["changed"] is True
    assert dae.read_bytes() == original_bytes

    staged_dae = out_dir / "_sanitized_packages/sensor_pkg/meshes/sensor.dae"
    staged_stl = out_dir / "_sanitized_packages/sensor_pkg/meshes/keep.stl"
    assert staged_dae.is_file() and staged_stl.is_file()
    rechecked = inspect_collada(staged_dae)
    assert rechecked["needs_sanitization"] is False
    text = staged_dae.read_text(encoding="utf-8")
    assert 'name="ID10"' in text and 'name="ID3"' in text and 'semantic="NORMAL"' in text
    assert "ns0:" not in text

    # Re-running prepare_urdf_import on the already-sanitized package does no staging
    out_clean = tmp_path / "import_clean"
    _, _, clean_prep = prepare_urdf_import(urdf, out_clean, {"sensor_pkg": eff_pkgs["sensor_pkg"]})
    assert clean_prep["sanitized"] == []
    assert not (out_clean / "_sanitized_packages").exists()

    # sanitize_collada directly on clean file leaves dst unwritten
    untouched = tmp_path / "should_not_exist.dae"
    res = sanitize_collada(staged_dae, untouched)
    assert res["changed"] is False and not untouched.exists()
