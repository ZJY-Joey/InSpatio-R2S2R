"""The station record: what a calibration, the descriptions and the simulation config add up to."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from r2s2r.real2sim.assembly import silhouette as sil
from r2s2r.real2sim.assembly import station_layer
from r2s2r.real2sim.importers import station_rig

pytestmark = pytest.mark.fast


def described(world_parts, folder, bases=None, **config) -> dict:
    """The record of the synthetic station, with parts of its simulation config replaced and,
    if given, its arm bases somewhere else."""
    calibration = folder / "calibration.json"
    calibration.write_text(
        json.dumps(world_parts.calibration_record(station_rig.sha256_file(world_parts.ARM_URDF)))
    )
    urdfs = dict.fromkeys(("left", "right"), world_parts.ARM_URDF)
    rig = station_rig.load_calibration(calibration, urdfs)
    if bases is not None:
        rig = dataclasses.replace(rig, bases=bases)
    simulation = {**json.loads(json.dumps(world_parts.SIMULATION)), **config}
    return station_layer.describe(rig, simulation, urdfs, urdfs, folder)


def test_the_record_holds_arms_cameras_and_table(world_parts, world_station):
    record = world_station.record
    assert (
        record["spec"] == station_layer.STATION_SPEC and record["source"]["kind"] == "calibration"
    )
    assert list(record["arms"]) == ["left", "right"] and record["physics_hz"] == 250
    left = record["arms"]["left"]
    assert (
        left["joints"] == ["shoulder_pan", "shoulder_lift", "elbow"]
        and left["wrist_link"] == "hand_link"
    )
    assert left["finger_links"] == ["jaw_a", "jaw_b"] and set(left["drives"]) == {
        *left["joints"],
        *left["fingers"],
    }
    assert left["urdf_sha256"] == station_rig.sha256_file(world_parts.ARM_URDF)
    assert not left["urdf"].startswith("/") and not left["usd"].startswith(
        "/"
    )  # relative to the record
    cameras = record["cameras"]
    assert {key: view["role"] for key, view in cameras.items()} == {
        "view_front": "front",
        "view_left": "wrist",
        "view_right": "wrist",
    }
    assert cameras["view_right"]["arm"] == "right" and cameras["view_right"]["link"] == "hand_link"
    assert (
        record["table"]["z_m"] == 0.0 and record["table"]["static_friction"] == 0.9
    )  # the defaults
    assert record["surroundings"] == {"floor_rgb": [0.2, 0.2, 0.2], "panels": []}
    assert record["looks"] == []  # the robots look as their descriptions say


def test_missing_drive_gains_are_refused(world_parts, tmp_path):
    simulation = json.loads(json.dumps(world_parts.SIMULATION))
    del simulation["robot"]["drives"]["right"]["elbow"]
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps(world_parts.calibration_record(station_rig.sha256_file(world_parts.ARM_URDF)))
    )
    urdfs = dict.fromkeys(("left", "right"), world_parts.ARM_URDF)
    rig = station_rig.load_calibration(calibration, urdfs)
    with pytest.raises(ValueError, match=r"no drive gains for \['elbow'\] of arm right"):
        station_layer.describe(rig, simulation, urdfs, urdfs, tmp_path)


def test_wrist_cameras_ride_on_their_arm(world_parts, world_station):
    assert (
        world_station.front == "view_front" and world_station.wrist_view("left").key == "view_left"
    )
    assert np.allclose(world_station.camera_poses("view_front"), world_parts.FRONT[None])
    rows = np.array([[0.0, 0.0, 0.0, 0.05], [0.4, 0.5, -0.3, 0.05]])
    poses = world_station.camera_poses("view_right", rows)
    arm = world_station.arms["right"]
    assert np.allclose(poses, arm.link("hand_link", rows) @ world_parts.HAND_EYE)
    assert not np.allclose(poses[0], poses[1])


def test_the_default_table_lies_between_the_bases():
    bases = {"left": np.eye(4), "right": np.eye(4)}
    bases["left"][:3, 3], bases["right"][:3, 3] = [-0.3, 0.1, 0.0], [0.3, 0.1, 0.0]
    corners = np.array(station_layer.table_corners(bases, [2.0, 1.0]))
    assert corners.mean(axis=0) == pytest.approx([0.0, 0.1])
    assert corners[1] - corners[0] == pytest.approx([2.0, 0.0])  # the first side follows the bases
    u, v = corners[1] - corners[0], corners[3] - corners[0]
    assert u[0] * v[1] - u[1] * v[0] > 0  # counter-clockwise seen from above


def turned_bases() -> dict:
    """Arm bases along the world's y axis: their frame is a quarter turn from the world's."""
    bases = {"left": np.eye(4), "right": np.eye(4)}
    bases["left"][:3, 3], bases["right"][:3, 3] = [1.0, 2.0, 0.25], [1.0, 4.0, 0.25]
    return bases


def test_the_bases_frame_runs_from_the_first_arm_to_the_last():
    bases = turned_bases()
    origin, x, y = station_layer.bases_frame(bases)
    assert origin == pytest.approx([1.0, 3.0])
    assert x == pytest.approx([0.0, 1.0]) and y == pytest.approx([-1.0, 0.0])
    assert np.allclose(station_layer.in_world([[0.5, 0.2]], "bases", bases), [[0.8, 3.5]])
    assert station_layer.in_world([[0.5, 0.2]], "world", bases) == [[0.5, 0.2]]
    with pytest.raises(ValueError, match="'world' or 'bases'"):
        station_layer.in_world([[0.0, 0.0]], "table", bases)


def test_a_table_outline_and_panels_can_be_given_in_the_bases_frame(world_parts, tmp_path):
    """A table bolted to the arms keeps its outline in their frame, whichever world frame a
    calibration session chose."""
    table = {"frame": "bases", "corners_m": [[-0.5, -0.1], [0.5, -0.1], [0.5, 0.9], [-0.5, 0.9]]}
    panel = {"foot_m": [[-0.5, -0.1], [-0.5, 0.9]], "height_m": 0.6, "rgb": [0.7, 0.7, 0.7]}
    surroundings = {"floor_rgb": [0.02, 0.02, 0.02], "panels": [panel]}
    record = described(
        world_parts, tmp_path, bases=turned_bases(), table=table, surroundings=surroundings
    )
    assert np.allclose(
        record["table"]["corners_m"], [[1.1, 2.5], [1.1, 3.5], [0.1, 3.5], [0.1, 2.5]]
    )
    assert "frame" not in record["table"]  # the record is in the world frame
    assert record["surroundings"]["floor_rgb"] == [0.02, 0.02, 0.02]
    placed = record["surroundings"]["panels"][0]
    assert np.allclose(placed["foot_m"], [[1.1, 2.5], [0.1, 2.5]]) and placed["height_m"] == 0.6


def test_table_corners_that_run_clockwise_are_refused(world_parts, tmp_path):
    table = {"corners_m": [[-0.6, 0.9], [0.6, 0.9], [0.6, -0.2], [-0.6, -0.2]]}
    with pytest.raises(ValueError, match="counter-clockwise seen from above"):
        described(world_parts, tmp_path, table=table)


def test_a_look_rule_selects_materials_by_name_and_by_path():
    path = "Geometry/base/forearm/forearm/shell_3/Looks/paint_12"
    assert station_layer.selects({"material": "paint_*"}, path, "paint_12")
    assert station_layer.selects({"prim": "*/forearm/forearm/*"}, path, "paint_12")
    assert station_layer.selects({}, path, "paint_12")  # no pattern: every material
    assert not station_layer.selects({"material": "paint_*", "prim": "*/hand/*"}, path, "paint_12")
    assert not station_layer.selects({"material": "Paint_*"}, path, "paint_12")  # case matters


def test_robot_looks_are_checked_and_carried_into_the_record(world_parts, tmp_path):
    looks = [
        {"material": "grey*", "diffuse": [0.1, 0.1, 0.12], "roughness": 0.4, "notes": "sampled"},
        {"prim": "*/jaw_a/*", "metallic": 1.0},
    ]
    robot = {**world_parts.SIMULATION["robot"], "looks": looks}
    record = described(world_parts, tmp_path, robot=robot)
    assert record["looks"] == [
        {"material": "grey*", "diffuse": [0.1, 0.1, 0.12], "roughness": 0.4},
        {"prim": "*/jaw_a/*", "metallic": 1.0},
    ]
    for bad, why in (
        ({"material": "grey*"}, "nothing to set"),
        ({"diffuse": [0.1, 0.1, 0.1], "colour": "dark"}, r"unknown keys \['colour'\]"),
        ({"diffuse": [0.1, 0.1]}, "diffuse is out of 0..1 or has the wrong size"),
        ({"roughness": 1.5}, "roughness is out of 0..1"),
    ):
        with pytest.raises(ValueError, match=why):
            station_layer.look_rules([bad])


def test_the_table_mask_marks_the_pixels_that_look_at_the_table(world_parts, world_station):
    mask = world_station.table_mask("view_front")
    corners = np.c_[np.array(world_station.record["table"]["corners_m"]), np.zeros(4)]
    inside = corners.mean(axis=0) + 0.9 * (corners - corners.mean(axis=0))
    outside = corners.mean(axis=0) + 1.1 * (corners - corners.mean(axis=0))
    for points, expected in ((inside, True), (outside, False)):
        pixels, depth = sil.project(world_parts.KMAT, world_parts.FRONT, points)
        for (u, v), d in zip(np.round(pixels).astype(int), depth, strict=True):
            if d > 0 and 0 <= u < 640 and 0 <= v < 480:
                assert mask[v, u] == expected
    assert 0.2 < mask.mean() < 1.0


def test_the_table_texture_is_the_camera_image_laid_flat(world_parts):
    import cv2

    corners = np.array([[-0.2, 0.2], [0.2, 0.2], [0.2, 0.5], [-0.2, 0.5]])
    image = np.full((480, 640, 3), 90, np.uint8)
    mark = sil.project(world_parts.KMAT, world_parts.FRONT, [[-0.1, 0.275, 0.0]])[0][0]
    cv2.circle(image, (round(mark[0]), round(mark[1])), 6, (255, 255, 255), -1)
    texture = station_layer.table_texture(
        image, world_parts.KMAT, world_parts.FRONT, corners, 0.0, texel=0.002
    )
    assert texture.shape == (150, 200, 3)
    rows, columns = np.nonzero(texture[:, :, 0] > 200)
    # A quarter of the way along both sides, measured from the first corner.
    assert columns.mean() == pytest.approx(50, abs=2) and rows.mean() == pytest.approx(37.5, abs=2)
