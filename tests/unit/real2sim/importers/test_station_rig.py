"""Station geometry from a calibration file as the station calibration writes it, and from an
older rig file."""

from __future__ import annotations

import json

import numpy as np
import pytest

from r2s2r.real2sim.importers import station_rig

pytestmark = pytest.mark.fast


def calibration_file(world_parts, path, **changes):
    record = world_parts.calibration_record(station_rig.sha256_file(world_parts.ARM_URDF))
    record.update(changes)
    path.write_text(json.dumps(record))
    return path


def test_a_calibration_gives_bases_cameras_and_the_wrist_link(world_parts, tmp_path):
    path = calibration_file(world_parts, tmp_path / "calibration.json")
    urdfs = dict.fromkeys(("left", "right"), world_parts.ARM_URDF)
    rig = station_rig.load_calibration(path, urdfs)
    assert list(rig.bases) == ["left", "right"] and rig.fixed_camera == "front"
    for arm in rig.bases:
        assert np.allclose(rig.bases[arm], world_parts.BASES[arm], atol=1e-8)
        camera = rig.cameras[arm]
        assert camera.arm == arm and camera.link == "hand_link"  # read from the file, not assumed
        assert np.allclose(camera.pose, world_parts.HAND_EYE, atol=1e-8)
    front = rig.cameras["front"]
    assert front.arm is None and front.link is None and front.size == (640, 480)
    assert np.allclose(front.pose, world_parts.FRONT, atol=1e-8) and np.allclose(
        front.kmat, world_parts.KMAT
    )
    assert rig.source["kind"] == "calibration" and rig.source["sha256"] == station_rig.sha256_file(
        path
    )


def test_only_the_rigid_calibration_of_the_same_description_is_accepted(world_parts, tmp_path):
    with pytest.raises(ValueError, match="expected spec"):
        station_rig.load_calibration(
            calibration_file(world_parts, tmp_path / "a.json", spec="something/v9")
        )
    diagnostic = world_parts.calibration_record("0" * 64, offsets=[0.0, 0.01, 0.0])
    (tmp_path / "candidate.json").write_text(json.dumps(diagnostic))
    with pytest.raises(ValueError, match="diagnostic"):
        station_rig.load_calibration(tmp_path / "candidate.json")
    other = tmp_path / "other.urdf"
    other.write_text(world_parts.ARM_URDF.read_text() + "<!-- edited -->\n")
    with pytest.raises(ValueError, match="not the robot description"):
        station_rig.load_calibration(
            calibration_file(world_parts, tmp_path / "b.json"), {"left": other}
        )
    record = world_parts.calibration_record("0" * 64)
    record["cameras"]["front"]["intrinsics"]["D"] = [0.1, 0.0, 0.0, 0.0, 0.0]
    (tmp_path / "distorted.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="distortion"):
        station_rig.load_calibration(tmp_path / "distorted.json")


def test_an_older_rig_file_gives_the_same_structure(world_parts, tmp_path):
    shot = {"vga": {"resolution_wh": [640, 480], "K": world_parts.KMAT.tolist(), "D": [0.0] * 5}}
    wrist = {
        "T_world_optical": np.eye(4).tolist(),
        "T_optical_world": np.eye(4).tolist(),
        "profiles": shot,
    }
    rig_file = {
        "robot_bases": {arm: world_parts.BASES[arm].tolist() for arm in ("right", "left")},
        "cameras": {
            "top": {
                "T_world_optical": world_parts.FRONT.tolist(),
                "T_board_optical": np.eye(4).tolist(),
                "profiles": shot,
            },
            "left_wrist": {**wrist, "T_wristlink_optical": world_parts.HAND_EYE.tolist()},
            "right_wrist": {**wrist, "T_wristlink_optical": world_parts.HAND_EYE.tolist()},
        },
    }
    path = tmp_path / "camera_rig.json"
    path.write_text(json.dumps(rig_file))
    rig = station_rig.load_legacy_rig(path)
    assert list(rig.bases) == ["left", "right"] and rig.source["kind"] == "legacy_rig"
    assert (
        np.allclose(rig.cameras["front"].pose, world_parts.FRONT)
        and rig.cameras["front"].arm is None
    )
    assert rig.cameras["right"].link == "wristlink" and rig.cameras["right"].arm == "right"
    assert np.allclose(rig.cameras["left"].pose, world_parts.HAND_EYE)


def test_paths_are_kept_relative_to_the_record(tmp_path):
    (tmp_path / "a/b").mkdir(parents=True)
    assert station_rig.relative(tmp_path / "x/robot.urdf", tmp_path / "a/b") == "../../x/robot.urdf"


def test_solver_calibration_record_hands_off_directly_to_world_importer(tmp_path):
    """The rigid calibration.json written by `r2s2r piper solve` is consumed directly by
    `r2s2r world` without translation, including the URDF sha256 check."""
    from pathlib import Path

    from r2s2r.real2sim.calibration import charuco, synthetic, tour
    from r2s2r.real2sim.calibration import extrinsics as ex

    root = Path(__file__).resolve().parents[4]
    urdf = root / "tests/fixtures/piper_like_d435.urdf"
    station = root / "stations/piper_dual/station.json"
    board = root / "stations/piper_dual/charuco_a4_7x5_36mm.json"
    chain = tour.Chain.load(urdf)
    scene = synthetic.SyntheticStation(chain, station, charuco.Board.load(board), (0.0, 0.45, 0.0))
    arms = {side: ex.ArmPose(scene.bases[side], scene.hand_eye, np.zeros(6)) for side in ex.ARMS}
    cal = ex.Calibration(scene.front, arms, {}, {"left": (), "right": ()}, 3.0, chain.wrist)
    obs = {
        "spec": "r2s2r.piper_charuco_observations/v1",
        "cameras": scene.intrinsics(),
        "boards": {"A": scene.board.record()},
        "views": [],
    }
    inputs = {
        "urdf": {"path": str(urdf), "sha256": station_rig.sha256_file(urdf), "modified": False}
    }
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(ex.record(cal, obs, inputs)))

    rig = station_rig.load_calibration(path, {"left": urdf, "right": urdf})
    assert rig.source["kind"] == "calibration"
    assert rig.fixed_camera == "front" and set(rig.bases) == {"left", "right"}
    assert np.allclose(rig.cameras["front"].pose, scene.front, atol=1e-6)
    for side in ("left", "right"):
        assert np.allclose(rig.bases[side], scene.bases[side], atol=1e-6)
        assert rig.cameras[side].link == chain.wrist
        assert np.allclose(rig.cameras[side].pose, scene.hand_eye, atol=1e-6)
