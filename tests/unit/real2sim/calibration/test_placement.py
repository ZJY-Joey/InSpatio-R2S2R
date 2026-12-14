"""Where the board lies, from front-camera frames: corners, station position, table check."""

from __future__ import annotations

import json

import numpy as np
import pytest

from r2s2r.real2sim.calibration import charuco, placement
from r2s2r.real2sim.calibration import extrinsics as ex
from r2s2r.real2sim.calibration.synthetic import SyntheticStation

pytestmark = pytest.mark.fast

TARGET = (0.05, 0.35, 0.0)


def scene_of(chain, synthetic, target=TARGET):
    board = charuco.Board.from_record(synthetic.BOARD)
    return board, SyntheticStation(chain, synthetic.STATION_JSON, board, target)


def calibration_file(scene, chain, path):
    """A `r2s2r.piper_station_calibration/v0` file holding the scene's true poses."""
    arms = {s: ex.ArmPose(scene.bases[s], scene.hand_eye, np.zeros(chain.dof)) for s in ex.ARMS}
    cal = ex.Calibration(scene.front, arms, {}, {"left": (), "right": ()}, 3.0, chain.wrist)
    boards = {"A": scene.board.record()}
    spec = charuco.OBSERVATIONS_SPEC
    observations = {"spec": spec, "cameras": scene.intrinsics(), "boards": boards, "views": []}
    path.write_text(json.dumps(ex.record(cal, observations, {})))
    return path


def test_the_front_camera_pose_comes_from_a_calibration_or_the_nominal_mount(
    chain, synthetic, tmp_path
):
    _, scene = scene_of(chain, synthetic)
    station_from_front = placement.front_from_calibration(
        calibration_file(scene, chain, tmp_path / "calibration.json")
    )
    assert np.allclose(station_from_front, scene.station_from_world @ scene.front, atol=1e-6)
    nominal = placement.front_from_station(synthetic.STATION_JSON)
    assert nominal[:3, 3] == pytest.approx([-0.03, 0.01, 0.73]) and nominal[2, 2] < -0.5


def test_the_board_is_found_on_the_table_where_it_lies(chain, synthetic):
    board, scene = scene_of(chain, synthetic)
    image = scene.render("front")
    camera = scene.intrinsics()["front"]
    exact = scene.station_from_world @ scene.front
    check = placement.locate(board, camera, [image, image], exact, "calibration")
    assert check["detected"] == ["A"] and check["front_pose_source"] == "calibration"
    found = check["boards"]["A"]
    assert found["detected"] and found["corners"] == 24 and found["reprojection_rms_px"] < 0.3
    assert found["board_centre_station_m"] == pytest.approx(list(TARGET), abs=2e-3)
    assert found["board_tilt_deg"] < 0.3 and found["on_table"] is True
    assert found["plan_look_at"] == pytest.approx(list(TARGET), abs=2e-3)
    nominal = placement.front_from_station(synthetic.STATION_JSON)
    rough = placement.locate(board, camera, [image], nominal, "station nominal")["boards"]["A"]
    assert rough["on_table"] is None and rough["plan_look_at"] is not None
    tilted = ex.make_pose(ex.rodrigues([0.0, 0.1, 0.0]), [0.0, 0.0, 0.0])
    lifted = placement.locate(board, camera, [image], exact @ tilted, "calibration")["boards"]["A"]
    assert lifted["board_tilt_deg"] > 5.0 and lifted["on_table"] is False


def test_every_board_of_a_set_is_located_and_absent_ones_are_not(chain, synthetic):
    boards = charuco.BoardSet.load(synthetic.BOARD_SET)
    placed = {"A": (0.0, 0.43), "B": (-0.27, 0.50), "C": (0.27, 0.50)}
    scene = SyntheticStation(chain, synthetic.STATION_JSON, boards, placed)
    exact = scene.station_from_world @ scene.front
    camera = scene.intrinsics()["front"]
    check = placement.locate(boards, camera, [scene.render("front")], exact, "calibration")
    assert check["detected"] == ["A", "B", "C"] and not check["boards"]["D"]["detected"]
    for name, target in placed.items():
        found = check["boards"][name]
        assert found["plan_look_at"][:2] == pytest.approx(list(target), abs=2e-3), name
        assert found["on_table"] is True


def test_no_board_in_view_means_no_target_and_distortion_is_refused(chain, synthetic):
    board, scene = scene_of(chain, synthetic)
    blank = np.full((480, 640), 110, np.uint8)
    camera = scene.intrinsics()["front"]
    missing = placement.locate(board, camera, [blank, blank])
    assert missing["detected"] == [] and missing["front_pose_source"] is None
    assert missing["boards"]["A"] == {"detected": False, "corners": 0, "plan_look_at": None}
    assert missing["clipped"] == []
    with pytest.raises(ValueError, match="distortion"):
        placement.locate(board, {**camera, "D": [0.1, 0, 0, 0, 0]}, [blank])


def test_board_clipped_at_image_border_is_flagged_for_repositioning(chain, synthetic):
    boards = charuco.BoardSet.load(synthetic.BOARD_SET)
    # A sits in the centre; B and C sit near the left/right edges so enough inner corners are
    # detected while their outer pattern edges cross outside the 640x480 front-camera frame.
    placed = {"A": (0.0, 0.45), "B": (0.35, 0.40), "C": (-0.35, 0.40)}
    scene = SyntheticStation(chain, synthetic.STATION_JSON, boards, placed)
    exact = scene.station_from_world @ scene.front
    camera = scene.intrinsics()["front"]
    check = placement.locate(boards, camera, [scene.render("front")], exact, "calibration")
    assert check["detected"] == ["A", "B", "C"]
    assert check["clipped"] == ["B", "C"]
    assert check["boards"]["A"]["in_frame"] is True
    assert check["boards"]["A"]["whole_in_frame"] is True
    assert check["boards"]["A"]["frame_margin_px"] >= placement.FRAME_MARGIN_PX
    for name in ("B", "C"):
        assert check["boards"][name]["in_frame"] is False
        assert check["boards"][name]["whole_in_frame"] is False
        assert check["boards"][name]["frame_margin_px"] < 0.0
