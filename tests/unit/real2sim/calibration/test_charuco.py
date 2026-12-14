"""ChArUco observations: per-view medians, detection on rendered views, recordings to views,
several boards told apart by their marker ids."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from r2s2r.real2sim.calibration import charuco
from r2s2r.real2sim.calibration import extrinsics as ex
from r2s2r.real2sim.calibration.synthetic import SyntheticStation

pytestmark = pytest.mark.fast


def finder(found):
    """Stands in for detection: image index -> {corner id: pixel}."""

    def find(image):
        seen = found[image]
        return np.array(list(seen), int), np.array(list(seen.values()), float).reshape(-1, 2)

    return find


def test_a_view_keeps_corners_most_frames_saw_at_their_median():
    found = [
        {5: (10.0, 20.0), 7: (50.0, 50.0)},
        {5: (10.2, 20.0)},
        {},
        {5: (10.4, 20.0), 9: (1.0, 1.0)},
    ]
    v = charuco.view(finder(found), [0, 1, 2, 3])
    assert v["frames"] == 4 and v["corner_ids"] == [5] and v["pixels"] == [[10.2, 20.0]]
    assert v["jitter_px"][0] == pytest.approx(math.sqrt(0.08 / 3), abs=1e-4)


def test_a_rendered_view_is_detected_where_the_board_projects(chain, synthetic):
    station = synthetic.Station(chain, seed=2)
    board = charuco.Board.from_record(synthetic.BOARD)
    detector = board.detector()  # also checks OpenCV's corner layout against Board.corners
    for role in ("front", "left"):
        cam = ex.inverse(station.camera(role, station.sample_q("left")))
        ids, px = charuco.detect(detector, synthetic.render(cam))
        truth = ex.project(np.array(synthetic.K), cam, station.corners[ids])
        assert len(ids) >= 18 and np.abs(px - truth).max() < 0.7


def test_observe_reads_a_recording_and_skips_a_view_without_the_board(tmp_path, chain, synthetic):
    import cv2

    station = synthetic.Station(chain, seed=3)
    rows = [r for r in station.captures((("fit", 2),)) if r["arm"] == "left"]
    folder = station.write_recording(tmp_path / "rec", rows)
    blank = folder / "frames" / rows[1]["label"] / "left-00-rgb.png"
    cv2.imwrite(str(blank), np.full((480, 640), 110, np.uint8))
    board_file = synthetic.ROOT / "stations/piper_dual/charuco_a4_7x5_36mm.json"
    obs = charuco.observe([folder], board_file)
    assert obs["spec"] == charuco.OBSERVATIONS_SPEC and list(obs["boards"]) == ["A"]
    assert obs["boards"]["A"]["squares_x"] == 7 and len(obs["boards_sha256"]) == 64
    assert len(obs["views"][0]["corners"]["A"]["ids"]) >= 18
    assert [(v["label"], v["camera"]) for v in obs["views"]] == [
        (rows[0]["label"], "front"),
        (rows[0]["label"], "left"),
        (rows[1]["label"], "front"),
    ]
    assert obs["skipped"] == [
        {"session": "rec", "label": rows[1]["label"], "kind": "fit", "camera": "left", "corners": 0}
    ]
    assert obs["cameras"]["left"]["K"] == synthetic.K and "serial" not in json.dumps(obs)
    assert obs["views"][0]["image"] == f"frames/{rows[0]['label']}/front-00-rgb.png"
    assert obs["views"][1]["q_rad"] == rows[0]["q_rad"]


def grazing(synthetic, centre, incidence_deg: float, distance: float) -> np.ndarray:
    """Camera-from-world pose of a camera looking at ``centre`` from ``incidence_deg`` off the
    board's normal."""
    a = math.radians(incidence_deg)
    eye = centre + distance * np.array([0.0, -math.sin(a), math.cos(a)])
    return ex.inverse(synthetic.look_at(eye, centre))


def test_incidence_is_the_angle_between_the_line_of_sight_and_the_board_normal(synthetic):
    board = charuco.Board.from_record(synthetic.BOARD)
    corners = ex.world_corners(synthetic.BOARD)
    kmat, ids = np.array(synthetic.K), np.arange(len(corners))
    for angle in (5.0, 30.0, 60.0, 75.0):
        cam = grazing(synthetic, corners.mean(axis=0), angle, 0.5)
        seen = charuco.incidence_deg(board, kmat, ids, ex.project(kmat, cam, corners))
        assert seen == pytest.approx(angle, abs=0.1)
    # From the corners detected in a rendered view, a part of the board is enough.
    cam = grazing(synthetic, corners.mean(axis=0), 60.0, 0.42)
    ids, px = charuco.detect(board.detector(), synthetic.render(cam))
    assert len(ids) >= charuco.MIN_CORNERS
    assert charuco.incidence_deg(board, kmat, ids, px) == pytest.approx(60.0, abs=2.0)


def test_observe_leaves_out_a_board_seen_too_obliquely(tmp_path, chain, synthetic):
    import cv2

    station = synthetic.Station(chain, seed=3)
    rows = [r for r in station.captures((("fit", 2),)) if r["arm"] == "left"]
    folder = station.write_recording(tmp_path / "rec", rows)
    cam = grazing(synthetic, station.corners.mean(axis=0), 70.0, 0.30)
    oblique = folder / "frames" / rows[1]["label"] / "left-00-rgb.png"
    cv2.imwrite(str(oblique), synthetic.render(cam))
    board_file = synthetic.ROOT / "stations/piper_dual/charuco_a4_7x5_36mm.json"
    obs = charuco.observe([folder], board_file)
    assert obs["max_incidence_deg"] == charuco.MAX_INCIDENCE_DEG == 65.0
    [left_out] = obs["oblique"]
    where = {"session": "rec", "label": rows[1]["label"], "kind": "fit", "camera": "left"}
    assert {k: left_out[k] for k in where} == where and left_out["board"] == "A"
    assert left_out["corners"] >= charuco.MIN_CORNERS  # found, but not used
    assert 67.0 < left_out["incidence_deg"] < 72.0
    assert obs["skipped"] == [{**where, "corners": left_out["corners"]}]
    used = [(v["label"], v["camera"]) for v in obs["views"]]
    assert (rows[1]["label"], "left") not in used and (rows[1]["label"], "front") in used
    assert (rows[0]["label"], "left") in used  # a view at an ordinary angle is kept


def test_the_boards_of_a_set_have_their_own_marker_ids(synthetic):
    boards = charuco.BoardSet.load(synthetic.BOARD_SET)
    assert list(boards.boards) == ["A", "B", "C", "D"]
    assert [b.first_marker_id for b in boards.boards.values()] == [0, 17, 34, 51]
    assert list(boards.boards["B"].marker_ids()) == list(range(17, 34))
    assert boards.record()["D"]["first_marker_id"] == 51
    single = charuco.BoardSet.load(synthetic.ROOT / "stations/piper_dual/charuco_a4_7x5_36mm.json")
    assert list(single.boards) == ["A"] and single.boards["A"].first_marker_id == 0
    clash = dataclasses.replace(boards.boards["B"], first_marker_id=10)
    with pytest.raises(ValueError, match="share marker ids"):
        charuco.BoardSet({"A": boards.boards["A"], "X": clash})
    beyond = dataclasses.replace(boards.boards["B"], first_marker_id=90)
    with pytest.raises(ValueError, match="has no marker 106"):
        beyond.detector()


def test_a_board_printed_stretched_has_a_square_length_along_each_axis(synthetic):
    plain = charuco.Board.from_record(synthetic.BOARD)
    assert plain.pitch == (0.036, 0.036) and "square_length_y_m" not in plain.record()
    board = charuco.Board.from_record({**synthetic.BOARD, "square_length_y_m": 0.0355})
    assert board.pitch == (0.036, 0.0355) and board.record()["square_length_y_m"] == 0.0355
    assert charuco.Board.from_record(board.record()) == board
    corners = board.corners()
    assert corners[1] - corners[0] == pytest.approx([0.036, 0.0, 0.0])  # along x
    assert corners[6] - corners[0] == pytest.approx([0.0, 0.0355, 0.0])  # along y
    board.detector()  # OpenCV's own layout stays square: it finds corners, it does not place them


def test_several_boards_in_one_image_are_each_found_where_they_lie(chain, synthetic):
    boards = charuco.BoardSet.load(synthetic.BOARD_SET)
    placed = {"A": (0.0, 0.43), "B": (-0.27, 0.50), "D": (0.27, 0.50)}  # C is not on the table
    scene = SyntheticStation(chain, synthetic.STATION_JSON, boards, placed)
    image = scene.render("front")
    found = charuco.board_views(boards.detectors(), [image, image])
    counts = {name: len(v["corner_ids"]) for name, v in found.items()}
    assert counts["C"] == 0 and all(counts[name] >= 20 for name in placed), counts
    cam = ex.inverse(scene.camera_pose("front"))
    for name in placed:
        ids, px = found[name]["corner_ids"], np.array(found[name]["pixels"])
        truth = ex.project(scene.kmat, cam, scene.board_corners[name][ids])
        assert np.sqrt(np.mean(np.sum((px - truth) ** 2, axis=1))) < 0.5, name


def test_a_small_far_board_is_found_whole_thanks_to_marker_refinement(chain, synthetic):
    import cv2

    boards = charuco.BoardSet.load(synthetic.BOARD_SET)
    far = boards.boards["B"]
    for y in (0.84, 0.90):  # about 1.1 m from the front camera: a square is under 20 px wide
        placed = {"A": (0.0, 0.42), "B": (0.0, y)}
        scene = SyntheticStation(chain, synthetic.STATION_JSON, boards, placed)
        image = scene.render("front")
        plain = len(charuco.detect(cv2.aruco.CharucoDetector(far.cv_board()), image)[0])
        ids, px = charuco.detect(far.detector(), image)
        assert plain < 20 <= len(ids), (y, plain, len(ids))
        cam = ex.inverse(scene.camera_pose("front"))
        truth = ex.project(scene.kmat, cam, scene.board_corners["B"][ids])
        assert np.abs(px - truth).max() < 1.0, y


def test_one_board_files_of_the_first_version_are_read_as_board_a(chain, synthetic):
    old = synthetic.Station(chain, seed=13).observations()
    assert old["spec"] == charuco.OBSERVATIONS_V0 and "corner_ids" in old["views"][0]
    new = charuco.normalise(old)
    assert new["spec"] == charuco.OBSERVATIONS_SPEC and new["boards"] == {"A": old["board"]}
    assert new["views"][0]["corners"]["A"]["ids"] == old["views"][0]["corner_ids"]
    assert "corner_ids" not in new["views"][0] and charuco.normalise(new) is new
    with pytest.raises(ValueError, match="Not a r2s2r"):
        charuco.normalise({"spec": "r2s2r.piper_tour/v0"})
