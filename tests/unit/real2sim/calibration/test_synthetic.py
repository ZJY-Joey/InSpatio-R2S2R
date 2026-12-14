"""The synthetic station: its images show the board exactly where its known poses put it."""

from __future__ import annotations

import numpy as np
import pytest

from r2s2r.real2sim.calibration import charuco, tour
from r2s2r.real2sim.calibration import extrinsics as ex
from r2s2r.real2sim.calibration.synthetic import SyntheticStation

pytestmark = pytest.mark.fast


@pytest.fixture(scope="module")
def views(synthetic):
    """Planned left-arm views of the default target, where the board will lie."""
    plan = tour.plan_tours(
        synthetic.ROOT / "tests/fixtures/piper_like_d435.urdf",
        synthetic.STATION_JSON,
        sides=("left",),
        n_views=3,
        seed=2,
    )
    return [w["q_rad"] for w in plan["arms"]["left"]["route"] if w["kind"] == "view"]


def test_detected_corners_match_the_projection_of_the_known_poses(chain, synthetic, views):
    board = charuco.Board.from_record(synthetic.BOARD)
    scene = SyntheticStation(chain, synthetic.STATION_JSON, board, tour.ViewSpec().look_at)
    detector = board.detector()
    shots = [("front", None)] + [("left", q) for q in views]
    for role, q in shots:
        ids, px = charuco.detect(detector, scene.render(role, q))
        assert len(ids) >= 12, role
        truth = ex.project(scene.kmat, ex.inverse(scene.camera_pose(role, q)), scene.corners[ids])
        assert np.sqrt(np.mean(np.sum((px - truth) ** 2, axis=1))) < 0.5, role


def test_the_scene_follows_the_station_file_and_hides_a_board_behind_the_camera(chain, synthetic):
    board = charuco.Board.from_record(synthetic.BOARD)
    scene = SyntheticStation(chain, synthetic.STATION_JSON, board, (0.1, 0.4, 0.0))
    truth = scene.truth()
    centre = scene.station_from_world @ np.append(scene.corners.mean(axis=0), 1.0)
    assert centre[:3] == pytest.approx([0.1, 0.4, 0.0])
    left, right = (truth["T_world_base"][s][:3, 3] for s in ("left", "right"))
    assert np.linalg.norm(right - left) == pytest.approx(0.60)
    assert scene.intrinsics()["front"]["D"] == [0.0] * 5
    away = ex.look_at([0.0, 0.0, 0.5], [0.0, -1.0, 0.5])  # facing away from the table
    scene.front = ex.inverse(scene.station_from_world) @ away
    assert np.all(scene.render("front") == 110)


def test_several_boards_lie_where_they_were_put_and_all_show_in_the_front_view(chain, synthetic):
    boards = charuco.BoardSet.load(synthetic.BOARD_SET)
    placed = {"B": (-0.2, 0.5), "A": (0.1, 0.42)}  # the first one placed is the world frame
    scene = SyntheticStation(chain, synthetic.STATION_JSON, boards, placed)
    assert list(scene.boards) == ["B", "A"] and np.array_equal(scene.layout["B"], np.eye(4))
    for name, (x, y) in placed.items():
        centre = scene.station_from_world @ np.append(scene.board_corners[name].mean(axis=0), 1.0)
        assert centre[:3] == pytest.approx([x, y, 0.0], abs=1e-12), name
    assert scene.layout["A"][:3, :3] == pytest.approx(ex.rodrigues([0, 0, np.radians(20.0)]))
    assert set(scene.truth()["layout"]) == {"A", "B"}
    image = scene.render("front")
    for name in placed:
        ids, _ = charuco.detect(boards.boards[name].detector(), image)
        assert len(ids) == 24, name
