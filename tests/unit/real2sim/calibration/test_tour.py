"""Calibration tours: kinematics, clearance checks and the planned routes (no robot)."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from r2s2r.real2sim.calibration import tour

pytestmark = pytest.mark.fast

ROOT = Path(__file__).resolve().parents[4]
URDF = ROOT / "tests/fixtures/piper_like_d435.urdf"
STATION = ROOT / "stations/piper_dual/station.json"


@pytest.fixture(scope="module")
def chain():
    return tour.Chain.load(URDF)


@pytest.fixture(scope="module")
def station():
    return tour.Station.load(STATION)


@pytest.fixture(scope="module")
def plan():
    return tour.plan_tours(URDF, STATION, n_views=6, seed=3)


def test_the_arm_reaches_along_its_base_x_axis_and_the_camera_looks_ahead(chain):
    lift = np.radians([0, 35, -20, 0, 0, 0])
    f = chain.frames(np.vstack([np.zeros(6), lift]), ("gripper_base", tour.CAMERA_LINK))
    home_hand, lift_hand = f["gripper_base"][:, :3, 3]
    assert home_hand[0] > 0.03 and lift_hand[0] > home_hand[0] + 0.05  # lifting reaches forward
    axis = f[tour.CAMERA_LINK][:, :3, 0]
    assert np.all(axis[:, 0] > 0.8) and np.all(axis[:, 2] < 0)  # forward and slightly down
    assert chain.limits.shape == (6, 2) and chain.limits[1, 0] == 0.0 and chain.limits[2, 1] == 0.0


def test_station_places_both_arms_facing_forward_0_6_m_apart(chain, station):
    left, right = station.bases["left"], station.bases["right"]
    assert right[0, 3] - left[0, 3] == pytest.approx(0.60)
    for base in (left, right):
        assert base[:3, 0] @ np.array([0.0, 1.0, 0.0]) == pytest.approx(1.0)  # base x is forward


def test_clearance_flags_the_pillar_the_table_and_the_other_arm(chain, station):
    checker = tour.Checker(station, "left", chain)
    lift = station.lift[None]
    assert checker.clearance(lift)[0] > 0.0
    # J1 turned toward the middle and the arm stretched low: into the pillar or onto the table.
    reach = np.radians([[-60, 70, -40, 0, 30, 0], [0, 100, -10, 0, 60, 0]])
    terms = checker.terms(reach, relaxed=False)
    assert terms["table"][1] < 0.0 or terms["pillar"][1] < 0.0
    # The home pose sits inside the coarse self margin; next to home it is allowed, never worse.
    assert checker.terms(station.home[None], relaxed=False)["own"][0] < 0.0
    assert checker.free(station.home[None], relaxed=True)[0]
    assert checker.segment_free(station.home, station.lift, relaxed=True)


def test_planned_tours_start_and_end_at_home_and_every_move_is_clear(plan, chain, station):
    assert plan["spec"] == tour.PLAN_SPEC
    for side, arm in plan["arms"].items():
        route = arm["route"]
        assert arm["start_rad"] == [0.0] * 6
        assert route[0]["kind"] == "lift" and route[-1] == {
            **route[-1],
            "kind": "home",
            "stop": True,
        }
        assert arm["views"] == 6 and all(
            w["stop"] == (w["kind"] in ("view", "home")) for w in route
        )
        checker = tour.Checker(station, side, chain)
        points = [np.array(arm["start_rad"])] + [np.array(w["q_rad"]) for w in route]
        for k, (a, b) in enumerate(itertools.pairwise(points)):
            relaxed = k in (0, len(points) - 2)
            assert checker.segment_free(a, b, relaxed=relaxed), (side, k)
        views = np.array([w["q_rad"] for w in route if w["kind"] == "view"])
        pos, axis = checker.arm.camera(views)
        to_target = np.array(tour.ViewSpec().look_at) - pos
        cos = np.einsum("ij,ij->i", axis, to_target) / np.linalg.norm(to_target, axis=1)
        assert np.all(cos >= math.cos(math.radians(tour.ViewSpec().max_off_axis_deg)) - 1e-9)
        assert np.all(np.abs(views[:, [3, 5]]) <= math.radians(tour.ROLL_JOINTS_DEG) + 1e-9)


def test_views_look_down_at_their_target_at_35_deg_below_the_horizontal_or_more(
    plan, chain, station
):
    spec = tour.ViewSpec()
    assert spec.min_down == pytest.approx(math.sin(math.radians(35.0)), abs=1e-3)
    for side, arm in plan["arms"].items():
        views = np.array([w["q_rad"] for w in arm["route"] if w["kind"] == "view"])
        pos, axis = tour.Checker(station, side, chain).arm.camera(views)
        sight = np.array(spec.look_at) - pos
        sight /= np.linalg.norm(sight, axis=1, keepdims=True)
        assert np.all(-axis[:, 2] >= spec.min_down - 1e-9), side
        # The line of sight too: a board on the table is seen at 55 deg from its normal or less.
        assert np.degrees(np.arccos(-sight[:, 2])).max() <= 55.0 + 1e-3, side


def test_several_targets_share_the_views_and_an_arm_leaves_out_a_board_it_cannot_view():
    near, far_left = ("A", (0.0, 0.43)), ("B", (-0.62, 0.45))
    plan = tour.plan_tours(URDF, STATION, n_views=6, seed=3, n_holdout=2, targets=[near, far_left])
    assert plan["params"]["targets"] == [
        {"board": "A", "look_at": [0.0, 0.43, 0.0]},
        {"board": "B", "look_at": [-0.62, 0.45, 0.0]},
    ]
    left, right = plan["arms"]["left"], plan["arms"]["right"]
    assert left["views_by_target"] == {"A": 3, "B": 3} and left["out_of_view"] == []
    assert right["views_by_target"] == {"A": 6} and right["out_of_view"] == ["B"]
    for arm in (left, right):
        views = [w for w in arm["route"] if w["kind"] == "view"]
        assert len(views) == 6 and sum(w["capture"] == "holdout" for w in views) == 2
        assert {w["target"] for w in views} == set(arm["views_by_target"])
    # Each view of the left arm aims at its own target.
    checker = tour.Checker(tour.Station.load(STATION), "left", tour.Chain.load(URDF))
    points = {name: np.array([*xy, 0.0]) for name, xy in (near, far_left)}
    for w in (w for w in left["route"] if w["kind"] == "view"):
        pos, axis = checker.arm.camera(np.array([w["q_rad"]]))
        sight = points[w["target"]] - pos[0]
        off_axis = math.degrees(math.acos(axis[0] @ sight / np.linalg.norm(sight)))
        assert off_axis <= tour.ViewSpec().max_off_axis_deg + 1e-6
    with pytest.raises(ValueError, match="right wrist camera can view none of the targets"):
        beyond = [far_left, ("C", (-0.70, 0.50))]
        tour.plan_tours(URDF, STATION, sides=("right",), n_views=6, seed=3, targets=beyond)
    with pytest.raises(ValueError, match="4 targets need at least as many views"):
        four = [near, far_left, ("C", (0.27, 0.50)), ("D", (0.0, 0.62))]
        tour.plan_tours(URDF, STATION, n_views=3, seed=3, targets=four)


def test_tours_are_reproducible_from_their_seed(plan):
    again = tour.plan_tours(URDF, STATION, n_views=6, seed=3)
    assert json.dumps(again, sort_keys=True) == json.dumps(plan, sort_keys=True)
    other = tour.plan_tours(URDF, STATION, n_views=6, seed=4)
    assert other["arms"]["left"]["route"] != plan["arms"]["left"]["route"]


def test_a_description_without_the_wrist_camera_is_refused(tmp_path):
    text = URDF.read_text()
    start = text.index('<joint name="camera_link_joint"')
    end = text.index("</joint>", start) + len("</joint>")
    broken = tmp_path / "no_camera.urdf"
    broken.write_text(text[:start] + text[end:])
    with pytest.raises(ValueError, match="D435"):
        tour.Chain.load(broken)


def test_the_arm_joints_and_the_wrist_link_come_from_the_description(chain, tmp_path):
    assert chain.joints == tuple(f"joint{j}" for j in range(1, 7)) and chain.wrist == "link6"
    assert chain.dof == 6
    # One more revolute joint between link6 and the gripper: seven joints, wrist link7.
    joint7 = (
        '<link name="link7"/><joint name="joint7" type="revolute">'
        '<parent link="link6"/><child link="link7"/><origin xyz="0 0 0.01" rpy="0 0 0"/>'
        '<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>'
    )
    text = URDF.read_text().replace(
        '<parent link="link6"/><child link="gripper_base"/>',
        '<parent link="link7"/><child link="gripper_base"/>',
    )
    seven = tmp_path / "seven.urdf"
    seven.write_text(text.replace("</robot>", joint7 + "</robot>"))
    arm = tour.Chain.load(seven)
    assert arm.dof == 7 and arm.joints[-1] == "joint7" and arm.wrist == "link7"
    assert arm.limits[-1].tolist() == [-1.0, 1.0]
    six = chain.frames(np.zeros((1, 6)), (tour.CAMERA_LINK,))[tour.CAMERA_LINK]
    turned = arm.frames(np.array([[0, 0, 0, 0, 0, 0, 0.3]]), (tour.CAMERA_LINK,))[tour.CAMERA_LINK]
    assert not np.allclose(six[0, :3, :3], turned[0, :3, :3])  # joint7 turns the camera
    with pytest.raises(ValueError, match="7 joint values expected"):
        arm.frames(np.zeros((1, 6)), ("link7",))


def test_views_are_capture_stops_and_holdout_draws_leave_the_routes_alone(plan):
    held = tour.plan_tours(URDF, STATION, n_views=6, seed=3, n_holdout=2)
    assert held["joints"] == [f"joint{j}" for j in range(1, 7)] and len(held["limits_rad"]) == 6
    for side in ("left", "right"):
        a, b = held["arms"][side], plan["arms"][side]
        assert [w["q_rad"] for w in a["route"]] == [w["q_rad"] for w in b["route"]]
        views = [w for w in a["route"] if w["kind"] == "view"]
        assert [w["id"] for w in views] == [f"{side[0].upper()}-V{k:02d}" for k in range(1, 7)]
        assert sorted(w["capture"] for w in views) == ["fit"] * 4 + ["holdout"] * 2
        assert a["holdout"] == 2 and b["holdout"] == 0
    with pytest.raises(ValueError, match="at least three views to fit"):
        tour.plan_tours(URDF, STATION, n_views=4, seed=3, n_holdout=2)


def test_a_wall_of_the_station_file_keeps_the_whole_arm_on_its_free_side(chain, tmp_path):
    # Without walls the left arm, asked to look at a board in front of it, also comes round
    # from the left. A partition 0.20 m to the left of its base forbids that.
    data = json.loads(STATION.read_text())
    assert "walls" not in data["obstacles"]
    wall = {"name": "left partition", "point_xyz": [-0.50, 0.0, 0.0], "normal_xyz": [2.0, 0, 0]}
    data["obstacles"]["walls"] = [wall]
    data["clearance"]["wall"] = 0.04
    walled = tmp_path / "station.json"
    walled.write_text(json.dumps(data))
    station = tour.Station.load(walled)
    assert station.walls == (tour.Wall("left partition", (-0.50, 0.0, 0.0), (1.0, 0.0, 0.0)),)
    assert station.wall == 0.04 and tour.Station.load(STATION).walls == ()
    board = [("B", (-0.30, 0.50))]

    def outermost(path) -> float:
        """How far left the left arm's collision spheres come anywhere along its tour."""
        plan = tour.plan_tours(URDF, path, sides=("left",), n_views=8, seed=3, targets=board)
        arm, checker = plan["arms"]["left"], tour.Checker(tour.Station.load(path), "left", chain)
        assert arm["views"] == 8
        points = [np.array(arm["start_rad"])] + [np.array(w["q_rad"]) for w in arm["route"]]
        least = np.inf
        for a, b in itertools.pairwise(points):
            steps = np.linspace(0.0, 1.0, int(np.degrees(np.abs(b - a).max())) + 2)[:, None]
            centres = checker.arm.spheres(a + steps * (b - a))
            least = min(least, float((centres[..., 0] - checker.arm.radii).min()))
        return least

    assert outermost(STATION) < -0.50  # through where the partition stands
    assert outermost(walled) >= -0.50 + 0.04 - 1e-9
    checker = tour.Checker(station, "left", chain)
    terms = checker.terms(station.home[None], relaxed=False)
    assert terms["walls"][0] > 0.05 and set(terms) == {"table", "pillar", "walls", "other", "own"}
    bad = {**wall, "normal_xyz": [0, 0, 0]}
    data["obstacles"]["walls"] = [bad]
    walled.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="has no normal"):
        tour.Station.load(walled)
