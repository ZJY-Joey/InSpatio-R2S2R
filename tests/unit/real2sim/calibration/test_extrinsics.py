"""Station extrinsics: closed-form starts, the robust fit, offset selection, the contract."""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from r2s2r.real2sim.calibration import extrinsics as ex

pytestmark = pytest.mark.fast


def pose_error(truth, fitted) -> tuple[float, float]:
    d = ex.inverse(truth) @ fitted
    return float(np.linalg.norm(d[:3, 3]) * 1e3), ex.angle_deg(d[:3, :3])


def holdout_rms(cal, obs, chain, arm) -> float:
    views = ex.camera_views(obs, arm, ("holdout",))
    e = np.linalg.norm(cal.residuals(arm, views, np.array(obs["cameras"][arm]["K"]), chain), axis=1)
    return float(np.sqrt(np.mean(e**2)))


def test_closed_form_starts_are_exact_without_noise(chain, synthetic):
    station = synthetic.Station(chain, seed=4)
    kmat = np.array(synthetic.K)
    cam = ex.inverse(station.front)
    pixels = ex.project(kmat, cam, station.corners)
    np.testing.assert_allclose(ex.plane_pose(kmat, station.corners, pixels), cam, atol=1e-9)
    arm = station.arms["left"]
    qs = np.array([station.sample_q("left") for _ in range(6)])
    base_wrists = chain.frames(qs, (chain.wrist,))[chain.wrist]
    base, wrist_cam = ex.robot_world_hand_eye(arm.cameras(chain, qs), base_wrists)
    np.testing.assert_allclose(base, arm.T_world_base, atol=1e-9)
    np.testing.assert_allclose(wrist_cam, arm.T_wrist_camera, atol=1e-9)


def test_quaternions_match_their_rotations():
    for w in ([0.0, 0.0, 0.0], [0.3, -0.2, 0.1], [math.pi - 1e-3, 0.0, 0.0], [0.0, 2.5, -1.0]):
        theta = np.linalg.norm(w)
        axis = np.asarray(w) / theta if theta else np.zeros(3)
        expected = np.append(math.sin(theta / 2) * axis, math.cos(theta / 2))
        np.testing.assert_allclose(ex.quaternion_xyzw(ex.rodrigues(w)), expected, atol=1e-9)


def test_the_rigid_station_is_recovered_from_noisy_corners(chain, synthetic):
    station = synthetic.Station(chain, seed=5)
    obs = station.observations(noise_px=0.2)
    cal = ex.calibrate(obs, chain)
    assert all(f["converged"] for f in cal.fit.values())
    pairs = [(station.front, cal.T_world_front)]
    for arm in ex.ARMS:
        pairs.append((station.arms[arm].T_world_base, cal.arms[arm].T_world_base))
        pairs.append((station.arms[arm].T_wrist_camera, cal.arms[arm].T_wrist_camera))
    for truth, fitted in pairs:
        mm, deg = pose_error(truth, fitted)
        assert mm < 1.5 and deg < 0.1
    assert holdout_rms(cal, obs, chain, "left") < 0.4


def test_holdout_and_repeat_captures_never_reach_the_fit(chain, synthetic):
    obs = synthetic.Station(chain, seed=6).observations(noise_px=0.2)
    moved = copy.deepcopy(obs)
    for v in moved["views"]:
        if v["kind"] in ("holdout", "repeat"):
            v["pixels"] = (np.array(v["pixels"]) + 40.0).tolist()
            v["q_rad"] = (np.array(v["q_rad"]) + 0.1).tolist()
    a, b = ex.calibrate(obs, chain), ex.calibrate(moved, chain)
    np.testing.assert_array_equal(a.T_world_front, b.T_world_front)
    for arm in ex.ARMS:
        np.testing.assert_array_equal(a.arms[arm].T_world_base, b.arms[arm].T_world_base)
        np.testing.assert_array_equal(a.arms[arm].T_wrist_camera, b.arms[arm].T_wrist_camera)
    small = ((), (1,))
    cv = ex.cross_validate(obs, chain, candidates=small)
    assert cv == ex.cross_validate(moved, chain, candidates=small)


def test_a_static_joint_offset_is_chosen_by_cross_validation_and_recovered(chain, synthetic):
    station = synthetic.Station(chain, offsets_deg={"left": [0, 1.5, 0, 0, 0, 0]}, seed=1)
    obs = station.observations(noise_px=0.1)
    chosen = ex.choose_offsets(ex.cross_validate(obs, chain))
    assert chosen == {"left": (1,), "right": ()}
    cal = ex.calibrate(obs, chain, offsets=chosen)
    assert math.degrees(cal.arms["left"].offsets[1]) == pytest.approx(1.5, abs=0.1)
    assert not cal.arms["right"].offsets.any()
    rigid = ex.calibrate(obs, chain)
    assert holdout_rms(cal, obs, chain, "left") < 0.3 < holdout_rms(rigid, obs, chain, "left")


def test_choose_offsets_prefers_fewer_offsets_within_the_tolerance():
    cv = {
        "arms": {
            "left": {
                "rigid": {"joints": [], "rms_px": 6.0},
                "offsets J2": {"joints": [2], "rms_px": 5.0},
                "offsets J2,J3,J4,J5": {"joints": [2, 3, 4, 5], "rms_px": 4.95},
            },
            "right": {
                "rigid": {"joints": [], "rms_px": 3.0},
                "offsets J2": {"joints": [2], "rms_px": 3.1},
            },
        }
    }
    assert ex.choose_offsets(cv) == {"left": (1,), "right": ()}


def test_intrinsics_pass_through_and_distortion_is_refused(chain, synthetic):
    obs = synthetic.Station(chain, seed=7).observations()
    cal = ex.calibrate(obs, chain)
    rec = json.loads(json.dumps(ex.record(cal, obs, {"note": "test"})))
    assert rec["spec"] == ex.CALIBRATION_SPEC and rec["model"] == {
        "left": "rigid",
        "right": "rigid",
    }
    for role in ex.ROLES:
        assert rec["cameras"][role]["intrinsics"] == obs["cameras"][role]
    np.testing.assert_allclose(
        rec["arms"]["left"]["T_world_base"]["matrix"], cal.arms["left"].T_world_base, atol=1e-8
    )
    assert rec["fit"]["splits"]["not_fitted"] == ["holdout", "repeat"]
    obs["cameras"]["left"]["D"] = [0.01, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="distortion"):
        ex.calibrate(obs, chain)


def test_offset_candidates_follow_the_number_of_joints():
    assert ex.offset_candidates(6) == ((), (1,), (1, 2), (1, 2, 3, 4))
    assert ex.offset_candidates(4) == ((), (1,), (1, 2))
    assert ex.offset_candidates(7)[-1] == (1, 2, 3, 4, 5)


def test_captures_with_another_joint_count_than_the_description_are_refused(chain, synthetic):
    obs = synthetic.Station(chain, seed=5).observations()
    for v in obs["views"]:
        v["q_rad"] = [*v["q_rad"], 0.0]
    with pytest.raises(ValueError, match="7 joint angles per capture"):
        ex.calibrate(obs, chain)


def test_the_record_says_which_calibration_is_the_default(chain, synthetic):
    obs = synthetic.Station(chain, seed=6).observations(noise_px=0.1)
    rigid = ex.record(ex.calibrate(obs, chain), obs, {})
    assert rigid["use"] == ex.USE["default"] and "T_link6_camera" in rigid["cameras"]["left"]
    offsets = ex.record(ex.calibrate(obs, chain, offsets={"left": (1,)}), obs, {})
    assert offsets["use"] == ex.USE["diagnostic"] and "never write" in offsets["use"]


def test_several_boards_are_placed_by_the_front_camera_and_the_arms_fitted_to_them(
    chain, three_boards
):
    scene, obs = three_boards.scene, three_boards.observations
    truth = scene.truth()
    cal = ex.calibrate(obs, chain)
    assert cal.boards == ("A", "B", "C") and np.array_equal(cal.layout[0], np.eye(4))
    for name, pose in zip(cal.boards, cal.layout, strict=True):
        mm, deg = pose_error(truth["layout"][name], pose)
        assert mm < 1e-3 and deg < 1e-4, name
        assert abs(pose[2, 3]) == 0.0 and pose[2, 2] == 1.0  # flat on the table
    assert pose_error(truth["T_world_front"], cal.T_world_front)[0] < 1e-3
    for arm in ex.ARMS:
        assert pose_error(truth["T_world_base"][arm], cal.arms[arm].T_world_base)[0] < 1e-3
        assert pose_error(truth["T_wrist_camera"], cal.arms[arm].T_wrist_camera)[0] < 1e-3
        seen = set(cal.views(obs, arm, ex.FIT_KINDS).board.tolist())
        assert seen == {0, 1, 2}  # every arm looked at every board
    placed = ex.record(cal, obs, {})["boards"]
    assert list(placed) == ["A", "B", "C"] and placed["B"]["heading_deg"] == pytest.approx(20.0)
    centre = scene.board_corners["C"].mean(axis=0)
    assert placed["C"]["centre_world_m"] == pytest.approx(centre.tolist(), abs=1e-6)


def test_a_board_kept_out_of_the_arms_fits_is_still_placed_and_then_predicted(chain, three_boards):
    obs = three_boards.observations
    full, without = ex.calibrate(obs, chain), ex.calibrate(obs, chain, without="C")
    assert np.array_equal(without.layout, full.layout)  # the front camera alone lays the boards
    for arm in ex.ARMS:
        assert without.fit[arm]["corners"] < full.fit[arm]["corners"]
        fitted = ex.camera_views(obs, arm, ex.FIT_KINDS, without.boards, ["A", "B"])
        assert without.fit[arm]["corners"] == len(fitted.ids) and 2 not in fitted.board
        kept_out = without.views(obs, arm, (*ex.FIT_KINDS, "holdout"), ["C"])
        kmat = np.array(obs["cameras"][arm]["K"])
        e = np.linalg.norm(without.residuals(arm, kept_out, kmat, chain), axis=1)
        assert len(kept_out) >= 3 and set(kept_out.board.tolist()) == {2} and e.max() < 1e-3


def test_only_boards_the_front_camera_saw_are_used(chain, three_boards):
    obs = three_boards.observations
    hidden = {**obs, "views": []}
    for v in obs["views"]:
        corners = {
            n: c for n, c in v["corners"].items() if not (v["camera"] == "front" and n == "B")
        }
        hidden["views"].append({**v, "corners": corners})
    assert ex.board_names(hidden) == ("A", "C")
    cal = ex.calibrate(hidden, chain)
    assert cal.boards == ("A", "C") and len(cal.layout) == 2
    assert set(cal.views(hidden, "left", ex.FIT_KINDS).board.tolist()) <= {0, 1}
