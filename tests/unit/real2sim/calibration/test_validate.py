"""Validation: reprojection by split, physical checks, the noise floor and the overlays."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from r2s2r.real2sim.calibration import extrinsics as ex
from r2s2r.real2sim.calibration import validate
from r2s2r.real2sim.calibration.charuco import OBSERVATIONS_V0

pytestmark = pytest.mark.fast


def as_drawn(chain, synthetic) -> ex.Calibration:
    """The station drawing exactly, with the vendor camera mount (world = station frame)."""
    drawing = json.loads(synthetic.STATION_JSON.read_text())
    body = chain.frames(np.zeros((1, 6)), (chain.wrist, ex.CAMERA_BODY))
    mount = ex.inverse(body[chain.wrist][0]) @ body[ex.CAMERA_BODY][0]
    mount = mount @ ex.make_pose(ex.OPTICAL_IN_BODY, [0.0, 0.015, 0.0])
    arms = {}
    for side in ex.ARMS:
        a = drawing["arms"][side]
        yaw = ex.rodrigues([0.0, 0.0, math.radians(a["base_yaw_deg"])])
        arms[side] = ex.ArmPose(ex.make_pose(yaw, a["base_xyz"]), mount, np.zeros(6))
    front = synthetic.look_at([0.0, -0.02, 0.7], [0.0, 0.3, 0.0])
    return ex.Calibration(front, arms, {}, {"left": (), "right": ()}, 3.0)


def test_a_station_as_drawn_passes_and_a_tilted_base_does_not(chain, synthetic):
    obs = synthetic.Station(chain, seed=8).observations()
    cal = as_drawn(chain, synthetic)
    report = validate.physical(cal, obs, synthetic.STATION_JSON, chain)
    # The drawing is not a fit of these observations: only its own geometry is judged here.
    drawn = {k: c for k, c in report["checks"].items() if not k.startswith("board_shift")}
    assert len(drawn) == 5 and all(c["within"] for c in drawn.values())
    assert report["checks"]["base_separation_mm"]["value"] == pytest.approx(600.0)
    assert report["info"]["base_yaw_in_station_deg"] == {"left": 90.0, "right": 90.0}
    mount = report["info"]["hand_eye_vs_vendor_mount"]["left"]
    assert mount["optical_origin_in_camera_body_mm"] == [0.0, 15.0, 0.0]
    assert mount["rotation_from_nominal_optical_deg"] == pytest.approx(0.0, abs=1e-6)
    assert report["info"]["front_camera_from_pillar_axis_m"] == pytest.approx(0.04)
    tilt = ex.make_pose(ex.rodrigues([math.radians(2.0), 0.0, 0.0]), [0.0, 0.0, 0.0])
    left = dataclasses.replace(cal.arms["left"], T_world_base=cal.arms["left"].T_world_base @ tilt)
    tilted = dataclasses.replace(cal, arms={**cal.arms, "left": left})
    out = validate.physical(tilted, obs, synthetic.STATION_JSON, chain)
    assert out["checks"]["base_tilt_deg_left"]["value"] == pytest.approx(2.0, abs=1e-3)
    assert not out["checks"]["base_tilt_deg_left"]["within"]
    assert not out["all_within_review_limits"]


def test_the_noise_floor_of_repeated_arrivals():
    def arrival(direction, dx, jitter=0.1):
        pixels = [[10 + dx, 10], [20 + dx, 10], [10 + dx, 20], [20 + dx, 20]]
        return {
            "kind": "repeat",
            "arm": "left",
            "id": "L-R1",
            "of": "L-F01",
            "camera": "left",
            "direction": direction,
            "q_rad": [0.0] * 6,
            "corner_ids": [0, 1, 2, 3],
            "pixels": pixels,
            "jitter_px": [jitter] * 4,
        }

    arrivals = [arrival("+", 1.0), arrival("+", 1.0), arrival("-", -1.0), arrival("-", -1.0)]
    out = validate.noise({"spec": OBSERVATIONS_V0, "board": {}, "views": arrivals})
    (entry,) = out["repeat_arrivals"]
    assert entry["arrivals"] == 4 and entry["corners"] == 4 and entry["joint_scatter_deg"] == 0
    assert entry["pixel_scatter_px"] == pytest.approx(1.0)
    assert entry["direction_offset_px"] == pytest.approx(2.0)
    assert out["frame_jitter"]["left"]["median_px"] == pytest.approx(0.1)
    assert out["frame_jitter"]["front"]["views"] == 0


def test_reprojection_by_split_and_holdout_overlays(tmp_path, chain, synthetic):
    import cv2

    station = synthetic.Station(chain, seed=9)
    rows = station.captures((("fit", 6), ("holdout", 2)))
    folder = station.write_recording(tmp_path / "rec", rows)
    obs = station.observations(captures=rows)
    obs["recordings"] = [{"path": str(folder)}]
    for v in obs["views"]:
        v["session"] = "rec"
    cal = ex.calibrate(obs, chain)
    reproj = validate.reprojection(cal, obs, chain)
    assert reproj["left"]["holdout"]["views"] == 2 and reproj["left"]["holdout"]["rms_px"] < 1e-3
    assert reproj["front"]["repeat"] == {"views": 0, "corners": 0, "per_view": []}
    assert validate.summary(reproj)["right"] == {
        "fit": reproj["right"]["fit"]["rms_px"],
        "holdout": reproj["right"]["holdout"]["rms_px"],
        "repeat": None,
    }
    written = validate.overlays(cal, obs, chain, tmp_path / "overlays")
    assert set(written) == set(ex.ROLES) and len(written["front"]["views"]) == 4
    assert cv2.imread(written["left"]["sheet"]).shape == (240, 640, 3)
    assert cv2.imread(written["front"]["views"][0]).shape == (480, 640, 3)


def test_a_fitted_station_keeps_its_board_still_and_a_moved_board_is_flagged(chain, synthetic):
    obs = synthetic.Station(chain, seed=11).observations()
    still = validate.physical(ex.calibrate(obs, chain), obs, synthetic.STATION_JSON, chain)
    assert still["checks"]["board_shift_px_A"]["value"] < 1e-3
    assert (
        still["info"]["board_centres_in_station_m"]["A"]
        == (still["info"]["board_centre_in_station_m"])
    )
    front = [v for v in obs["views"] if v["camera"] == "front"]
    for v in front[len(front) // 2 :]:  # the board was pushed 4 px to the side half way through
        v["pixels"] = [[u + 4.0, w] for u, w in v["pixels"]]
    moved = validate.physical(ex.calibrate(obs, chain), obs, synthetic.STATION_JSON, chain)
    assert moved["checks"]["board_shift_px_A"]["value"] > 1.5
    assert not moved["checks"]["board_shift_px_A"]["within"]
    assert not moved["all_within_review_limits"]


def test_every_board_is_kept_out_in_turn_and_errors_are_given_in_millimetres(
    chain, synthetic, three_boards
):
    obs = three_boards.observations
    out = validate.cross_board(obs, chain)
    assert set(out) == {"A", "B", "C"}
    for arms in out.values():
        for arm in ex.ARMS:
            assert arms[arm]["views"] >= 3 and arms[arm]["rms_px"] < 1e-3
            assert arms[arm]["shift"]["max_mm"] < 0.01
    cal = ex.calibrate(obs, chain)
    exact = validate.accuracy_mm(cal, obs, chain)
    assert exact["left"]["holdout"]["views"] >= 3 and exact["left"]["fit"]["max_mm"] < 0.01
    assert validate.reprojection(cal, obs, chain)["left"]["fit"]["by_board"]["B"]["corners"] > 0
    # One degree of J2 the readings do not show: the left arm is off by millimetres, the right not.
    shifted = {**obs, "views": [dict(v) for v in obs["views"]]}
    for v in shifted["views"]:
        if v["arm"] == "left":
            v["q_rad"] = [q - math.radians(1.0) * (j == 1) for j, q in enumerate(v["q_rad"])]
    off = validate.accuracy_mm(ex.calibrate(shifted, chain), shifted, chain)
    assert off["left"]["holdout"]["median_mm"] > 0.3 and off["right"]["holdout"]["max_mm"] < 0.01
    kept_out = validate.cross_board(shifted, chain)
    assert max(kept_out[b]["left"]["shift"]["max_mm"] for b in "ABC") > 1.0
    assert validate.cross_board(synthetic.Station(chain, seed=12).observations(), chain) == {}


def test_verdict_classifies_pass_warn_and_fail_and_recommendations(chain, synthetic):
    obs = synthetic.Station(chain, seed=14).observations()
    cal_fit = ex.calibrate(obs, chain)
    reproj = validate.reprojection(cal_fit, obs, chain)
    acc = validate.accuracy_mm(cal_fit, obs, chain)
    # Use the station drawing for nominal physical geometry + zero-error fit metrics -> PASS.
    phys = validate.physical(as_drawn(chain, synthetic), obs, synthetic.STATION_JSON, chain)
    for k, chk in phys["checks"].items():
        if k.startswith("board_shift_px_"):
            chk["value"] = 0.05
            chk["within"] = True
    phys["all_within_review_limits"] = True
    report = {
        "models": {
            "rigid": {
                "summary": validate.summary(reproj),
                "accuracy_mm": acc,
                "physical": phys,
            }
        }
    }
    ok = validate.verdict(report)
    assert ok["status"] == "PASS" and ok["failures"] == [] and ok["warnings"] == []
    assert "translation_from_nominal_mm" in phys["info"]["hand_eye_vs_vendor_mount"]["left"]

    # Large candidate offset improvement (>=30%) triggers WARN + actionable recommendation
    warn_report = json.loads(json.dumps(report))
    warn_report["models"]["rigid"]["accuracy_mm"]["left"]["holdout"]["median_mm"] = 6.0
    warn_report["models"]["candidate"] = {
        "joint_offsets_deg": {"left": [0.0, 1.4, -1.5, 0.0, 0.0, 0.0], "right": [0.0] * 6},
        "summary": validate.summary(reproj),
        "accuracy_mm": {
            "left": {"holdout": {"median_mm": 2.4}},
            "right": {"holdout": {"median_mm": 0.1}},
        },
        "physical": phys,
    }
    warned = validate.verdict(warn_report)
    assert warned["status"] == "WARN"
    assert any("60%" in msg or "offset" in msg.lower() for msg in warned["warnings"])
    assert any(
        "zero" in rec.lower() or "candidate" in rec.lower() for rec in warned["recommendations"]
    )

    # Board shift triggers FAIL
    fail_report = json.loads(json.dumps(report))
    fail_report["models"]["rigid"]["physical"]["checks"]["board_shift_px_A"]["within"] = False
    fail_report["models"]["rigid"]["physical"]["checks"]["board_shift_px_A"]["value"] = 4.2
    failed = validate.verdict(fail_report)
    assert failed["status"] == "FAIL"
    assert any("board_shift_px_A" in f for f in failed["failures"])
    assert len(failed["out_of_review_limits"]) == 1


def test_urdf_self_check_projects_distal_collision_geometry_and_skips_when_absent(
    tmp_path, chain, synthetic
):
    urdf = synthetic.STATION_JSON.parents[2] / "tests/fixtures/piper_like_d435.urdf"
    station = synthetic.Station(chain, seed=15)
    rows = station.captures((("fit", 5), ("holdout", 2)))
    folder = station.write_recording(tmp_path / "rec", rows)
    obs = station.observations(captures=rows)
    obs["recordings"] = [{"path": str(folder)}]
    for v in obs["views"]:
        v["session"] = "rec"
    cal = ex.calibrate(obs, chain)

    # Synthetic fixture has no distal movable links below wrist -> graceful empty check
    no_distal = validate.urdf_self_check(cal, obs, urdf, chain, tmp_path / "ov_empty")
    assert no_distal["distal_links"] == []
    assert no_distal["distal_max_reach_mm"] is None

    # Append a box finger link below the wrist so it sits inside the wrist camera field of view.
    urdf_text = urdf.read_text(encoding="utf-8")
    extra = """
  <link name="test_finger">
    <collision>
      <origin xyz="0 0 0.12" rpy="0 0 0"/>
      <geometry><box size="0.03 0.02 0.08"/></geometry>
    </collision>
  </link>
  <joint name="test_finger_slide" type="prismatic">
    <parent link="link6"/>
    <child link="test_finger"/>
    <origin xyz="0 0 0.02" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="0.0" upper="0.03" effort="10" velocity="1"/>
  </joint>
</robot>
"""
    urdf_with_finger = tmp_path / "arm_with_finger.urdf"
    urdf_with_finger.write_text(urdf_text.replace("</robot>", extra), encoding="utf-8")
    checked = validate.urdf_self_check(cal, obs, urdf_with_finger, chain, tmp_path / "ov_finger")
    assert checked["distal_links"] == ["test_finger"]
    assert checked["distal_max_z_from_wrist_mm"] == pytest.approx(180.0, abs=0.5)
    for arm in ex.ARMS:
        assert checked["arms"][arm]["meshes_available"] is True
        assert checked["arms"][arm]["projected_pixels"] > 0
        assert (tmp_path / "ov_finger" / f"urdf_self_check_{arm}.png").is_file()
