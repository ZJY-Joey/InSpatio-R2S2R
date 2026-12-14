"""Start poses from RGB on a synthetic station: the front camera's fit, the time windows, and
the wrist camera's refinement before anything touches the object."""

from __future__ import annotations

import numpy as np
import pytest

from r2s2r.real2sim.assembly import registration
from r2s2r.real2sim.assembly import silhouette as sil
from r2s2r.real2sim.assembly.world import GRASP_DEFAULTS

pytestmark = pytest.mark.fast


def front_image(world_parts, world_task, poses: dict, scale: float = 1.0):
    placed = {
        n: sil.place(world_task.objects[n].hull, *pose, 0.0, scale) for n, pose in poses.items()
    }
    return world_parts.draw(world_parts.KMAT, world_parts.FRONT, placed)


def test_the_front_camera_places_every_object_on_the_table(world_parts, world_station, world_task):
    truth = {"alpha": (0.10, 0.30, 0.2), "beta": (-0.18, 0.42, 1.0), "gamma": (0.02, 0.55, 0.7)}
    image = front_image(world_parts, world_task, truth)
    for name, (x, y, yaw) in truth.items():
        found = registration.front_fit(world_station, world_task.objects[name], image, 0)
        assert np.hypot(found["x"] - x, found["y"] - y) < 0.0015  # drawn to whole pixels
        turn = (found["yaw_deg"] - np.degrees(yaw)) % 90
        assert min(turn, 90 - turn) < 1.5 and found["silhouette_rmse_px"] < 1.0
        assert found["scale"] is None and found["size_m"] == pytest.approx([0.05] * 3)


def test_the_front_fit_measures_a_size_when_asked(world_parts, world_station, world_task, tmp_path):
    from r2s2r.real2sim.assembly.world import Task

    image = front_image(world_parts, world_task, {"beta": (0.05, 0.40, 0.4)}, scale=1.2)
    measuring = Task(world_parts.write_task(tmp_path, names=("beta",)))
    item = measuring.objects["beta"]
    object.__setattr__(item, "fit_scale", True)
    found = registration.front_fit(world_station, item, image, 0)
    assert found["scale"] == pytest.approx(1.2, abs=0.03) and found["size_m"][0] == pytest.approx(
        0.06, abs=0.0015
    )
    with pytest.raises(ValueError, match="not visible on the table"):
        registration.front_fit(world_station, world_task.objects["gamma"], image, 0)


def test_closings_start_where_the_command_leaves_its_plateau(world_parts, world_station):
    stamps = np.arange(0.0, 12.0, 0.01)
    opening = np.full(len(stamps), 0.08)
    for start in (3.0, 8.0):  # two closings of 0.3 s, each held for two seconds
        ramp = np.clip((stamps - start) / 0.3, 0.0, 1.0) * (stamps < start + 2.0)
        opening -= 0.05 * ramp
    rows = np.c_[np.zeros((len(stamps), 3)), opening]
    still = np.c_[np.zeros((len(stamps), 3)), np.full(len(stamps), 0.08)]
    log = world_parts.episode_log(
        world_station, {"left": (stamps, still), "right": (stamps, rows)}, {}, 10
    )
    events = registration.gripper_events(log, GRASP_DEFAULTS)
    assert events["left"] == {"closing": [], "opening": []}
    assert events["right"]["closing"] == pytest.approx(
        [3.02, 8.02], abs=0.011
    )  # 2 mm off the plateau
    assert events["right"]["opening"] == pytest.approx([5.0, 10.0], abs=0.011)


def test_a_first_move_needs_growth_that_lasts():
    times = np.arange(10) / 30
    assert registration.first_move([0, 0, 50, 0, 0, 45, 60, 80, 90, 99], times) == pytest.approx(
        5 / 30
    )
    assert (
        registration.first_move([0, 50, 60, 0, 0, 0, 0, 0, 0, 0], times) is None
    )  # two frames only
    assert (
        registration.first_move([0, None, 0, 0, 0, 0, 0, 0, 0, 0], times) is None
    )  # a frame without mask
    assert registration.first_move(None, times) is None


def test_the_fingers_hide_part_of_the_wrist_view(world_station):
    arm, view = world_station.arms["right"], world_station.wrist_view("right")
    wide = registration.finger_mask(arm, view, 0.08, 0)
    narrow = registration.finger_mask(arm, view, 0.02, 0)
    assert wide.shape == (480, 640) and 2000 < wide.sum() < 40000
    spread = [np.ptp(np.nonzero(mask)[1]) for mask in (wide, narrow)]
    assert spread[0] > spread[1] + 40  # the jaws show further apart when open
    assert registration.finger_mask(arm, view, 0.08, 15).sum() > wide.sum()


def test_static_close_ups_before_the_grasp_correct_the_front_estimate(
    world_parts, world_station, world_pair, tmp_path
):
    log, frames, truth = world_parts.viewing_episode(world_station, world_pair)
    record = registration.register(
        world_station, world_pair, log, frames, {}, tmp_path / "evidence"
    )
    assert [(e["arm"], e["object"]) for e in record["events"]] == [("right", "alpha")]
    assert (
        record["events"][0]["closing_s"] == pytest.approx(2.0, abs=0.03)
        and record["support_window"] is None
    )
    alpha = record["objects"]["alpha"]
    assert alpha["cutoff_reason"] == "right gripper starts closing on it"
    assert alpha["cutoff_s"] == pytest.approx(1.8, abs=0.03) and alpha["cameras"] == ["view_right"]
    # Frames: 55 before the cut-off, 45 of them with the camera at rest, the 12 closest fitted.
    assert alpha["frame_tally"]["before_cutoff"] == 55 and alpha["frame_tally"]["static"] == 45
    assert alpha["refined"] and len(alpha["frames"]) == 12 and alpha["spread_m"] < 1e-4
    assert all(f["t_s"] < 1.5 and f["speed_mm_s"] < 30 for f in alpha["frames"])
    # The front camera was shown the object 8.9 mm off; the wrist camera puts it back.
    assert np.hypot(alpha["front"]["x"] - 0.258, alpha["front"]["y"] - 0.406) < 0.0015
    assert (
        np.hypot(alpha["final"]["x"] - truth["alpha"][0], alpha["final"]["y"] - truth["alpha"][1])
        < 0.0015
    )
    assert alpha["shift_mm"] == pytest.approx(8.9, abs=1.5)
    assert alpha["front_residual_px_after"] > alpha["front_residual_px_before"]
    assert alpha["final"]["z"] == pytest.approx(0.025)
    # The other object is never acted on and no wrist camera sees it: its front estimate stays.
    beta = record["objects"]["beta"]
    assert (
        not beta["refined"]
        and beta["why_not"].startswith("only 0 usable")
        and beta["shift_mm"] == 0.0
    )
    assert (
        np.hypot(beta["final"]["x"] - truth["beta"][0], beta["final"]["y"] - truth["beta"][1])
        < 0.0015
    )
    assert (tmp_path / "evidence/start-front.jpg").is_file() and (
        tmp_path / "evidence/wrist-alpha.jpg"
    ).is_file()


def test_frames_after_the_object_moved_are_never_used(world_parts, world_station, world_pair):
    """A push seen by the front camera at 1 s ends the window 0.3 s earlier, whatever the gripper
    command says."""
    log, frames, _ = world_parts.viewing_episode(world_station, world_pair)
    front = world_station.views[world_station.front]
    pushed = sil.place(world_pair.objects["alpha"].hull, 0.258 + 0.02, 0.406, 0.3, 0.0)
    moved = world_parts.draw(
        front.kmat, front.pose, {"alpha": pushed}, frames[world_station.front][0].copy()
    )
    frames[world_station.front] = [frames[world_station.front][0]] * 30 + [moved] * 60
    record = registration.register(world_station, world_pair, log, frames, {})
    alpha = record["objects"]["alpha"]
    assert alpha["first_move_s"] == pytest.approx(1.0) and alpha["cutoff_s"] == pytest.approx(0.7)
    assert "before its first move" in alpha["cutoff_reason"]
    assert (
        all(f["t_s"] < 0.7 for f in alpha["frames"]) and alpha["frame_tally"]["before_cutoff"] == 21
    )
