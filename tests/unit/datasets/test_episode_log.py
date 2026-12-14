"""Recorded episodes as replay QC reads them: a LeRobot v2.1 dataset, or its native streams."""

from __future__ import annotations

import json

import numpy as np
import pytest

from r2s2r.datasets import episode_log

pytestmark = pytest.mark.fast

ARMS = {"left": "left", "right": "right"}


def test_a_lerobot_episode_gives_rows_per_arm_and_frames_per_camera(piper_dataset):
    log = episode_log.load_lerobot(
        piper_dataset, 0, ARMS, "gripper", ["cam_high", "cam_right_wrist"]
    )
    assert (
        log.fps == 20.0
        and log.clock == "episode_seconds"
        and set(log.videos) == {"cam_high", "cam_right_wrist"}
    )
    times, rows = log.command["right"]
    assert rows.shape == (36, 7) and times[:3] == pytest.approx([0.0, 0.05, 0.1])
    assert (rows[:, -1] >= 0).all() and (rows[:, -1] <= 0.1).all()  # the opening, in metres
    assert not np.allclose(log.command["left"][1], rows) and not np.allclose(
        log.feedback["right"][1], rows
    )
    assert log.start == 0.0 and log.start_frames() == {"cam_high": 0, "cam_right_wrist": 0}
    frames = list(episode_log.frames(log.videos["cam_high"]))
    assert len(frames) == 36 and frames[0].shape == (24, 32, 3)
    assert frames[0][:, :, 2].mean() > frames[0][:, :, 0].mean() + 50  # BGR: that camera is red


def test_commands_hold_and_measurements_interpolate(piper_dataset):
    log = episode_log.load_lerobot(piper_dataset, 0, ARMS, "gripper", ["cam_high"])
    times, rows = log.command["left"]
    assert log.commanded("left", times[4] + 0.01) == pytest.approx(rows[4])  # zero-order hold
    assert log.commanded("left", times[5]) == pytest.approx(rows[5])
    before = log.commanded("left", -1.0)  # nothing commanded yet: the measurement at the start
    assert before == pytest.approx(log.feedback["left"][1][0])
    stamps, measured = log.feedback["left"]
    middle = log.measured("left", [(stamps[2] + stamps[3]) / 2])[0]
    assert middle == pytest.approx((measured[2] + measured[3]) / 2)


def test_an_arm_must_end_with_its_gripper_axis(piper_dataset):
    with pytest.raises(ValueError, match="ending with jaw"):
        episode_log.load_lerobot(piper_dataset, 0, ARMS, "jaw", ["cam_high"])
    with pytest.raises(ValueError, match="'third\\.\\*'"):
        episode_log.load_lerobot(piper_dataset, 0, {"third": "third"}, "gripper", ["cam_high"])


def test_native_streams_keep_their_own_times(piper_dataset, tmp_path):
    host = 1_700_000_000.0
    stamps = {
        "action": host + np.arange(0, 2, 0.01),
        "state": host - 0.003 + np.arange(0, 2, 0.006),
    }
    vectors = {}
    for arm in ARMS:
        vectors[f"action_qpos:{arm}_arm.time"] = stamps["action"]
        vectors[f"action_qpos:{arm}_arm.value"] = np.tile(
            np.arange(7.0), (len(stamps["action"]), 1)
        )
        vectors[f"state_qpos:{arm}_arm.time"] = stamps["state"]
        vectors[f"state_qpos:{arm}_arm.value"] = np.zeros((len(stamps["state"]), 7))
    sidecar = tmp_path / "sidecar"
    sidecar.mkdir()
    np.savez(sidecar / "vectors.npz", **vectors)
    exposures = {
        "cam_high": (host + 0.03 + np.arange(36) / 20).tolist(),
        "cam_left_wrist": (host + 0.01 + np.arange(36) / 20).tolist(),
    }
    (sidecar / "alignment.json").write_text(
        json.dumps({"clock": "host_seconds", "source_time": exposures})
    )
    log = episode_log.load_native_streams(
        piper_dataset, 0, sidecar, ARMS, ["cam_high", "cam_left_wrist"]
    )
    assert log.clock == "host_seconds" and log.start == host and len(log.command["left"][0]) == 200
    assert len(log.feedback["right"][0]) == 334 and log.frame_times["cam_high"][0] == pytest.approx(
        host + 0.03
    )
    # The first moment both cameras have an image: the later first exposure.
    assert log.start_frames() == {"cam_high": 0, "cam_left_wrist": 0}
    assert log.videos["cam_high"].is_file()
