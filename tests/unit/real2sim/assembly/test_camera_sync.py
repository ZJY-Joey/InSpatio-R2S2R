"""The wrist camera's time offset, recovered from a moving camera's view of a textured table."""

from __future__ import annotations

import numpy as np
import pytest

from r2s2r.real2sim.assembly import camera_sync

pytestmark = pytest.mark.fast

TEXEL, ORIGIN = 0.001, np.array([-0.6, -0.2])


def textured_table() -> np.ndarray:
    """A table top with random dots, one pixel per millimetre."""
    import cv2

    rng = np.random.default_rng(7)
    texture = np.full((1100, 1200, 3), 120, np.uint8)
    for _ in range(2500):
        centre = (int(rng.integers(0, 1200)), int(rng.integers(0, 1100)))
        cv2.circle(
            texture, centre, int(rng.integers(3, 9)), [int(v) for v in rng.integers(20, 235, 3)], -1
        )
    return cv2.GaussianBlur(texture, (5, 5), 0)


def swinging_arm_episode(world_parts, world_station, true_offset: float):
    """Two seconds in which the right arm swings its wrist camera over the table; every frame is
    exposed ``true_offset`` after its time stamp."""
    import cv2

    stamps = np.arange(-0.5, 2.5001, 0.005)
    pan = 0.15 * np.sin(2 * np.pi * 0.5 * stamps)
    rows = np.c_[
        pan,
        np.full(len(stamps), 0.3),
        0.5 + 0.05 * np.sin(2 * np.pi * 0.8 * stamps),
        np.full(len(stamps), 0.08),
    ]
    still = np.tile([0.0, 0.0, 0.0, 0.08], (len(stamps), 1))
    feedback = {"left": (stamps, still), "right": (stamps, rows)}
    log = world_parts.episode_log(world_station, feedback, feedback, frame_count=60)
    view = world_station.wrist_view("right")
    texture = textured_table()
    to_plane = np.array([[TEXEL, 0.0, ORIGIN[0]], [0.0, TEXEL, ORIGIN[1]], [0.0, 0.0, 1.0]])
    frames = []
    for stamp in log.frame_times[view.key]:
        pose = world_station.camera_poses(view.key, log.measured("right", stamp + true_offset))[0]
        to_image = view.kmat @ np.linalg.inv(pose)[:3][:, [0, 1, 3]] @ to_plane
        frames.append(
            cv2.warpPerspective(texture, to_image, view.size, borderValue=(120, 120, 120))
        )
    return log, frames


def test_the_offset_of_a_late_camera_is_found(world_parts, world_station, world_pair):
    log, frames = swinging_arm_episode(world_parts, world_station, true_offset=0.040)
    errors = camera_sync.pair_errors(world_station, world_pair, log, "right", frames)
    assert errors is not None and errors.shape[0] == len(camera_sync.GRID) and errors.shape[1] >= 30
    found = camera_sync.pooled_offset([errors])
    assert found["dt_s"] == pytest.approx(0.040, abs=0.004) and found["pairs"] == errors.shape[1]
    assert found["error_px_at_dt"] < 0.5 * found["error_px_at_0"]
    assert found["dt_bootstrap_std_s"] < 0.004 and found["per_episode_dt_s"] == [found["dt_s"]]


def test_an_arm_that_stands_still_gives_no_offset(world_parts, world_station, world_pair):
    log, frames = swinging_arm_episode(world_parts, world_station, true_offset=0.0)
    assert camera_sync.pair_errors(world_station, world_pair, log, "left", frames) is None


def test_the_best_offset_is_refined_between_grid_points():
    cost = (camera_sync.GRID - 0.0133) ** 2 + 1.0
    assert camera_sync.best_offset(cost) == pytest.approx(0.0133, abs=1e-6)
    edge = np.linspace(1.0, 2.0, len(camera_sync.GRID))
    assert camera_sync.best_offset(edge) == camera_sync.GRID[0]
