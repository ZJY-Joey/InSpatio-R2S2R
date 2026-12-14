"""Simulated cameras: rendered frames are written once the delay has passed on the clock."""

from __future__ import annotations

import numpy as np
import pytest

from r2s2r.hardware.sim_arm import FakeClock
from r2s2r.real2sim.capture.sim_cameras import ROLES, SimCameras

pytestmark = pytest.mark.fast

CAMERA = {"width": 64, "height": 48, "K": np.eye(3).tolist(), "D": [0.0] * 5, "distortion": "x"}


def test_frames_are_rendered_per_camera_and_written_after_the_delay(tmp_path):
    import cv2

    clock = FakeClock()
    shades = {"front": 50, "left": 100, "right": 150}
    source = SimCameras(
        dict.fromkeys(ROLES, CAMERA),
        lambda role: np.full((48, 64), shades[role], np.uint8),
        clock,
        delay_s=0.2,
    )
    assert source.intrinsics()["left"] == CAMERA
    source.request(tmp_path, "001-L-V01", 2)
    assert source.poll() is None
    clock.sleep(0.2)
    reply = source.poll()
    assert reply["label"] == "001-L-V01" and len(reply["frames"]) == 6
    for frame in reply["frames"]:
        image = cv2.imread(str(tmp_path / frame["rgb"]), cv2.IMREAD_GRAYSCALE)
        assert image.shape == (48, 64) and int(image[0, 0]) == shades[frame["camera"]]
    assert source.poll() is None
