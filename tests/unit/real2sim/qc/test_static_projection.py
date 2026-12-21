"""Verify bidirectional reprojection and depth edges without a simulator."""

import numpy as np
import pytest

from r2s2r.real2sim.qc.static_projection import depth_edges, stats, transfer

pytestmark = pytest.mark.fast


def test_grid_transfer_uses_both_intrinsics_and_eye_poses():
    pose = np.diag([1.0, -1, -1, 1])
    pose[2, 3] = 1
    camera = pose.copy()
    camera[0, 3] = 0.1
    first = (np.array([[500, 0, 300], [0, 400, 210], [0, 0, 1]]), pose)
    second = (np.array([[600, 0, 310], [0, 620, 234], [0, 0, 1]]), camera)
    pixels = np.array([[300, 210], [350, 250]])
    uv = transfer(first, second, pixels)
    np.testing.assert_allclose(uv, [[250, 234], [310, 296]])
    assert stats(pixels, transfer(second, first, uv))["max_px"] < 1e-9
    assert stats(pixels, pixels + np.array([3, 4]))["rms_px"] == pytest.approx(5)
    upward = np.eye(4)
    upward[2, 3] = 1.0
    with pytest.raises(ValueError, match="half-space"):
        transfer(first, (second[0], upward), pixels)


def test_depth_silhouette_ignores_smooth_surface():
    depth = np.tile([0.5, 0.501, 0.502, 1.1], (3, 1))
    np.testing.assert_array_equal(depth_edges(depth), np.tile([0, 0, 255, 0], (3, 1)))
