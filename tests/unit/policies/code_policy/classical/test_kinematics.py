"""Tool orientations built for tilted grasps (no simulator needed)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from r2s2r.policies.code_policy.classical import make_radial_grasp_rotation

pytestmark = pytest.mark.fast


@pytest.mark.parametrize("tilt_deg", [0.0, 30.0, 70.0])
@pytest.mark.parametrize("jaw_axis", ["x", "y"])
def test_the_result_is_a_right_handed_rotation(tilt_deg, jaw_axis):
    rot = make_radial_grasp_rotation(
        np.array([1.0, 0.0]), math.radians(tilt_deg), np.array([0.0, 1.0]), jaw_axis=jaw_axis
    )
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
    assert np.linalg.det(rot) == pytest.approx(1.0)


def test_tool_z_tilts_from_straight_down_toward_the_tilt_direction():
    ray = np.array([0.6, 0.8])
    tilt = math.radians(70.0)
    rot = make_radial_grasp_rotation(np.array([-0.8, 0.6]), tilt, ray)
    np.testing.assert_allclose(
        rot[:, 2], [math.sin(tilt) * 0.6, math.sin(tilt) * 0.8, -math.cos(tilt)]
    )
    np.testing.assert_allclose(
        make_radial_grasp_rotation(np.array([1.0, 0.0]), 0.0, ray)[:, 2], [0.0, 0.0, -1.0]
    )


def test_the_jaw_axis_follows_the_requested_direction_and_stays_horizontal_when_perpendicular():
    ray = np.array([0.0, 1.0])
    jaw = np.array([1.0, 0.0])  # perpendicular to the tilt direction
    as_y = make_radial_grasp_rotation(jaw, math.radians(60.0), ray, jaw_axis="y")
    as_x = make_radial_grasp_rotation(jaw, math.radians(60.0), ray, jaw_axis="x")
    np.testing.assert_allclose(as_y[:, 1], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(as_x[:, 0], [1.0, 0.0, 0.0], atol=1e-12)


def test_a_jaw_direction_along_the_tilt_is_made_orthogonal_to_tool_z():
    ray = np.array([0.0, 1.0])
    rot = make_radial_grasp_rotation(ray, math.radians(40.0), ray)
    assert float(rot[:, 1] @ rot[:, 2]) == pytest.approx(0.0, abs=1e-12)
    assert rot[2, 1] > 0  # tilted out of the horizontal with the tool


def test_degenerate_inputs_fall_back_to_a_valid_rotation():
    rot = make_radial_grasp_rotation(np.zeros(2), math.radians(20.0), np.zeros(2))
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
