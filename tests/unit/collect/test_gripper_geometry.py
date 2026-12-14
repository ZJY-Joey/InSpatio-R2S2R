"""Fast unit tests for pure-NumPy gripper radial-profile clearance and upright round-object rules."""

from __future__ import annotations

import math

import numpy as np
import pytest

from r2s2r.collect.experts.planning.gripper_geometry import (
    build_radial_profile,
    ee_clears_item,
    points_clear_item,
)
from r2s2r.tasks.pick_place_basket.tall_round import is_round_upright, is_tall_round

pytestmark = pytest.mark.fast


def _cylinder_rings_hull(radius_m: float, height_m: float, n_theta: int = 32) -> np.ndarray:
    """Two-ring synthetic cylinder hull centered at z in [0, height_m]."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    xs = radius_m * np.cos(angles)
    ys = radius_m * np.sin(angles)
    bot = np.column_stack([xs, ys, np.zeros(n_theta)])
    top = np.column_stack([xs, ys, np.full(n_theta, height_m)])
    return np.vstack([bot, top])


def _tapered_bottle_hull(
    body_r: float = 0.032,
    neck_r: float = 0.014,
    shoulder_z: float = 0.140,
    height_m: float = 0.210,
    n_theta: int = 24,
) -> np.ndarray:
    """Synthetic tapered bottle with full-width body up to shoulder_z and narrow neck above."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    rings = [
        (0.0, body_r),
        (shoulder_z, body_r),
        (shoulder_z + 0.030, 0.5 * (body_r + neck_r)),
        (height_m, neck_r),
    ]
    return np.vstack(
        [np.column_stack([r * cos_a, r * sin_a, np.full(n_theta, z)]) for z, r in rings]
    )


def test_radial_profile_handles_two_ring_cylinder_and_clears_45deg_diagonal():
    radius_m, height_m = 0.032, 0.200
    hull = _cylinder_rings_hull(radius_m, height_m)
    bounds = np.vstack([hull.min(axis=0), hull.max(axis=0)])
    profile = build_radial_profile(hull)

    # Interior height has full radius even though hull vertices exist only at z=0 and z=height_m
    mid_r = profile.max_radius_for_z(np.array([0.100]), margin_m=0.002)[0]
    assert mid_r == pytest.approx(radius_m, abs=1e-4)

    # Point at 45 deg outside the cylinder (r=38 mm vs 32+4=36 mm) lies inside the square AABB
    # (|x|=|y|=26.9 mm <= 36 mm) but clears the axisymmetric RadialProfile.
    pt_diag = np.array([[0.038 * math.cos(math.pi / 4), 0.038 * math.sin(math.pi / 4), 0.100]])
    assert not points_clear_item(pt_diag, bounds, margin_m=0.004)
    assert points_clear_item(pt_diag, bounds, margin_m=0.004, radial_profile=profile)

    # Point genuinely inside cylinder + margin fails both checks
    pt_in = np.array([[0.034 * math.cos(math.pi / 4), 0.034 * math.sin(math.pi / 4), 0.100]])
    assert not points_clear_item(pt_in, bounds, margin_m=0.004, radial_profile=profile)


def test_radial_profile_captures_tapered_bottle_neck_clearance():
    hull = _tapered_bottle_hull(body_r=0.032, neck_r=0.014, shoulder_z=0.140, height_m=0.210)
    bounds = np.vstack([hull.min(axis=0), hull.max(axis=0)])
    profile = build_radial_profile(hull)

    # At neck height z=0.205, radius is ~15 mm; a point at r=26 mm clears the neck profile
    # even though it lies inside the full-width AABB (32 mm half-width).
    pt_neck = np.array([[0.026, 0.0, 0.205]])
    assert not points_clear_item(pt_neck, bounds, margin_m=0.004)
    assert points_clear_item(pt_neck, bounds, margin_m=0.004, radial_profile=profile)

    # At body height z=0.090, the same r=26 mm point is inside the 32 mm body -> collision
    pt_body = np.array([[0.026, 0.0, 0.090]])
    assert not points_clear_item(pt_body, bounds, margin_m=0.004, radial_profile=profile)


def test_ee_clears_item_at_45deg_frontal_approach_with_radial_profile():
    hull = _tapered_bottle_hull(body_r=0.032, neck_r=0.014, shoulder_z=0.140, height_m=0.210)
    bounds = np.vstack([hull.min(axis=0), hull.max(axis=0)])
    profile = build_radial_profile(hull)
    item_pose = np.eye(4, dtype=np.float64)

    # Rotate item 45 deg around Z; gripper approaches strictly along +X with 100 mm full open
    c45 = math.cos(math.pi / 4)
    item_pose[:2, :2] = [[c45, -c45], [c45, c45]]
    # TCP frame: z = approach (+X slightly tilted down 74 deg), y = closing (+Y), x = y x z
    t = math.radians(74.0)
    z_axis = np.array([math.sin(t), 0.0, -math.cos(t)])
    y_axis = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(y_axis, z_axis)
    tcp_pose = np.eye(4, dtype=np.float64)
    tcp_pose[:3, 0] = x_axis
    tcp_pose[:3, 1] = y_axis
    tcp_pose[:3, 2] = z_axis
    tcp_pose[:3, 3] = np.array([0.020, 0.0, 0.088])

    # With full 100 mm opening (half=50 mm > 32+4=36 mm), fingers and palm clear the round bottle
    assert ee_clears_item(
        tcp_pose, 0.100, item_pose, bounds, margin_m=0.004, radial_profile=profile
    )


def test_is_round_upright_covers_short_jars_while_is_tall_round_keeps_height_gate():
    gum_jar_bounds = np.array([[-0.033, -0.033, 0.0], [0.033, 0.033, 0.081]], dtype=np.float64)
    bottle_bounds = np.array([[-0.032, -0.032, 0.0], [0.032, 0.032, 0.210]], dtype=np.float64)
    box_bounds = np.array([[-0.020, -0.060, 0.0], [0.020, 0.060, 0.160]], dtype=np.float64)
    upright = np.eye(4, dtype=np.float64)
    tipped = np.eye(4, dtype=np.float64)
    tipped[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

    assert is_round_upright(gum_jar_bounds, upright)
    assert not is_tall_round(gum_jar_bounds, upright)
    assert is_round_upright(bottle_bounds, upright)
    assert is_tall_round(bottle_bounds, upright)
    assert not is_round_upright(bottle_bounds, tipped)
    assert not is_round_upright(box_bounds, upright)
