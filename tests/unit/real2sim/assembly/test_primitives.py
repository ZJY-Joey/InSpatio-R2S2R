"""The built-in box: its hull, and the rounded visual mesh."""

from __future__ import annotations

import numpy as np
import pytest

from r2s2r.real2sim.assembly.primitives import box_hull, rounded_box

pytestmark = pytest.mark.fast


def test_the_hull_of_a_box_is_its_eight_corners():
    hull = box_hull([0.2, 0.1, 0.06])
    assert hull.shape == (8, 3) and np.ptp(hull, axis=0) == pytest.approx([0.2, 0.1, 0.06])
    assert hull.mean(axis=0) == pytest.approx([0.0, 0.0, 0.0])


@pytest.mark.parametrize("size", [[0.049, 0.049, 0.049], [0.2, 0.1, 0.06]])
def test_the_rounded_mesh_fills_the_box_and_faces_outward(size):
    radius = 0.0015
    points, normals, quads = rounded_box(size, radius)
    half = np.array(size) / 2
    assert points.max(axis=0) == pytest.approx(half) and points.min(axis=0) == pytest.approx(-half)
    assert np.linalg.norm(normals, axis=1) == pytest.approx(1.0)
    core = np.clip(
        points, -(half - radius), half - radius
    )  # every point lies a radius off the core
    assert np.linalg.norm(points - core, axis=1) == pytest.approx(radius)
    a, b, c = (points[quads[:, i]] for i in range(3))
    centres = points[quads].mean(axis=1)
    outward = np.einsum("ij,ij->i", np.cross(b - a, c - b), centres)
    assert (outward > 0).all()  # counter-clockwise seen from outside
    assert len(quads) == 6 * 13 * 13 and quads.max() == len(points) - 1  # 14 x 14 points a face
