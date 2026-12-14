"""The recorded contact material of a body, from the materials of its collision shapes."""

from __future__ import annotations

import numpy as np
import pytest

from r2s2r.simulators.isaac.common.mdp.state import material_summary

pytestmark = pytest.mark.fast


def test_uniform_shapes_give_their_value():
    shapes = np.tile(np.float32([0.46, 0.33, 0.035]), (20, 1))
    summary = material_summary(shapes)
    assert set(summary) == {"static_friction", "dynamic_friction", "restitution"}
    assert summary["static_friction"] == pytest.approx(0.46)
    assert summary["dynamic_friction"] == pytest.approx(0.33)
    assert summary["restitution"] == pytest.approx(0.035)


def test_mixed_shapes_give_the_mean_and_every_shape():
    shapes = [[0.2, 0.1, 0.0], [0.6, 0.5, 0.1], [0.4, 0.3, 0.05]]
    summary = material_summary(np.asarray(shapes).reshape(-1))  # a flat view, as PhysX returns it
    assert summary["static_friction"] == pytest.approx(0.4)
    assert summary["dynamic_friction"] == pytest.approx(0.3)
    assert summary["restitution"] == pytest.approx(0.05)
    assert summary["per_shape"] == shapes
