"""Projected aperture checks on rendered object masks."""

import numpy as np
import pytest

from r2s2r.real2sim.qc.photo_inspection import _aperture_mask, _aperture_quality

pytestmark = pytest.mark.fast


def test_visible_hole_is_detected_and_a_sealed_or_open_outline_is_rejected():
    solid = np.zeros((40, 50), bool)
    solid[3:37, 5:45] = True
    reference = np.zeros_like(solid)
    reference[10:17, 15:30] = True
    open_bin = solid & ~reference
    hole, data = _aperture_mask(open_bin, reference)
    np.testing.assert_array_equal(hole, reference)
    assert data["detected"] and data["iou"] == 1 and data["centroid_error_px"] == 0
    assert not _aperture_mask(solid, reference)[1]["detected"]
    open_bin[:12, 20] = False
    assert not _aperture_mask(open_bin, reference)[1]["detected"]


@pytest.mark.parametrize(("dx", "margin", "accepted"), [(0, 0, True), (4, 0, False), (0, 3, False)])
def test_overlapping_opening_must_match_position_and_size(dx, margin, accepted):
    reference = np.zeros((64, 80), bool)
    reference[20:40, 20:46] = True
    visible = np.zeros_like(reference)
    visible[20 + margin : 40 - margin, 20 + dx + margin : 46 + dx - margin] = True
    body = np.zeros_like(reference)
    body[4:-4, 4:-4] = True
    hole, values = _aperture_mask(body & ~visible, reference)
    assert values["detected"]
    quality = _aperture_quality(hole, reference, values, 1.0)
    assert quality["passed"] is accepted
    assert quality["centroid_offset_xy_px"] == pytest.approx([dx, 0])
