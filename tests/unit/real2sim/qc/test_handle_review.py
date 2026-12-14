"""Paired scoring must distinguish a robust repair from a favourable annotation shift."""

import numpy as np
import pytest

from r2s2r.real2sim.qc.handle_review import exterior_iou, label_sensitivity

pytestmark = pytest.mark.fast


def test_partial_repair_must_survive_label_uncertainty():
    target = np.zeros((64, 64), bool)
    target[20:40, 20:40] = True
    distant = np.roll(target, 8, axis=1)
    close = np.roll(target, 1, axis=1)
    assert min(row["gain"] for row in label_sensitivity(distant, target, target, 2).values()) > 0
    scores = label_sensitivity(close, target, target, 2)
    assert scores["original"]["gain"] > 0 and scores["shift_2_0"]["gain"] < 0


def test_cutting_a_hole_preserves_outer_silhouette():
    full = np.zeros((32, 32), bool)
    full[3:27, 3:27] = True
    visible = full.copy()
    visible[8:14, 10:17] = False
    assert exterior_iou(visible, full) == 1
    assert exterior_iou(np.roll(visible, 2, axis=0), full) < 1


def test_paired_review_rejects_different_context(tmp_path):
    import json

    from r2s2r.real2sim.qc.handle_review import compare_handles

    baseline = tmp_path / "inspection.result.json"
    baseline.write_text(json.dumps({"aperture_protocol_sha256": "before"}))
    with pytest.raises(ValueError, match="identical annotations"):
        compare_handles(
            baseline, {"aperture_protocol_sha256": "after"}, tmp_path, {("v", "b", "h"): None}
        )
