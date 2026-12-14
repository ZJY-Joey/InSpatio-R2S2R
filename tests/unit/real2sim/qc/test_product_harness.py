"""State transitions at the release boundary. Engine behaviour has separate native tests."""

import json

import pytest

from r2s2r.real2sim.qc import product_harness

pytestmark = pytest.mark.fast


def test_missing_geometry_holdout_limit_or_required_grip_needs_evidence():
    fmt = {"checks": {"geometry": True}, "liquid": {"status": "NOT_REQUESTED"}}
    native = {"status": "PASS", "physx_shapes": 1, "heldout": {"iou": 0.99}}
    motion = {"drops": [{"settled": True}], "grips": [], "open_jaw_controls": []}
    item = {"max_parts": 20}
    app = {"estimated_surface_area_fractions": [0.3, 0.7]}
    result = product_harness._evaluate(item, fmt, native, motion, app)
    assert result["status"] == "UNVERIFIED" and len(result["missing"]) == 2
    motion["open_jaw_controls"].append({"passed": True})
    assert product_harness._evaluate(item, fmt, native, motion, app)["status"] == "REWORK"


def test_failed_handoff_never_leaves_a_pass_receipt(tmp_path, monkeypatch):
    def freeze(order, folder):
        (folder / "order.json").write_text("{}")
        return {"products": {}}

    def failed(*args):
        raise ValueError("reviewed image digest changed")

    monkeypatch.setattr(product_harness, "freeze", freeze)
    monkeypatch.setattr(
        product_harness, "_trial", lambda *_: {"status": "PASS", "geometry_rework": {}}
    )
    monkeypatch.setattr(product_harness, "_publish", failed)
    order = tmp_path / "order.json"
    order.write_text("{}")
    out = tmp_path / "review"
    with pytest.raises(ValueError, match="digest"):
        product_harness.run(order, out, "unused")
    result = json.loads((out / "result.json").read_text())
    assert result["status"] == "UNVERIFIED" and result["approved"] is None
    assert not (out / "approved").exists()
