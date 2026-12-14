"""Regression tests for the full-board generation budget."""

import pytest

from r2s2r.real2sim.assembly import design_revision, reconstruction
from r2s2r.real2sim.assembly import reconstruction_order as order

pytestmark = pytest.mark.fast


def record_design(job, intake, code, severity="repair"):
    with order.staging(job) as folder:
        return order.publish(
            job,
            "design",
            folder,
            intake,
            {
                "board_sha256": "a" * 64,
                "board_check": {"defects": [{"code": code, "severity": severity}]},
            },
        )


def test_full_board_retry_is_bound_to_the_revision_and_defect(tmp_path):
    with order.staging(tmp_path) as folder:
        (folder / "photo.png").write_bytes(b"frozen source bytes")
        intake = order.publish(
            tmp_path,
            "intake",
            folder,
            None,
            {
                "asset_id": "sample",
                "producer": {"workflow": order.WORKFLOW},
                "board_template": {"size_px": [1536, 1024]},
                "prompt": "Draw six views.",
                "references": ["photo.png"],
            },
        )
    record_design(tmp_path, intake, "common_scale")
    with pytest.raises(ValueError, match="already authored"):
        reconstruction.image_request(tmp_path)
    first_retry = design_revision.retry(tmp_path)
    assert design_revision.retry(tmp_path) == first_retry
    child = tmp_path / "correction"
    request = reconstruction.image_request(child)
    assert "common_scale" in request["prompt"]
    with pytest.raises(ValueError, match="already issued"):
        reconstruction.image_request(child)
    assert order.document(child / "image-dispatch/request.json") == request
    repeat = order.load(child, "intake")
    assert repeat["files"] == intake["files"]
    record_design(child, repeat, "common_scale")
    with pytest.raises(ValueError, match="exhausted"):
        design_revision.retry(child)
    assert not (child / "correction").exists()


def test_uncertain_edge_requires_review_before_retry(tmp_path):
    with order.staging(tmp_path) as folder:
        intake = order.publish(
            tmp_path,
            "intake",
            folder,
            None,
            {
                "asset_id": "sample",
                "producer": {"workflow": order.WORKFLOW},
                "prompt": "Draw six views.",
            },
        )
    record_design(tmp_path, intake, "uncertain_contour", "review")
    with pytest.raises(ValueError, match="No measured defect"):
        design_revision.retry(tmp_path)
    review = tmp_path / "finding.json"
    order.write(
        review, {"board_sha256": "b" * 64, "code": "missing_part", "detail": "Restore seal"}
    )
    with pytest.raises(ValueError, match="exact board"):
        design_revision.retry(tmp_path, review)
    order.write(
        review, {"board_sha256": "a" * 64, "code": "missing_part", "detail": "Restore seal"}
    )
    assert design_revision.retry(tmp_path, review)["retried_defects"] == ["missing_part"]


def test_calibrate_preserves_other_cells_and_remeasures(tmp_path):
    from PIL import Image, ImageDraw

    from r2s2r.real2sim.assembly import design_dimensions

    sizes = [10, 10, 10]
    with order.staging(tmp_path) as folder:
        intake = order.publish(
            tmp_path,
            "intake",
            folder,
            None,
            {
                "asset_id": "sample",
                "producer": {"workflow": order.SCALED_WORKFLOW},
                "board_layout": "six-view",
                "prompt": "Draw six views.",
                "references": [],
                "board_template": design_dimensions.template(sizes, "six-view"),
                "dimension_basis": {
                    "overall": {
                        axis: {"source_type": "measured", "target_mm": 10, "tolerance_mm": 0.1}
                        for axis in "WDH"
                    }
                },
            },
        )
    path = tmp_path / "original.png"
    image = Image.new("RGB", (300, 200), "white")
    draw = ImageDraw.Draw(image)
    for i in range(6):
        x, y = i % 3 * 100 + 10, i // 3 * 100 + 10
        draw.rectangle((x, y, x + (39 if i == 0 else 79), y + 79), fill="navy")
    draw.line((0, 0, 299, 0), fill="gray")
    image.save(path)
    parent = reconstruction._publish_design(tmp_path, intake, path, {"call_id": "fixture"})
    assert parent["board_check"]["status"] == "repair"
    plan = tmp_path / "edits.json"
    view = {"source_box_px": [8, 8, 52, 92], "target_box_px": [8, 8, 92, 92]}
    order.write(plan, {"board_sha256": parent["board_sha256"], "views": {"front": view}})
    changed = design_revision.calibrate(tmp_path, plan)
    assert changed["board_check"]["status"] == "pass"
    with Image.open(tmp_path / "correction/design/board.png") as fixed:
        assert (
            fixed.convert("RGB").crop((100, 0, 300, 200)).tobytes()
            == image.crop((100, 0, 300, 200)).tobytes()
        )
    assert design_revision.calibrate(tmp_path, plan) == changed
    with pytest.raises(ValueError, match="different intake"):
        design_revision.retry(tmp_path)
