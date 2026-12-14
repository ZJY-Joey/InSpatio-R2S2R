"""The real final state from one front-camera frame."""

from __future__ import annotations

import numpy as np
import pytest

from r2s2r.real2sim.assembly import silhouette as sil
from r2s2r.real2sim.qc import reference

pytestmark = pytest.mark.fast


def test_the_reference_frame_is_a_fixed_time_before_the_end():
    assert (
        reference.reference_frame(640, 30.0) == 637 and reference.reference_frame(100, 10.0) == 99
    )


def test_a_stack_is_read_bottom_to_top_with_each_objects_pose(
    world_parts, world_station, world_task
):
    hull = world_task.objects["alpha"].hull
    truth = {
        "beta": (0.05, 0.45, 0.2, 0.0),
        "alpha": (0.056, 0.444, 0.9, 0.05),
    }  # x, y, yaw, support
    placed = {name: sil.place(hull, x, y, yaw, base) for name, (x, y, yaw, base) in truth.items()}
    image = world_parts.draw(world_parts.KMAT, world_parts.FRONT, placed)
    found = reference.final_state(world_station, world_task, image, frame=42)
    assert found["order_bottom_to_top"] == ["beta", "alpha"] and found["missing"] == ["gamma"]
    assert found["frame"] == 42 and found["model"] == "single_stack"
    for name, (x, y, yaw, base) in truth.items():
        row = found["objects"][name]
        assert (
            np.hypot(row["xyz_m"][0] - x, row["xyz_m"][1] - y) < 0.003
        )  # the lower one is half hidden
        assert row["xyz_m"][2] == pytest.approx(base + 0.025) and row["iou"] > 0.9
        turn = (row["yaw_deg"] - np.degrees(yaw)) % 90
        assert min(turn, 90 - turn) < 3.0
    offset = np.subtract(
        found["objects"]["alpha"]["xyz_m"][:2], found["objects"]["beta"]["xyz_m"][:2]
    )
    assert offset == pytest.approx([0.006, -0.006], abs=0.002)  # what the audit compares


def test_only_the_single_stack_model_exists(world_parts, world_station, world_task):
    image = world_parts.draw(world_parts.KMAT, world_parts.FRONT, {})
    assert reference.final_state(world_station, world_task, image, 0)["order_bottom_to_top"] == []
    other = type("Task", (), {"final_state": "in_container", "objects": {}})()
    with pytest.raises(ValueError, match="not implemented"):
        reference.final_state(world_station, other, image, 0)
