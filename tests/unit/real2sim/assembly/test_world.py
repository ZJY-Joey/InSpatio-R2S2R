"""The task file and the robustness variants (the parts that need no OpenUSD)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from r2s2r.real2sim.assembly import world

pytestmark = pytest.mark.fast


def test_a_task_lists_its_objects_with_defaults_for_everything_else(world_task):
    assert list(world_task.objects) == ["alpha", "beta", "gamma"]
    alpha = world_task.objects["alpha"]
    assert (
        alpha.hull.shape == (8, 3)
        and alpha.period_deg == 90.0
        and alpha.period == pytest.approx(np.pi / 2)
    )
    assert alpha.cue is not None and alpha.fit_scale is False
    assert world_task.grasp == world.GRASP_DEFAULTS and world_task.audit == world.AUDIT_DEFAULTS
    assert world_task.final_state == "single_stack"


def test_task_settings_override_defaults_and_unknown_ones_are_refused(world_parts, tmp_path):
    path = world_parts.write_task(tmp_path, names=("beta",), audit={"stack_offset_mm": 10.0})
    task = world.Task(path)
    assert (
        task.audit["stack_offset_mm"] == 10.0
        and task.audit["lift_mm"] == world.AUDIT_DEFAULTS["lift_mm"]
    )
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "grasp": {"closing_bellow_m": 0.04}}))
    with pytest.raises(ValueError, match="unknown settings"):
        world.Task(path)
    path.write_text(json.dumps({**record, "spec": "tasks/v7"}))
    with pytest.raises(ValueError, match="expected spec"):
        world.Task(path)


def test_pose_variants_move_every_object_two_millimetres_the_same_way_every_time():
    final = {
        name: {"x": 0.1 * i, "y": 0.3, "yaw_deg": 20.0, "z": 0.025} for i, name in enumerate("abc")
    }
    moved, detail = world.perturbed(final, seed=3)
    again, _ = world.perturbed(final, seed=3)
    other, _ = world.perturbed(final, seed=4)
    assert moved == again and moved != other
    for name, pose in final.items():
        shift = np.hypot(moved[name]["x"] - pose["x"], moved[name]["y"] - pose["y"])
        assert shift == pytest.approx(0.002) and abs(moved[name]["yaw_deg"] - 20.0) <= 2.0
        assert moved[name]["z"] == pose["z"] and np.hypot(*detail[name]["dxy_mm"]) == pytest.approx(
            2.0, abs=1e-3
        )
    directions = {tuple(detail[name]["dxy_mm"]) for name in final}
    assert len(directions) == 3  # each object in its own direction


def test_the_robustness_check_is_a_fixed_list():
    kinds = [variant["kind"] for variant in world.VARIANTS.values()]
    assert kinds == ["pose"] * 4 + ["friction"] * 2 + ["mass"] * 2 + ["physics_hz"]
    assert [v["scale"] for v in world.VARIANTS.values() if v["kind"] in ("friction", "mass")] == [
        0.75,
        1.25,
        0.75,
        1.25,
    ]
