"""`r2s2r.tasks.registry.task_entry`: the registered tasks, read without importing a task config
(a task config imports Isaac Lab, which is not installed here)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from r2s2r.tasks import registry

pytestmark = pytest.mark.fast

TASKS = Path(registry.__file__).resolve().parent
MODULE = "r2s2r.tasks.pick_place_basket.task_cfg"


def test_task_entry_names_the_class_that_registers_the_task():
    assert registry.task_entry("pick_place_basket_train") == f"{MODULE}:PickPlaceBasketTrainCfg"
    assert (
        registry.task_entry("pick_place_basket_eval_object_ood")
        == f"{MODULE}:PickPlaceBasketEvalObjectOodCfg"
    )
    assert (
        registry.task_entry("pick_place_basket_workspace")
        == f"{MODULE}:PickPlaceBasketWorkspaceCfg"
    )
    layout_only = "pick_place_basket_train_without_physical_visual_randomization"
    assert registry.task_entry(layout_only) == f"{MODULE}:PickPlaceBasketTrainNoRandomizationCfg"


def test_task_entry_finds_every_registration_in_the_task_configs():
    """Every ``register_task`` in a task config is the decorator form that ``task_entry`` reads."""
    written = 0
    for path in sorted(TASKS.glob("*/task_cfg.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            if getattr(call.func, "id", None) != "register_task":
                continue
            written += 1
            module, _, name = registry.task_entry(call.args[0].value).partition(":")
            assert module == f"r2s2r.tasks.{path.parent.name}.task_cfg"
            assert any(isinstance(node, ast.ClassDef) and node.name == name for node in tree.body)
    assert written >= 4


def test_task_entry_of_an_unknown_task_lists_the_tasks():
    with pytest.raises(
        KeyError, match=r"No task 'nope'; available: .*pick_place_basket_eval_object_ood"
    ):
        registry.task_entry("nope")


def test_retired_basket_eval_does_not_silently_change_historical_layouts():
    with pytest.raises(KeyError, match="pick_place_basket_eval"):
        registry.task_entry("pick_place_basket_eval")
