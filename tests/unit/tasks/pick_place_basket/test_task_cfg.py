"""The two success checks of the pick_place_basket task configs: collection judges with the config
field `success`, evaluation with the method `eval_success()`, which stays out of the config hash
that planned runs and layout folders are checked against."""

from __future__ import annotations

import pytest

pytest.importorskip("isaaclab")

from r2s2r.collect.pipeline.plan import config_snapshot
from r2s2r.tasks.pick_place_basket import mdp
from r2s2r.tasks.registry import get_task, list_tasks

pytestmark = pytest.mark.isaac


@pytest.mark.parametrize("name", [name for name in list_tasks() if name.startswith("pick_place")])
def test_evaluation_check_is_a_method_outside_the_config_hash(name):
    cfg = get_task(name)()
    assert cfg.success.func is mdp.object_in_container
    assert cfg.eval_success().func is mdp.object_placed_in_container
    assert "eval_success" not in config_snapshot(cfg)
