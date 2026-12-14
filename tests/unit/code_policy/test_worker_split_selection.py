"""A fresh worker must select the requested catalog before the first reset."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from r2s2r.code_policy.evaluate import _run_single_episode
from r2s2r.policies.code_policy.interfaces import Action, EpisodeResult

pytestmark = pytest.mark.fast


def test_worker_selects_catalog_before_reset():
    catalogs = {"dev": {"box": [1]}, "sealed": {"box": [2]}}
    active = catalogs["dev"]

    def select(split):
        nonlocal active
        active = catalogs[split]
        return active

    def reset(regime, seed):
        assert seed in active[regime]
        return object()

    backend = SimpleNamespace(
        list_regimes=select,
        reset=reset,
        step=lambda _: (None, True),
        grade=lambda: EpisodeResult("box", "", 0, True, 1, 1, True),
    )
    policy = Mock()
    policy.act.return_value = Action(done=True)
    for split in ("sealed", "dev"):
        seed = catalogs[split]["box"][0]
        result, _ = _run_single_episode(
            backend, policy, {}, regime="box", split=split, seed=seed, max_steps=1
        )
        assert (result.split, result.seed, result.steps) == (split, seed, 1)
