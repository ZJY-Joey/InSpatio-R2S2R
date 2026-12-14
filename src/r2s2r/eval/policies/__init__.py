"""Policies that `r2s2r eval` runs in the collection simulation.

Each one has the reset/act form of r2s2r.collect.experts.adapters.ReactivePolicy and executes
through the same physics-stage path as an expert (r2s2r.collect.pipeline.physics.rollout).

    r2s2r   a model behind a policy server (e.g. StarVLA π0.5), through the station's
            own client and model file: r2s2r_client.R2s2rPolicy

Another adapter goes in its own module here and gets an entry in POLICIES.
"""

from __future__ import annotations

import importlib

POLICIES = {
    "r2s2r": "r2s2r.eval.policies.r2s2r_client:R2s2rPolicy",
}


def policy_class(name: str) -> type:
    """The adapter class registered under `name`, imported on demand."""
    if name not in POLICIES:
        raise ValueError(f"unknown policy {name!r}; available: {sorted(POLICIES)}")
    module, _, attribute = POLICIES[name].partition(":")
    return getattr(importlib.import_module(module), attribute)


def make_policy(name: str, **options):
    """Build a policy adapter; `options` are the model config's client options, plus host and port
    for adapters that talk to a policy server."""
    return policy_class(name)(**options)
