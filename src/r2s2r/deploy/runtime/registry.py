# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Domain Registry instances of the runtime layer.

The typed Registry class lives in r2s2r.deploy.core.registry and ROBOT_REGISTRY
in r2s2r.deploy.robots.registry. This module declares the remaining per-domain
instances.

Backends self-register with ``@<REGISTRY>.register("type")`` (positional-args
builder style used across this project) and callers build with
``<REGISTRY>.build("type", *args, **kwargs)``. Use ``.build_from_cfg(cfg)`` for
the engine-native dict(type=...) call form.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from r2s2r.deploy.core.registry import Registry

if TYPE_CHECKING:
    from r2s2r.deploy.runtime.app.handlers.space import ActionSpace
    from r2s2r.deploy.runtime.critic_client.base import CriticClient
    from r2s2r.deploy.runtime.policy_client.base import PolicyClient
    from r2s2r.deploy.runtime.strategy.base_strategy import BaseInferStrategy
    from r2s2r.deploy.runtime.transport.base import TransportBridge

TRANSPORT_REGISTRY: Registry[TransportBridge] = Registry("transport")
STRATEGY_REGISTRY: Registry[BaseInferStrategy] = Registry("strategy")
POLICY_REGISTRY: Registry[PolicyClient] = Registry("policy")
CRITIC_REGISTRY: Registry[CriticClient] = Registry("critic")
SPACE_REGISTRY: Registry[ActionSpace] = Registry("space")

# Generic registry for standalone callables (no shared base class). Side-effect
# helpers like the eval SSH forwarder register here and are built by name.
FUNCTIONS: Registry[Callable[..., object]] = Registry("function")
