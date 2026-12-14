# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""The typed Registry base class shared by every deploy registry.

The underlying Registry lives in r2s2r.deploy.core.cfg (adapted from MMEngine).
This module adds a TypeVar parameter and the decorators the project uses; the
registry instances themselves live with their domain:
``r2s2r.deploy.robots.registry`` (ROBOT_REGISTRY) and ``r2s2r.deploy.runtime.registry``
(every other registry).

Backends self-register with ``@<REGISTRY>.register("type")`` (positional-args
builder style used across this project) and callers build with
``<REGISTRY>.build("type", *args, **kwargs)``. Use ``.build_from_cfg(cfg)`` for
the engine-native dict(type=...) call form.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

from r2s2r.deploy.core.cfg import Registry as _BaseRegistry

T = TypeVar("T")
C = TypeVar("C")


class Registry(_BaseRegistry, Generic[T]):
    """Thin generic-typed subclass of the vendored mmengine Registry.

    Adds nothing beyond a TypeVar parameter so static type checkers can verify
    the element type of each domain registry (T = Robot, PolicyClient,
    BaseInferStrategy, etc.).
    """

    def register(self, key: str) -> Callable[[C], C]:
        """Type-preserving override of the vendored decorator.

        The decorator returns the registered class unchanged, so static
        checkers should see the original type rather than the base class's
        erased ``Type | Callable``.
        """
        return super().register(key)  # type: ignore[return-value]

    def register_client(self, key: str) -> Callable[[C], C]:
        """Register a class under ``key`` via its ``from_config`` classmethod.

        The decorator sits on the class itself (``type`` and class read together),
        but what ``build(key, config, ctx)`` invokes is ``cls.from_config(config,
        ctx)`` — so each client keeps a clean, directly-constructible ``__init__``
        while the registry build path stays uniform. The class is returned
        unchanged.
        """

        def decorator(cls: C) -> C:
            self._register_module(cls.from_config, key, force=False)  # type: ignore[attr-defined]
            return cls

        return decorator
