# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Critic client package and backend registration."""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from r2s2r.deploy.runtime.critic_client.base import (
    CriticBuildContext,
    CriticClient,
    CriticConnectionError,
    CriticRequestError,
    MockCriticClient,
)

__all__ = [
    "CriticBuildContext",
    "CriticClient",
    "CriticConnectionError",
    "CriticRequestError",
    "MockCriticClient",
]

_PACKAGE_DIR = str(Path(__file__).resolve().parent)
for _importer, _modname, _ispkg in pkgutil.iter_modules([_PACKAGE_DIR]):
    if not _ispkg and _modname != "base":
        importlib.import_module(f"r2s2r.deploy.runtime.critic_client.{_modname}")
