# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""policy_client package — policy backends and the abstract client interface.

Re-exports the core types from ``r2s2r.deploy.runtime.policy_client.base`` and, on import, eagerly
loads every sibling backend module so each one runs its ``POLICY_REGISTRY``
registration side effect (the ``base`` module is already imported above).
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from r2s2r.deploy.runtime.policy_client.base import (
    DatasetReplayPolicyClient,
    PolicyBuildContext,
    PolicyClient,
    PolicyConnectionError,
    PolicyRequestError,
    RandomPolicyClient,
)

__all__ = [
    "DatasetReplayPolicyClient",
    "PolicyBuildContext",
    "PolicyClient",
    "PolicyConnectionError",
    "PolicyRequestError",
    "RandomPolicyClient",
]

_PACKAGE_DIR = str(Path(__file__).resolve().parent)
for _importer, _modname, _ispkg in pkgutil.iter_modules([_PACKAGE_DIR]):
    if not _ispkg and _modname != "base":
        importlib.import_module(f"r2s2r.deploy.runtime.policy_client.{_modname}")
