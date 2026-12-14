# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Core package — configuration, application loop, and recording.

Houses the client's runtime building blocks: config schema and YAML loading
(``r2s2r.deploy.runtime.config``), command handlers and session state
(``r2s2r.deploy.runtime.app``), and episode recording (``r2s2r.deploy.runtime.recorder``).
The application loop and entry point live one layer up, in ``r2s2r.deploy.station.run``.
Top-level symbols are re-exported lazily (PEP 562) to avoid import cycles.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from r2s2r.deploy.runtime.config import ConfigDict, load_config
    from r2s2r.deploy.runtime.types import ControlMode, Observation

__all__ = [
    "ConfigDict",
    "ControlMode",
    "Observation",
    "load_config",
]

# Lazy re-export (PEP 562): importing a core submodule (e.g. r2s2r.deploy.runtime.registry) must
# not pull in the whole app stack, which would close an import cycle.
_LAZY = {
    "ConfigDict": "r2s2r.deploy.runtime.config",
    "load_config": "r2s2r.deploy.runtime.config",
    "ControlMode": "r2s2r.deploy.runtime.types",
    "Observation": "r2s2r.deploy.runtime.types",
}


def __getattr__(name: str) -> Any:
    module_path = _LAZY.get(name)
    if module_path is None:
        raise AttributeError(f"module 'core' has no attribute '{name}'")
    import importlib

    return getattr(importlib.import_module(module_path), name)
