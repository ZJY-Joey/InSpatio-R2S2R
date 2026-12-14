"""Task registry: look up task config classes by name.

Tasks register in tasks/<dir>/task_cfg.py with @register_task("<task name>"); one module may
register several tasks. Importing a task config needs Isaac Lab, so ``get_task`` and ``list_tasks``
run in Isaac Sim's Python; ``task_entry`` reads the same registrations from the source files and
runs anywhere.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

_TASKS: dict[str, type] = {}
_ROOT = Path(__file__).resolve().parent


def register_task(name: str):
    def decorator(cls):
        if name in _TASKS and _TASKS[name] is not cls:
            raise ValueError(f"Task name '{name}' already registered by {_TASKS[name].__module__}")
        _TASKS[name] = cls
        cls.task_name = name
        return cls

    return decorator


def list_tasks() -> list[str]:
    """Import task configs and list all task names registered via the decorator."""
    for path in sorted(_ROOT.glob("*/task_cfg.py")):
        importlib.import_module(f"r2s2r.tasks.{path.parent.name}.task_cfg")
    return sorted(_TASKS)


def get_task(name: str) -> type:
    if name not in _TASKS:
        available = list_tasks()
        if name not in _TASKS:
            raise KeyError(f"No task '{name}'; available: {available}")
    return _TASKS[name]


def task_entry(name: str) -> str:
    """``module:Class`` of the task ``name``, without importing any task config.

    For a caller outside Isaac Sim's Python that starts a process there and tells it which task to
    load (``r2s2r world consumer-l1``). The entry is read from the source: a class of
    tasks/<dir>/task_cfg.py decorated with ``@register_task("<task name>")``.
    """
    entries = {}
    for path in sorted(_ROOT.glob("*/task_cfg.py")):
        module = f"r2s2r.tasks.{path.parent.name}.task_cfg"
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            for decorator in getattr(node, "decorator_list", ()):
                call = decorator if isinstance(decorator, ast.Call) else None
                if call is None or getattr(call.func, "id", None) != "register_task":
                    continue
                if len(call.args) == 1 and isinstance(call.args[0], ast.Constant):
                    entries[call.args[0].value] = f"{module}:{node.name}"
    if name not in entries:
        raise KeyError(f"No task '{name}'; available: {sorted(entries)}")
    return entries[name]
