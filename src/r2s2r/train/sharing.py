"""Checks for policy packages prepared for sharing."""

from __future__ import annotations

import re
import sys


def check_vector(name: str, values: object, width: int, *, mask: bool = False) -> None:
    """Keep only finite normalization vectors or a boolean mask of the expected width."""
    if not isinstance(values, list) or len(values) != width:
        raise ValueError(f"{name} must have {width} values")
    if mask:
        if not all(type(x) is bool for x in values):
            raise ValueError(f"{name} must be boolean")
    elif not all(type(x) in (int, float) and abs(x) <= sys.float_info.max for x in values):
        raise ValueError(f"invalid normalization values in {name}")


def check_tensor_name(name: str) -> None:
    """State-dict keys must be dotted identifiers, including numeric layer indices."""
    if (
        not isinstance(name, str)
        or name == "__metadata__"
        or not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", name)
    ):
        raise ValueError("--for-sharing requires plain tensor names without paths or expressions")


def sharing_model_id(model_id: str | None) -> str:
    """Require a deliberate label instead of inferring it from a private folder name."""
    if not model_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model_id):
        raise ValueError("--for-sharing needs --model-id with a short public name, not a path")
    return model_id


def check_settings(value: object) -> None:
    """Only plain identifiers and numeric settings may survive the export allowlist."""
    if isinstance(value, dict):
        for key, item in value.items():
            check_settings(key)
            check_settings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            check_settings(item)
    elif value is None or isinstance(value, (int, float)):
        return
    elif not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]*", value):
        raise ValueError("--for-sharing cannot include paths, expressions or free text in settings")
