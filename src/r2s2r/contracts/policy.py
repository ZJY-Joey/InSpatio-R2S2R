"""Policy contract: ``PolicyCard``, the card next to a policy package's weights.

One model for every framework. It requires what any server or station needs to know about a
package (``policy_type``, ``model_id``, the weights file and its sha256) and gives typed access to
the observation and action dimensions and the control rate. Framework-specific sections are preserved.
``r2s2r.policies.<framework>`` keeps its own stricter checks. Depends only on
pydantic and the standard library.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CARD_FILE = "card.json"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class Weights(BaseModel):
    model_config = ConfigDict(extra="allow")

    file: str = Field(min_length=1)
    sha256: str | None = None

    @field_validator("sha256")
    @classmethod
    def _hex(cls, value: str | None) -> str | None:
        if value is not None and not _SHA256.fullmatch(value):
            raise ValueError("sha256 must be 64 lowercase hex digits")
        return value


class PolicyCard(BaseModel):
    """The card of a policy package, common to every framework."""

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    policy_type: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    weights: Weights
    observation_dim: int | None = Field(default=None, gt=0)
    action_dim: int | None = Field(default=None, gt=0)
    control_hz: float | None = Field(default=None, gt=0)
    action: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _consistent_rate(self) -> PolicyCard:
        period = (self.action or {}).get("period_s")
        if period is not None and not float(period) > 0:
            raise ValueError("action.period_s must be positive")
        disagree = period is not None and abs((self.control_hz or 0) * float(period) - 1.0) > 1e-6
        if self.control_hz is not None and disagree:
            raise ValueError("control_hz and action.period_s disagree")
        return self

    @property
    def rate_hz(self) -> float | None:
        """Control rate declared by the package."""
        return self.control_hz

    @property
    def action_size(self) -> int | None:
        """Number of scalar actions per step."""
        return self.action_dim

    def verify_weights(self, package: str | Path) -> None:
        """Raise ValueError if the weights file is missing or does not match the recorded sha256."""
        path = Path(package) / self.weights.file
        if not path.is_file():
            raise ValueError(f"{path} does not exist")
        if self.weights.sha256 is not None:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != self.weights.sha256:
                raise ValueError(f"{path} does not match the sha256 in {CARD_FILE}")


def validate_card(source: str | Path | dict[str, Any]) -> PolicyCard:
    """Validate a card: a dict, a ``card.json`` path or a package directory holding one."""
    if isinstance(source, dict):
        return PolicyCard.model_validate(source)
    path = Path(source)
    if path.is_dir():
        path = path / CARD_FILE
    return PolicyCard.model_validate(json.loads(path.read_text(encoding="utf-8")))
