"""World contracts: the records that world building writes next to the USD layers.

- ``r2s2r.world_station/v0``: ``station.json`` of an assembled world (table, surroundings,
  lights, arms, cameras and the dataset layout of the station layer);
- ``r2s2r.object_asset/v0``: one imported object (USD and its layers with checksums, extent,
  convex hull, physics).

Lenient models: they check what readers rely on and keep every other field, so the records that
real2sim writes today validate unchanged. Depends only on pydantic and the standard library.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

WORLD_STATION_SPEC = "r2s2r.world_station/v0"
OBJECT_SPEC = "r2s2r.object_asset/v0"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class _Record(BaseModel):
    model_config = ConfigDict(extra="allow")


class WorldStation(_Record):
    """``station.json`` of a world: the station layer as assembled from calibration and simulation."""

    spec: Literal["r2s2r.world_station/v0"]
    source: Any = None
    physics_hz: int = Field(gt=0)
    table: dict[str, Any]
    surroundings: dict[str, Any] | None = None
    lights: dict[str, Any] | None = None
    looks: Any = None
    arms: dict[str, Any] = Field(min_length=1)
    cameras: dict[str, Any] = Field(min_length=1)
    dataset: dict[str, Any]
    collect: dict[str, Any] | None = None


class ObjectAsset(_Record):
    """An imported object: its USD, the layers it references and its geometry and physics."""

    spec: Literal["r2s2r.object_asset/v0"]
    name: str = Field(min_length=1)
    source: Any = None
    usd: str
    layers: dict[str, str] = Field(default_factory=dict)
    extent_m: tuple[tuple[float, float, float], tuple[float, float, float]]
    hull_m: list[tuple[float, float, float]]
    yaw_symmetry_deg: float
    physics: dict[str, Any]
    role: str = "object"
    labels: dict[str, str] | None = None
    collider_mode: str = "convexHull"

    @field_validator("layers")
    @classmethod
    def _checksums(cls, value: dict[str, str]) -> dict[str, str]:
        bad = [path for path, digest in value.items() if not _SHA256.fullmatch(digest)]
        if bad:
            raise ValueError(f"layers without a sha256 hex digest: {bad}")
        return value


def _load(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    return json.loads(Path(source).read_text(encoding="utf-8"))


def validate_world_station(source: str | Path | dict[str, Any]) -> WorldStation:
    """Validate a ``r2s2r.world_station/v0`` record (a path or an already loaded dict)."""
    return WorldStation.model_validate(_load(source))


def validate_object_asset(source: str | Path | dict[str, Any]) -> ObjectAsset:
    """Validate a ``r2s2r.object_asset/v0`` record."""
    return ObjectAsset.model_validate(_load(source))
