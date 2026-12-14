"""Station contracts: static geometry, calibration result and simulation config of a station.

Typed, lenient models of the three ``v0`` JSON records that real2sim reads and writes today:

- ``r2s2r.piper_dual_station/v0`` (``stations/<station>/station.json``): arm bases, poses,
  obstacles and clearances of the physical station;
- ``r2s2r.piper_station_calibration/v0``: the calibrated cameras and arm bases;
- ``r2s2r.station_simulation/v0`` (``stations/<station>/simulation.json``): how the station is
  simulated when a world is assembled.

The models check the fields every reader relies on and keep every other field (``extra="allow"``),
so existing files validate unchanged. Depends only on pydantic and the standard library.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

STATION_SPEC = "r2s2r.piper_dual_station/v0"
CALIBRATION_SPEC = "r2s2r.piper_station_calibration/v0"
SIMULATION_SPEC = "r2s2r.station_simulation/v0"


class _Record(BaseModel):
    model_config = ConfigDict(extra="allow")


class Pose(_Record):
    """A rigid transform as the calibration writes it: a 4x4 matrix, metres."""

    matrix: list[list[float]]

    @field_validator("matrix")
    @classmethod
    def _four_by_four(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) != 4 or any(len(row) != 4 for row in value):
            raise ValueError("matrix must be 4x4")
        return value


# ---- r2s2r.piper_dual_station/v0 -------------------------------------------------------------


class ArmBase(_Record):
    base_xyz: tuple[float, float, float]
    base_yaw_deg: float


class StationGeometry(_Record):
    """``station.json``: the station frame, arm bases and the arms' named joint poses."""

    spec: Literal["r2s2r.piper_dual_station/v0"]
    frame: str
    arms: dict[str, ArmBase] = Field(min_length=1)
    home_deg: list[float]
    lift_deg: list[float] | None = None
    obstacles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    clearance: dict[str, float] = Field(default_factory=dict)


# ---- r2s2r.piper_station_calibration/v0 ------------------------------------------------------


class CalibrationCamera(_Record):
    intrinsics: dict[str, Any]
    parent: str | None = None


class CalibrationArm(_Record):
    T_world_base: Pose
    joint_offsets_rad: list[float] = Field(default_factory=list)


class StationCalibration(_Record):
    """A calibration result: cameras (intrinsics and poses) and, when solved, the arm bases."""

    spec: Literal["r2s2r.piper_station_calibration/v0"]
    cameras: dict[str, CalibrationCamera] = Field(min_length=1)
    arms: dict[str, CalibrationArm] | None = None


# ---- r2s2r.station_simulation/v0 -------------------------------------------------------------


class SimulationRobot(_Record):
    base_link: str
    gripper: dict[str, Any] | None = None


class StationSimulation(_Record):
    """``simulation.json``: physics rate, robot import settings, cameras and dataset layout."""

    spec: Literal["r2s2r.station_simulation/v0"]
    physics_hz: int = Field(gt=0)
    robot: SimulationRobot
    cameras: dict[str, Any] | list[Any] | None = None
    dataset: dict[str, Any] | None = None


def _load(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    return json.loads(Path(source).read_text(encoding="utf-8"))


def validate_station(source: str | Path | dict[str, Any]) -> StationGeometry:
    """Validate a ``r2s2r.piper_dual_station/v0`` record (a path or an already loaded dict)."""
    return StationGeometry.model_validate(_load(source))


def validate_calibration(source: str | Path | dict[str, Any]) -> StationCalibration:
    """Validate a ``r2s2r.piper_station_calibration/v0`` record."""
    return StationCalibration.model_validate(_load(source))


def validate_simulation(source: str | Path | dict[str, Any]) -> StationSimulation:
    """Validate a ``r2s2r.station_simulation/v0`` record."""
    return StationSimulation.model_validate(_load(source))
