"""Versioned contract models for Stage-1 to Stage-2 split collect assets.

Defines the exact JSON schemas consumed by Stage-2 simulation data collection:
``inspatio.assets/v2`` (``asset_manifest.json``), ``inspatio.mounts/v1`` (``mounts.json``) and
``kinematics/robot.json``. Pure Pydantic models with no simulator or ML dependencies.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

MANIFEST_SCHEMA = "inspatio.assets/v2"
MOUNTS_SCHEMA = "inspatio.mounts/v1"
ROBOT_ROOT_NAME = "Robot"


class _ContractModel(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False, validate_default=True)


class TcpSpec(_ContractModel):
    name: str
    link: str
    offset_m: list[float] = Field(min_length=3, max_length=3)
    axes: str


class ArmKinematicsRecord(_ContractModel):
    urdf: str
    prim: str
    root_pose: list[float] = Field(min_length=7, max_length=7)
    base_pose: list[list[float]]
    joint_limits: dict[str, list[float]]
    usd_link_poses_in_base: dict[str, list[list[float]]]


class RobotKinematicsFile(_ContractModel):
    arm_joints: list[str]
    gripper_joints: list[str]
    gripper_max_opening_m: float
    tcp: TcpSpec
    arms: dict[str, ArmKinematicsRecord]

    @property
    def finger_count(self) -> int:
        """Number of independently described finger axes per arm."""
        return len(self.gripper_joints)

    @classmethod
    def from_parts(
        cls,
        *,
        arm_joints: list[str],
        finger_joints: list[str],
        max_opening_m: float,
        tcp: dict[str, Any],
        arms: dict[str, dict[str, Any]],
    ) -> RobotKinematicsFile:
        return cls.model_validate(
            {
                "arm_joints": arm_joints,
                "gripper_joints": finger_joints,
                "gripper_max_opening_m": max_opening_m,
                "tcp": tcp,
                "arms": arms,
            }
        )


class MountEntry(_ContractModel):
    usd: str
    T_scene_robot: list[list[float]]
    no_collision: list[list[str]]
    date: str
    source: str


class MountsFile(_ContractModel):
    schema_id: Literal["inspatio.mounts/v1"] = Field(alias="schema", default=MOUNTS_SCHEMA)
    frames: dict[str, str]
    robots: dict[str, MountEntry]


class FileDigestEntry(_ContractModel):
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class SceneEntry(_ContractModel):
    left_wall_x_m: float
    backdrop_y_m: float


class ContainerEntry(_ContractModel):
    inner_half_extent_m: list[PositiveFloat] = Field(min_length=2, max_length=2)
    outer_half_extent_m: list[PositiveFloat] = Field(min_length=2, max_length=2)
    wall_thickness_m: PositiveFloat

    @model_validator(mode="after")
    def check_wall_bounds(self) -> ContainerEntry:
        for inner, outer in zip(self.inner_half_extent_m, self.outer_half_extent_m, strict=True):
            if outer < inner or outer - inner > self.wall_thickness_m + 1e-12:
                raise ValueError("container planning walls must enclose the cavity and outer hull")
        return self


class AssetManifestFile(_ContractModel):
    schema_id: Literal["inspatio.assets/v2"] = Field(alias="schema", default=MANIFEST_SCHEMA)
    provenance: dict[str, Any]
    scenes: dict[str, SceneEntry]
    robots: dict[str, dict[str, Any]]
    objects: dict[str, dict[str, Any]] = Field(default_factory=dict)
    containers: dict[str, ContainerEntry] = Field(default_factory=dict)
    files: list[FileDigestEntry] = Field(default_factory=list)
