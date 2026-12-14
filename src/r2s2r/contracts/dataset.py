"""Dataset contracts: the metadata of a LeRobot v2.1 dataset and its r2s2r sidecar.

- ``meta/info.json``: codebase version, counts, fps, path templates and features;
- ``meta/episodes.jsonl`` and ``meta/tasks.jsonl``: one record per line;
- the sidecar (draft): ``alignment.json`` of an episode's native streams (``source_time`` per
  camera, ``clock``), read by ``r2s2r.datasets.episode_log``.

Lenient models: they check what readers rely on and keep every other field. Depends only on
pydantic and the standard library.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CODEBASE_VERSION = "v2.1"


class _Record(BaseModel):
    model_config = ConfigDict(extra="allow")


class Feature(_Record):
    dtype: str
    shape: list[int]
    names: Any = None


class DatasetInfo(_Record):
    """``meta/info.json`` of a LeRobot v2.1 dataset."""

    codebase_version: Literal["v2.1"]
    robot_type: str | None = None
    total_episodes: int = Field(ge=0)
    total_frames: int = Field(ge=0)
    total_tasks: int = Field(ge=0)
    total_videos: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    chunks_size: int = Field(gt=0)
    fps: float = Field(gt=0)
    splits: dict[str, str] = Field(default_factory=dict)
    data_path: str
    video_path: str | None = None
    features: dict[str, Feature] = Field(min_length=1)

    @model_validator(mode="after")
    def _videos_need_a_path(self) -> DatasetInfo:
        if any(f.dtype == "video" for f in self.features.values()) and not self.video_path:
            raise ValueError("video features need video_path")
        return self

    @property
    def video_keys(self) -> list[str]:
        return [key for key, feature in self.features.items() if feature.dtype == "video"]


class EpisodeRecord(_Record):
    """One line of ``meta/episodes.jsonl``."""

    episode_index: int = Field(ge=0)
    tasks: list[str]
    length: int = Field(ge=0)


class TaskRecord(_Record):
    """One line of ``meta/tasks.jsonl``."""

    task_index: int = Field(ge=0)
    task: str


class SidecarAlignment(_Record):
    """Draft: ``alignment.json`` of a sidecar folder (native camera timestamps and their clock)."""

    source_time: dict[str, list[float]]
    clock: str = "host_seconds"


def _load(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    return json.loads(Path(source).read_text(encoding="utf-8"))


def _jsonl(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def validate_info(source: str | Path | dict[str, Any]) -> DatasetInfo:
    """Validate ``meta/info.json`` (a path or an already loaded dict)."""
    return DatasetInfo.model_validate(_load(source))


def validate_episodes(path: str | Path) -> list[EpisodeRecord]:
    """Validate every line of ``meta/episodes.jsonl``."""
    return [EpisodeRecord.model_validate(row) for row in _jsonl(path)]


def validate_tasks(path: str | Path) -> list[TaskRecord]:
    """Validate every line of ``meta/tasks.jsonl``."""
    return [TaskRecord.model_validate(row) for row in _jsonl(path)]


def validate_meta(root: str | Path) -> DatasetInfo:
    """Validate ``meta/`` of a dataset root and check the counts info.json records."""
    meta = Path(root) / "meta"
    info = validate_info(meta / "info.json")
    episodes = validate_episodes(meta / "episodes.jsonl")
    tasks = validate_tasks(meta / "tasks.jsonl")
    if len(episodes) != info.total_episodes:
        raise ValueError(
            f"info.json says {info.total_episodes} episodes, episodes.jsonl has {len(episodes)}"
        )
    if len(tasks) != info.total_tasks:
        raise ValueError(f"info.json says {info.total_tasks} tasks, tasks.jsonl has {len(tasks)}")
    if sum(e.length for e in episodes) != info.total_frames:
        raise ValueError("episode lengths do not add up to total_frames")
    return info
