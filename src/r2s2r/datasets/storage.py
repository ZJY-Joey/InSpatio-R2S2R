"""LeRobot v2.1 episode paths, channel names and JSON metadata writing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STATE = "observations.state.qpos"
ACTION = "action.qpos"
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def image_key(camera: str) -> str:
    return f"observation.images.{camera}"


def data_path(episode: int, chunk_size: int) -> str:
    return DATA_PATH.format(episode_chunk=episode // chunk_size, episode_index=episode)


def video_path(episode: int, chunk_size: int, camera: str) -> str:
    return VIDEO_PATH.format(
        episode_chunk=episode // chunk_size, episode_index=episode, video_key=image_key(camera)
    )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
