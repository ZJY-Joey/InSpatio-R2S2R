# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import imageio.v2 as imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass(frozen=True)
class SourceEpisode:
    row: dict[str, Any]
    table: pa.Table
    videos: dict[str, Path]


class LeRobotV21Source:
    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.meta_dir = self.root / "meta"
        self.info = json.loads((self.meta_dir / "info.json").read_text())
        self.episode_rows = _read_jsonl(self.meta_dir / "episodes.jsonl")
        self.fps = float(self.info["fps"])
        self.chunk_size = int(self.info.get("chunks_size", 1000))
        self.data_path = str(
            self.info.get(
                "data_path",
                "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            )
        )
        self.video_path = str(
            self.info.get(
                "video_path",
                "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            )
        )
        self.video_keys = tuple(
            key
            for key, feature in self.info.get("features", {}).items()
            if isinstance(feature, dict) and feature.get("dtype") == "video"
        )

    def episodes(self) -> Iterator[SourceEpisode]:
        for row in self.episode_rows:
            values = self._path_values(row)
            parquet_path = self.root / self.data_path.format(**values)
            if not parquet_path.is_file():
                raise FileNotFoundError(f"episode parquet not found: {parquet_path}")
            videos = {
                key: self.root / self.video_path.format(**values, video_key=key)
                for key in tuple(row.get("video_keys") or self.video_keys)
            }
            missing = [str(path) for path in videos.values() if not path.is_file()]
            if missing:
                raise FileNotFoundError(f"episode videos not found: {', '.join(missing)}")
            yield SourceEpisode(row=dict(row), table=pq.read_table(parquet_path), videos=videos)

    def inline_images(self, table: pa.Table) -> dict[str, np.ndarray]:
        image_keys = {
            key
            for key, feature in self.info.get("features", {}).items()
            if isinstance(feature, dict) and feature.get("dtype") == "image"
        }
        return {
            key: np.asarray(table[key].to_pylist())
            for key in image_keys
            if key in table.column_names
        }

    def columns_without_images(self, table: pa.Table) -> dict[str, Any]:
        images = set(self.inline_images(table))
        return {
            key: _coerce_column(values)
            for key, values in table.to_pydict().items()
            if key not in images
        }

    def _path_values(self, row: dict[str, Any]) -> dict[str, Any]:
        episode_index = int(row["episode_index"])
        return {
            "episode_chunk": episode_index // self.chunk_size,
            "episode_index": episode_index,
            "episode_file": str(row.get("file_stem") or f"episode_{episode_index:06d}"),
        }


def video_frames(path: Path) -> Iterator[np.ndarray]:
    reader = cast(Any, imageio.get_reader(str(path)))
    try:
        for frame in reader:
            yield np.asarray(frame)
    finally:
        reader.close()


def write_common_metadata(source: LeRobotV21Source, output: Path, data_format: str) -> None:
    meta_dir = output / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    info = _converted_info(source.info, data_format)
    info["dataset_format"] = data_format
    info["codebase_version"] = {
        "lerobot_v3": "v3.0",
        "hdf5": "hdf5",
        "mcap": "mcap",
    }[data_format]
    if data_format == "lerobot_v3":
        info.update(
            data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            data_files_size_in_mb=100,
            video_files_size_in_mb=500,
        )
    else:
        suffix = "hdf5" if data_format == "hdf5" else "mcap"
        info.update(
            data_path=f"data/chunk-{{episode_chunk:03d}}/episode_{{episode_index:06d}}.{suffix}",
            embedded_images=True,
            total_videos=0,
        )
        info.pop("video_path", None)
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    _copy_optional(source.meta_dir / "stats.json", meta_dir / "stats.json")
    _copy_optional(source.meta_dir / "tasks.jsonl", meta_dir / "tasks.jsonl")
    for row in source.episode_rows:
        if path := row.get("alignment_path"):
            copy_sample_alignment(source.root, output, path, path)
    _write_episode_rows(source.episode_rows, meta_dir / "episodes.jsonl", data_format)
    marker = json.loads((source.meta_dir / "quality_split.json").read_text())
    marker["dataset_format"] = data_format
    (meta_dir / "quality_split.json").write_text(json.dumps(marker, indent=2) + "\n")


def link_or_copy(source: Path, target: Path) -> None:
    """Hard-link a large recorded file into an export, or copy it on another filesystem.

    Depth and video files are never rewritten once an episode is saved, so the export
    and the recording can share them: no time or space is spent on a second copy of
    ~180 GB of depth per dataset. Both names keep the data until both are deleted.
    """
    try:
        os.link(source, target)
    except OSError:  # Another filesystem, or links not supported.
        shutil.copy2(source, target)


def copy_sample_alignment(source: Path, output: Path, old_path: str, new_path: str) -> None:
    """Preserve sampled frame order and native uint16 depth through export."""
    manifest = (source / old_path).resolve()
    if not manifest.is_relative_to(source.resolve()) or manifest.name != "alignment.json":
        raise ValueError(f"invalid collection alignment path: {old_path}")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    dest = (output / new_path).resolve()
    if not dest.is_relative_to(output.resolve()) or dest.name != "alignment.json":
        raise ValueError(f"invalid export alignment path: {new_path}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for name in metadata["depth_files"].values():
        path = (manifest.parent / name).resolve()
        if path.parent != manifest.parent or path.name != name or path.suffix != ".npy":
            raise ValueError(f"invalid depth file name: {name}")
        link_or_copy(path, dest.parent / name)
    if metadata.get("raw_vector_file") == "vectors.npz":
        shutil.copy2(manifest.parent / "vectors.npz", dest.parent / "vectors.npz")
    shutil.copy2(manifest, dest)


def _converted_info(source_info: dict[str, Any], data_format: str) -> dict[str, Any]:
    info = dict(source_info)
    if data_format == "lerobot_v3":
        return info
    info["features"] = {
        key: _converted_feature(feature) for key, feature in source_info.get("features", {}).items()
    }
    return info


def _converted_feature(feature: Any) -> Any:
    if not isinstance(feature, dict) or feature.get("dtype") != "video":
        return feature
    converted = dict(feature)
    converted["dtype"] = "image"
    return converted


def _write_episode_rows(rows: list[dict[str, Any]], path: Path, data_format: str) -> None:
    source_rows = []
    for row in rows:
        output_row = dict(row)
        if data_format != "lerobot_v3":
            output_row.pop("video_keys", None)
        source_rows.append(output_row)
    path.write_text("".join(json.dumps(row) + "\n" for row in source_rows))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _copy_optional(source: Path, target: Path) -> None:
    if source.is_file():
        shutil.copy2(source, target)


def _coerce_column(values: list[Any]) -> np.ndarray | list[Any]:
    if not values:
        return np.asarray(values)
    array = np.asarray(values)
    if array.dtype != object:
        return array
    try:
        return np.stack([np.asarray(value) for value in values])
    except ValueError:
        return values


__all__ = [
    "LeRobotV21Source",
    "SourceEpisode",
    "video_frames",
    "write_common_metadata",
]
