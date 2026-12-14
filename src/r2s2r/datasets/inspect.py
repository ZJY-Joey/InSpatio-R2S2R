"""Check that a LeRobot v2.1 dataset is self-consistent, and draw a contact sheet of its frames.

    python -m r2s2r.datasets.inspect DATASET_DIR [--sheet SHEET.jpg]

``validate_dataset`` reads ``meta/`` through ``r2s2r.contracts.dataset`` and then every episode:
Parquet rows against the recorded length, timestamps against frame index / fps, the global index,
the width of every vector feature, and the frame count of every video. It starts no simulator;
pyarrow, imageio-ffmpeg and Pillow are imported inside the functions that need them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from r2s2r.contracts.dataset import (
    DatasetInfo,
    validate_episodes,
    validate_info,
    validate_tasks,
)
from r2s2r.datasets.schema import EXTRA_PATH
from r2s2r.datasets.writer import count_video_frames, read_video_frame

_LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _episode_paths(info: DatasetInfo, index: int) -> tuple[str, dict[str, str]]:
    chunk = index // info.chunks_size
    data = info.data_path.format(episode_chunk=chunk, episode_index=index)
    videos = {
        key: info.video_path.format(episode_chunk=chunk, episode_index=index, video_key=key)
        for key in info.video_keys
    }
    return data, videos


def _check_parquet(
    path: Path, index: int, length: int, first: int, fps: float, vectors: dict[str, int]
) -> list[str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    prefix = f"episode {index}: Parquet {path.name}"
    try:
        with path.open("rb") as stream:
            if stream.read(len(_LFS_HEADER)) == _LFS_HEADER:
                return [f"{prefix} is a Git LFS pointer; fetch {path}"]
            stream.seek(0)
            table = pq.read_table(stream)
            columns = table.to_pydict()
    except FileNotFoundError:
        return [f"{prefix} is missing"]
    except (OSError, pa.ArrowInvalid, UnicodeDecodeError) as error:
        return [f"{prefix} could not be decoded: {error}"]

    problems = []
    missing = {"timestamp", "index", *vectors} - columns.keys()
    if missing:
        problems.append(f"{prefix} is missing columns: {', '.join(sorted(missing))}")
    if table.num_rows != length:
        problems.append(f"episode {index}: Parquet rows differ from the length in meta")
    elif "timestamp" in columns:
        timestamps = np.asarray(columns["timestamp"])
        if timestamps.shape != (length,) or timestamps.dtype.kind not in "iuf":
            problems.append(f"episode {index}: timestamp must contain numbers")
        elif not np.allclose(timestamps, np.arange(length) / fps, atol=1e-5):
            problems.append(f"episode {index}: timestamp is not frame_index / fps")
    if "index" in columns and columns["index"] != list(range(first, first + length)):
        problems.append(f"episode {index}: the global index is not contiguous")
    for key, width in vectors.items():
        if any(not isinstance(row, list) or len(row) != width for row in columns.get(key, [])):
            problems.append(f"episode {index}: {key} is not {width}-dimensional")
    return problems


def validate_dataset(dataset_dir: Path) -> dict:
    """Check every episode's Parquet file, videos and metadata against each other.

    Raises ``ValueError`` (a pydantic ``ValidationError`` for malformed metadata) listing every
    inconsistency found. Returns a summary: ``episodes``, ``frames``, ``fps``, ``robot_type``,
    ``tasks``, ``video_keys`` and ``seconds_per_episode`` (shortest and longest).
    """
    root = Path(dataset_dir)
    meta = root / "meta"
    info = validate_info(meta / "info.json")
    episodes = validate_episodes(meta / "episodes.jsonl")
    tasks = validate_tasks(meta / "tasks.jsonl")
    fps = info.fps
    problems: list[str] = []
    if len(episodes) != info.total_episodes:
        problems.append(
            f"episodes.jsonl has {len(episodes)} episodes, info.json says {info.total_episodes}"
        )
    if len(tasks) != info.total_tasks:
        problems.append(f"tasks.jsonl has {len(tasks)} tasks, info.json says {info.total_tasks}")
    if [episode.episode_index for episode in episodes] != list(range(len(episodes))):
        problems.append("episode_index in episodes.jsonl is not 0, 1, 2, ...")
    extra = root / EXTRA_PATH
    if extra.is_file() and len(read_jsonl(extra)) != len(episodes):
        problems.append(f"{EXTRA_PATH} and episodes.jsonl list different numbers of episodes")
    vectors = {
        key: feature.shape[0]
        for key, feature in info.features.items()
        if feature.dtype.startswith("float") and len(feature.shape) == 1 and feature.shape[0] > 1
    }
    total = 0
    for episode in episodes:
        index, length = episode.episode_index, episode.length
        data, videos = _episode_paths(info, index)
        problems.extend(_check_parquet(root / data, index, length, total, fps, vectors))
        for key, path in videos.items():
            video = root / path
            frames = -1
            if video.is_file():
                try:
                    with video.open("rb") as stream:
                        if stream.read(len(_LFS_HEADER)) == _LFS_HEADER:
                            problems.append(
                                f"episode {index}: video {key} is a Git LFS pointer; fetch {path}"
                            )
                            continue
                    frames = count_video_frames(video)
                except (OSError, RuntimeError):
                    problems.append(f"episode {index}: video {key} could not be decoded ({path})")
                    continue
            if frames != length:
                problems.append(f"episode {index}: video {key} has {frames} frames, not {length}")
        total += length
    if total != info.total_frames:
        problems.append(f"{total} frames in all, info.json says {info.total_frames}")
    if problems:
        raise ValueError("dataset is not self-consistent:\n  " + "\n  ".join(problems))
    lengths = [episode.length for episode in episodes] or [0]
    return {
        "episodes": len(episodes),
        "frames": total,
        "fps": fps,
        "robot_type": info.robot_type,
        "tasks": [task.task for task in tasks],
        "video_keys": info.video_keys,
        "seconds_per_episode": [round(min(lengths) / fps, 1), round(max(lengths) / fps, 1)],
    }


def contact_sheet(root: Path, destination: Path, episodes: int = 4, columns: int = 5) -> None:
    """One row per episode: evenly spaced frames, the cameras stacked vertically. For people."""
    from PIL import Image

    root = Path(root)
    info = validate_info(root / "meta/info.json")
    listing = validate_episodes(root / "meta/episodes.jsonl")[:episodes]
    rows = []
    for episode in listing:
        _, videos = _episode_paths(info, episode.episode_index)
        tiles = []
        for frame in np.linspace(0, episode.length - 1, columns).astype(int):
            views = [
                read_video_frame(root / path, int(frame))[::2, ::2] for path in videos.values()
            ]
            tiles.append(np.vstack(views))
        rows.append(np.hstack(tiles))
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(rows)).save(destination, quality=90)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--sheet", type=Path, help="write a contact sheet of frames to this path")
    args = parser.parse_args(argv)
    sys.stdout.write(json.dumps(validate_dataset(args.dataset), ensure_ascii=False, indent=1))
    sys.stdout.write("\n")
    if args.sheet:
        contact_sheet(args.dataset, args.sheet)
        sys.stdout.write(f"contact sheet: {args.sheet}\n")


if __name__ == "__main__":
    main()
