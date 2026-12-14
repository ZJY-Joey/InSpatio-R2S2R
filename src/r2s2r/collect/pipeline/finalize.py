"""Combine the accepted episodes of a collection into one LeRobot v2.1 dataset. No simulator.

Episodes are numbered consecutively in id order. In the render stage every shard writes only its own
episode folders and numbers are assigned here, so parallel collection never competes for numbers.

Videos are hard-linked into the dataset: dataset and run folder each have a path, the disk holds one
copy, and deleting either side leaves the other intact.
When the folders are on different file systems (or hard links are unsupported) it falls back to copying.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from itertools import groupby
from pathlib import Path

import numpy as np

from r2s2r.datasets import schema
from r2s2r.datasets.writer import (
    episode_columns,
    stats,
    write_jsonl,
    write_meta,
    write_parquet,
)

from .store import RunStore, read_json
from .validate import validate_episode


def phase_segments(phases) -> list:
    """Per-row phase names -> [[phase, first frame, end frame (exclusive)], ...]."""
    segments, start = [], 0
    for name, group in groupby(phases):
        length = len(list(group))
        segments.append([str(name), start, start + length])
        start += length
    return segments


def link_or_copy(source: Path, target: Path) -> bool:
    """Hard-link source to target, or copy when that fails. Returns whether a hard link was made."""
    try:
        os.link(source, target)
        return True
    except OSError:
        shutil.copy2(source, target)
        return False


def finalize(run_dir: Path, dataset_dir: Path) -> None:
    store = RunStore(run_dir)
    plan = store.plan()
    dataset_dir = Path(dataset_dir)
    if dataset_dir.exists():
        raise FileExistsError(
            f"{dataset_dir} exists. A dataset is written once, never appended; choose another folder or move the old one"
        )
    accepted = []
    for spec in store.specs():
        receipt = store.result(spec.episode_id, "receipt")
        if receipt is None and store.result(spec.episode_id, "render") is not None:
            receipt = validate_episode(store, spec.episode_id)
        if receipt and receipt["accepted"]:
            accepted.append(spec.episode_id)
    if not accepted:
        raise RuntimeError(f"{run_dir} has no accepted episode")
    fps = plan["control_hz"]
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{dataset_dir.name}-", dir=dataset_dir.parent))
    try:
        tasks, episodes, extras, episode_stats, first_index = {}, [], [], [], 0
        linked = copied = 0
        for episode_index, episode_id in enumerate(sorted(accepted)):
            folder = store.episode_dir(episode_id)
            physics, render = read_json(folder / "physics.json"), read_json(folder / "render.json")
            with np.load(folder / "physics.npz") as archive:
                qpos, action, phases = archive["qpos"], archive["action"], archive["phase"]
            final = physics["attempts"][-1]
            task = final["instruction"]["en"]
            task_index = tasks.setdefault(task, len(tasks))
            columns = episode_columns(qpos, action, fps, episode_index, first_index, task_index)
            write_parquet(
                work / schema.DATA_PATH.format(**schema.paths_for(episode_index)), columns
            )
            summary = {key: stats(values) for key, values in columns.items()}
            for camera, key in schema.CAMERAS.items():
                feature = schema.image_key(camera)
                target = work / schema.VIDEO_PATH.format(
                    **schema.paths_for(episode_index, video_key=feature)
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                source = folder / "videos" / f"{key}.mp4"
                if not source.is_file():
                    raise FileNotFoundError(
                        f"{source} does not exist. If `r2s2r.cli.collect clean` deleted the videos, run render again first"
                    )
                if link_or_copy(source, target):
                    linked += 1
                else:
                    copied += 1
                summary[feature] = {
                    name: np.asarray(value)
                    for name, value in render["image_stats"][feature].items()
                }
            count = len(action)
            variant = physics["spec"]["variant"]
            episodes.append(
                {
                    "episode_index": episode_index,
                    "tasks": [task],
                    "length": count,
                    "source_episode_id": episode_id,
                    **dict(variant.items()),
                }
            )
            extras.append(
                {
                    "episode_index": episode_index,
                    "episode_id": episode_id,
                    "task_name": plan["task"],
                    "spec": physics["spec"],
                    "instruction": final["instruction"],
                    "expert": physics["expert"],
                    "attempts": len(physics["attempts"]),
                    "success_checks": final["checks"],
                    "randomization": {**final["randomization"], **render["randomization"]},
                    "objects": physics["objects"],
                    "containers": physics["containers"],
                    "control_hz": physics["control_hz"],
                    "physics_hz": physics["physics_hz"],
                    "phases": phase_segments(phases),
                    "code_commit": plan["code_commit"],
                    "code_dirty": plan["code_dirty"],
                }
            )
            episode_stats.append(summary)
            first_index += count
        write_meta(
            work,
            fps,
            episodes,
            episode_stats,
            tasks,
            first_index,
            split=plan["config"].get("dataset_split", "train"),
        )
        write_jsonl(work / schema.EXTRA_PATH, extras)
        work.chmod(0o755)
        work.rename(dataset_dir)
    finally:
        if work.exists():
            shutil.rmtree(work)
    print(
        f"wrote LeRobot dataset {dataset_dir} ({len(accepted)} episodes, {first_index} frames, fps={fps})"
    )
    if copied:
        print(
            f"note: {copied} videos were copied (dataset and run folder are on different file systems), so the videos take twice the space; "
            f"once the dataset is confirmed, `r2s2r.cli.collect clean` deletes the videos in the run folder"
        )
    else:
        print(
            f"{linked} videos are hard links sharing the data of the run folder; no extra space used"
        )
