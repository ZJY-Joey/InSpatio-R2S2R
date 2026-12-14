"""The layout of one collection (a run) on disk, and small atomic-write helpers.

runs/<name>/
├── plan.json            the plan: task, count, seed, config snapshot and hash
├── episodes.jsonl       one EpisodeSpec per line
└── episodes/<id>/
    ├── physics.json     physics stage result (success, every attempt, sampled randomization values)
    ├── physics.npz      successful trajectory: per row observations, actions, phase and replay state
    ├── videos/          render stage: the three camera videos (finalize hard-links them into the
    │                    dataset; clean deletes those already in a dataset)
    ├── render.json      render stage result (look, camera parameters, frame count)
    └── receipt.json     acceptance receipt
"""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from r2s2r.collect.experts.context import EpisodeSpec


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot write this type to JSON: {type(value)}")


def write_json(path: Path, value) -> None:
    """Write a temporary file, then rename it: other processes see either the whole file or none."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=1, default=_plain) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_npz(path: Path, **arrays) -> None:
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


class RunStore:
    def __init__(self, run_dir: Path):
        self.root = Path(run_dir)
        self.plan_path = self.root / "plan.json"
        self.specs_path = self.root / "episodes.jsonl"

    def plan(self) -> dict:
        if not self.plan_path.exists():
            raise FileNotFoundError(
                f"{self.root} has no plan.json; run `r2s2r.cli.collect plan` first"
            )
        return read_json(self.plan_path)

    def specs(self) -> list[EpisodeSpec]:
        lines = self.specs_path.read_text(encoding="utf-8").splitlines()
        return [EpisodeSpec.from_json(line) for line in lines if line.strip()]

    def shard(self, index: int, count: int) -> list[EpisodeSpec]:
        """The specs of shard `index` (of `count`). Shards do not overlap."""
        if not 0 <= index < count:
            raise ValueError(f"the shard index must be between 0 and {count - 1}, got {index}")
        return [spec for position, spec in enumerate(self.specs()) if position % count == index]

    def episode_dir(self, episode_id: str) -> Path:
        return self.root / "episodes" / episode_id

    def result(self, episode_id: str, stage: str) -> dict | None:
        """The result file of one stage, or None before it ran. stage is physics, render or receipt."""
        path = self.episode_dir(episode_id) / f"{stage}.json"
        return read_json(path) if path.exists() else None

    @contextmanager
    def claim(self, episode_id: str, stage: str):
        """Lock one stage of one episode. Gives None when the lock is taken (another process works on it)."""
        folder = self.episode_dir(episode_id)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / f".{stage}.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield None
                return
            yield folder
