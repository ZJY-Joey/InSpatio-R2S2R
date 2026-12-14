"""Clean up a collection: delete the videos in the run folder that are already in the dataset. No
simulator.

Only episodes that the dataset really holds are touched: they are matched by episode_id in the
dataset's meta/inspatio_episodes.jsonl, and the dataset must hold
all three videos of the episode. Every run numbers its episodes ep_000000, ep_000001, ..., so each
dataset row must also be this run's episode (same task and config hash as plan.json, same seed and
variant as the run's physics.json); one row that is not stops the clean before anything is
deleted. Their videos/, render.json and receipt.json are deleted, which undoes their render stage;
physics.npz and physics.json stay, so render can run again later (for example for another look, or
to finalize again).
Entries that are not in the dataset (physics failures, failed acceptance) are left for debugging.

By default finalize hard-links the videos, so dataset and run share the data: deleting the run side
frees no space, it only tidies the run folder.
When finalize fell back to copying (the folders are on different file systems), deleting the run
side does save a copy of the videos.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from r2s2r.datasets import schema

from .store import RunStore


def _not_from_run(store: RunStore, plan: dict, row: dict) -> str | None:
    """Why a dataset row is not this run's episode, or None when it is."""
    spec = row.get("spec")
    if not isinstance(spec, dict):
        return "the dataset row has no spec to compare"
    if row.get("task_name") != plan.get("task"):
        return f"task {row.get('task_name')!r}, the run's is {plan.get('task')!r}"
    if spec.get("config_hash") != plan.get("config_hash"):
        return f"config hash {spec.get('config_hash')}, the run's is {plan.get('config_hash')}"
    physics = store.result(row["episode_id"], "physics")
    if physics is None:
        return "the run has no physics result for it"
    for key in ("seed", "variant"):
        if physics["spec"].get(key) != spec.get(key):
            return f"{key} {spec.get(key)!r}, the run's is {physics['spec'].get(key)!r}"
    return None


def clean(run_dir: Path, dataset_dir: Path, dry_run: bool = False) -> dict:
    store = RunStore(run_dir)
    plan = store.plan()
    extra = Path(dataset_dir) / schema.EXTRA_PATH
    if not extra.is_file():
        raise FileNotFoundError(
            f"{extra} does not exist: no dataset of this run found. Run finalize first, or give the dataset folder with --dataset"
        )
    rows = [
        json.loads(line) for line in extra.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    # Check every row first: nothing is deleted unless the whole dataset belongs to this run
    for row in rows:
        episode_id, index = row["episode_id"], row["episode_index"]
        reason = _not_from_run(store, plan, row)
        if reason is not None:
            raise ValueError(
                f"{dataset_dir} is not a dataset of {run_dir}: {episode_id} has {reason}. "
                "Nothing was deleted; give this run's dataset with --dataset"
            )
        for camera in schema.CAMERAS:
            video = Path(dataset_dir) / schema.VIDEO_PATH.format(
                **schema.paths_for(index, video_key=schema.image_key(camera))
            )
            if not video.is_file():
                raise FileNotFoundError(
                    f"the dataset lacks {video}; not deleting the videos of {episode_id} in the run"
                )
    removed, freed, shared = [], 0, 0
    for row in rows:
        episode_id = row["episode_id"]
        folder = store.episode_dir(episode_id)
        videos = folder / "videos"
        if not videos.is_dir():
            continue
        for path in videos.iterdir():
            status = path.stat()
            if status.st_nlink > 1:
                shared += status.st_size
            else:
                freed += status.st_size
        removed.append(episode_id)
        if not dry_run:
            shutil.rmtree(videos)
            for name in ("render.json", "receipt.json"):
                (folder / name).unlink(missing_ok=True)
    verb = "would delete" if dry_run else "deleted"
    print(
        f"{verb} the videos of {len(removed)} episodes ({len(rows)} in the dataset). "
        f"Freed {freed / 1e6:.1f} MB; another {shared / 1e6:.1f} MB are hard links shared with the dataset and free nothing"
    )
    if removed and not dry_run:
        print("their trajectories remain; run render again to get the videos back")
    return {"removed": removed, "freed_bytes": freed, "shared_bytes": shared}
