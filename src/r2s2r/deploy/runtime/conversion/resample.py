# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Re-export a strict collection dataset on a lower-rate grid.

Recording keeps each stream at its own rate: images at the camera rate with
their source timestamps (``rgbd/.../alignment.json``), and every state and
action sample (``vectors.npz``). This tool replays those samples through the
same selection and rejection rules as live recording, so a 30 Hz recording can
be exported at 15 or 10 Hz without interpolation:

    python -m r2s2r.deploy.runtime.conversion.resample SOURCE/raw OUTPUT --fps 10 --config CONFIG

``SOURCE/raw`` is one recorded dataset (it contains ``meta/episodes.jsonl``) and
``CONFIG`` the config it was recorded with. ``OUTPUT`` must not exist. RGB frames
are decoded from the saved MP4 and encoded once more; depth is copied losslessly.
Rejected episodes (red, or marked FAIL by an operator) are skipped unless
``--include-rejected`` is given. An episode the rules reject at the new rate stops
the export with the reason; nothing partial is left behind.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import copy
import json
import math
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

import r2s2r.deploy.robots.models  # noqa: F401 - register the robot models
from r2s2r.deploy.robots.registry import ROBOT_REGISTRY
from r2s2r.deploy.runtime.config import load_config
from r2s2r.deploy.runtime.conversion.native import is_rejected_episode
from r2s2r.deploy.runtime.recorder.episode import EpisodeLogger
from r2s2r.deploy.runtime.types import (
    CollectionRawBatch,
    CollectionRawImage,
    CollectionRawSample,
    RawCollectionSnapshot,
)


def _new_samples(stamps: list[float], value_at) -> list[CollectionRawSample]:
    """One sample per distinct source frame; a row that reused a frame adds nothing."""
    samples, previous = [], None
    for row, stamp in enumerate(stamps):
        if stamp != previous:
            samples.append(CollectionRawSample(stamp, value_at(row)))
        previous = stamp
    return samples


def load_episode(source: Path, row: dict, cameras: dict, stack: contextlib.ExitStack):
    """Rebuild the raw sample batch of one saved episode."""
    index = int(row["episode_index"])
    manifest_path = source / row["alignment_path"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("raw_vector_file") != "vectors.npz":
        raise ValueError(
            f"episode {index}: recorded without raw state/action samples; it cannot be resampled"
        )
    assets, chunk = manifest_path.parent, manifest_path.parent.parent.name
    times = manifest["source_time"]
    batch = CollectionRawBatch()
    for rgb_key, video_key in cameras.items():
        video = source / "videos" / chunk / video_key / f"episode_{index:06d}.mp4"
        reader = stack.enter_context(contextlib.closing(imageio.get_reader(video)))
        batch.images[rgb_key] = _new_samples(
            times[rgb_key],
            lambda i, reader=reader: CollectionRawImage(lambda: reader.get_data(i)),
        )
        depth_key = f"{rgb_key}_depth"
        if depth_key in manifest["depth_files"]:
            depth = np.load(assets / manifest["depth_files"][depth_key], mmap_mode="r")
            batch.images[depth_key] = _new_samples(
                times[depth_key],
                lambda i, depth=depth: CollectionRawImage(lambda: np.array(depth[i])),
            )
    with np.load(assets / "vectors.npz") as raw:
        for name in raw.files:
            if name.endswith(".time"):
                key = name.removesuffix(".time")
                runs = manifest.get("action_source_runs", {}).get(key, [])
                starts = [run[0] for run in runs]
                samples = []
                for stamp, value in zip(raw[name], raw[f"{key}.value"], strict=True):
                    pos = bisect.bisect_right(starts, stamp) - 1
                    if runs and pos < 0:
                        raise ValueError(f"{key}: sample precedes the first label provenance run")
                    origin = runs[pos][1] if runs else ""
                    samples.append(
                        CollectionRawSample(float(stamp), value, manifest["session"], origin)
                    )
                batch.vectors[key] = samples
    return batch, float(manifest["fps"])


def resample_dataset(
    source: Path, output: Path, config, robot, *, fps: float, include_rejected: bool = False
) -> Path:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    episodes = source / "meta" / "episodes.jsonl"
    if not episodes.is_file():
        raise ValueError(f"{source}: not a recorded dataset (meta/episodes.jsonl is missing)")
    rows = [json.loads(line) for line in episodes.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if include_rejected or not is_rejected_episode(row)]
    if not rows:
        raise ValueError("no episodes to export")
    name = source.parent.name if source.name == "raw" else source.name
    collection = copy.deepcopy(config.collection)
    collection.storage.fps = fps
    collection.tasks = {name: [(task, -1) for task in dict.fromkeys(r["tasks"][0] for r in rows)]}
    output.parent.mkdir(parents=True, exist_ok=True)
    # Saving may decode lazily, so source files stay open until finalize().
    with (
        contextlib.ExitStack() as stack,
        tempfile.TemporaryDirectory(prefix=".resample-", dir=output.parent) as staging,
    ):
        staged = Path(staging) / "dataset"
        logger = EpisodeLogger(
            staged,
            robot,
            fps,
            config.transport.dataset_keys,
            convert_bgr_to_rgb=False,  # Saved videos are already RGB.
            collection=collection,
            eef_reference_frame=config.robot.eef_reference_frame,
        )
        for row in rows:
            index = int(row["episode_index"])
            try:
                batch, source_fps = load_episode(
                    source, row, config.collection.schema.cameras, stack
                )
                if fps > source_fps + 1e-9:
                    raise ValueError(
                        f"recorded at {source_fps:g} Hz; cannot export at a higher {fps:g} Hz"
                    )
                end = max(samples[-1].timestamp for samples in batch.images.values())
                logger.start_episode(row["tasks"][0], collection_dataset=name)
                logger.set_episode_meta(resampled_from_episode=index, resampled_from_fps=source_fps)
                logger.ingest_collection_snapshot(
                    RawCollectionSnapshot(end, lambda batch=batch: batch)
                )
                if not logger.end_episode():
                    raise ValueError("no frames at the new rate")
            except (OSError, KeyError, ValueError) as error:
                raise ValueError(f"episode {index}: {error}") from error
        logger.finalize()
        staged.rename(output)
    return output / name / "raw"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="recorded dataset directory ending in raw")
    parser.add_argument("output", type=Path, help="new directory to create")
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="config the dataset was recorded with, e.g. src/r2s2r/deploy/runtime/configs/piper/station.py",
    )
    parser.add_argument(
        "--include-rejected",
        action="store_true",
        help="also export episodes that are red or that an operator marked FAIL",
    )
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        robot = ROBOT_REGISTRY.build(config.robot.type)
        print(
            resample_dataset(
                args.source,
                args.output,
                config,
                robot,
                fps=args.fps,
                include_rejected=args.include_rejected,
            )
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
