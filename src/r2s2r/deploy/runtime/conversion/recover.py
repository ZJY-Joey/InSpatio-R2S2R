# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Save an archived collection capture as an episode of its dataset.

When no row of a recording can be aligned, its raw streams are kept in
``<log_dir>/<dataset>/unaligned/<id>/`` and ``manifest.json`` there gives the reason.
After the cause is fixed, this tool sends those streams through the same save path
as live recording and appends the episode to ``<log_dir>/<dataset>/raw``:

    python -m r2s2r.deploy.runtime.conversion.recover ARCHIVE --config CONFIG

``CONFIG`` is the config the capture was recorded with (the run directory's
``session_config.py``). Stop the station first: its console numbers the episodes of
the same dataset. An archive is recovered once; delete it afterwards to free space.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import r2s2r.deploy.robots.models  # noqa: F401 - register the robot models
from r2s2r.deploy.robots.registry import ROBOT_REGISTRY
from r2s2r.deploy.runtime.app.handlers.recording import build_collection_logger
from r2s2r.deploy.runtime.config import load_config
from r2s2r.deploy.runtime.recorder.collection_recovery import load_unaligned
from r2s2r.deploy.runtime.types import RawCollectionSnapshot


def recover_unaligned(archive: Path, config, robot) -> int:
    """Append the archived capture to its dataset; returns the new episode index."""
    batch, manifest = load_unaligned(archive)
    if "recovered_as_episode" in manifest:
        raise ValueError(f"already recovered as episode {manifest['recovered_as_episode']}")
    dataset = archive.parent.parent
    config = copy.deepcopy(config)
    config.collection.storage.log_dir = str(dataset.parent)
    config.collection.storage.fps = manifest["fps"]
    config.collection.storage.keep_unaligned_raw = False  # It is already archived.
    logger = build_collection_logger(config, robot, async_save=False)
    logger.start_episode(manifest["task"], collection_dataset=dataset.name)
    logger.set_episode_meta(recovered_from=archive.name)
    logger.ingest_collection_snapshot(RawCollectionSnapshot(manifest["end_time"], lambda: batch))
    saved = logger.end_episode()
    logger.finalize()
    if not saved:
        raise ValueError("the capture still produced no episode")
    rows = (dataset / "raw" / "meta" / "episodes.jsonl").read_text().splitlines()
    index = int(json.loads(rows[-1])["episode_index"])
    manifest["recovered_as_episode"] = index
    (archive / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return index


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("archive", type=Path, help="one directory under <dataset>/unaligned")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="config the capture was recorded with, e.g. <run dir>/session_config.py",
    )
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        robot = ROBOT_REGISTRY.build(config.robot.type)
        index = recover_unaligned(args.archive.resolve(), config, robot)
        print(f"saved as episode {index} of {args.archive.resolve().parent.parent / 'raw'}")
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
