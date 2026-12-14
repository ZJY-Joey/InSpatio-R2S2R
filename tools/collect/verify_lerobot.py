"""Load a dataset written by this repository with the official LeRobot library to confirm the format.

This repository writes datasets without lerobot (r2s2r.datasets.writer), so the official library
reads them once more as independent evidence.
lerobot lives in its own environment, never in Isaac's (it would bring a second torch):

    uv venv --python 3.12 --python-preference only-managed .venv-lerobot
    uv pip install --python .venv-lerobot/bin/python "lerobot==0.3.3" "av>=14.2,<15"
    .venv-lerobot/bin/python tools/collect/verify_lerobot.py output/demo

Versions: the dataset is v2.1; lerobot 0.3.x reads v2.1, while 0.4 and later use v3.0 and cannot.
av must be below 15, or torchvision 0.22's video reading interface does not match.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset

STATE, ACTION = "observations.state.qpos", "action.qpos"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--backend",
        default="pyav",
        help="video decoding backend: pyav or torchcodec (the latter needs ffmpeg 4 to 7 on the system)",
    )
    args = parser.parse_args()
    root = args.dataset.resolve()
    problems = []

    def check(passed: bool, message: str) -> None:
        if not passed:
            problems.append(message)

    dataset = LeRobotDataset(f"local/{root.name}", root=root, video_backend=args.backend)
    meta, keys = dataset.meta, dataset.meta.video_keys
    print(
        f"lerobot dataset format {CODEBASE_VERSION}; {meta.total_episodes} episodes, {meta.total_frames} frames, fps {meta.fps}, "
        f"{meta.total_tasks} instructions, robot {meta.robot_type}"
    )
    check(len(dataset) == meta.total_frames, "frame count differs from meta")
    check(len(keys) == 3, f"expected three video streams, got {keys}")

    # First, middle and last frame of every episode: boundaries, timestamps and frames by timestamp
    read = 0
    for episode in range(dataset.num_episodes):
        start = int(dataset.episode_data_index["from"][episode])
        end = int(dataset.episode_data_index["to"][episode]) - 1
        for index in (start, (start + end) // 2, end):
            sample = dataset[index]
            read += 1
            check(int(sample["episode_index"]) == episode, f"frame {index}: wrong episode index")
            check(
                abs(float(sample["timestamp"]) - int(sample["frame_index"]) / meta.fps) < 1e-4,
                f"frame {index}: wrong timestamp",
            )
            check(
                tuple(sample[STATE].shape) == (14,) and tuple(sample[ACTION].shape) == (14,),
                f"frame {index}: state or action is not 14-dimensional",
            )
            check(
                isinstance(sample["task"], str) and len(sample["task"]) > 0,
                f"frame {index}: no instruction",
            )
            for key in keys:
                image = sample[key]
                check(
                    tuple(image.shape) == (3, 480, 640),
                    f"frame {index}: {key} has shape {tuple(image.shape)}",
                )
                check(float(image.std()) > 0.01, f"frame {index}: {key} is a flat colour")
    print(f"read first, middle and last frames: {read} frames, all three images (3, 480, 640)")

    # Values equal the Parquet originals
    table = pq.read_table(root / "data/chunk-000/episode_000000.parquet").to_pydict()
    sample = dataset[min(100, len(table[STATE]) - 1)]
    row = int(sample["frame_index"])
    check(
        np.allclose(sample[STATE].numpy(), table[STATE][row])
        and np.allclose(sample[ACTION].numpy(), table[ACTION][row]),
        "state or action read by the official library differs from the Parquet originals",
    )

    # Typical training use: action chunks + DataLoader
    horizon = 16
    chunked = LeRobotDataset(
        f"local/{root.name}",
        root=root,
        video_backend=args.backend,
        delta_timestamps={ACTION: [step / meta.fps for step in range(horizon)]},
    )
    batch = next(
        iter(torch.utils.data.DataLoader(chunked, batch_size=8, shuffle=True, num_workers=2))
    )
    check(
        tuple(batch[ACTION].shape) == (8, horizon, 14),
        f"action chunk shape is {tuple(batch[ACTION].shape)}",
    )
    check(
        tuple(batch[keys[0]].shape) == (8, 3, 480, 640),
        f"image batch shape is {tuple(batch[keys[0]].shape)}",
    )
    print(
        f"DataLoader: action chunk {tuple(batch[ACTION].shape)}, images {tuple(batch[keys[0]].shape)}"
    )

    if problems:
        print("FAILED:\n  " + "\n  ".join(problems[:20]))
        sys.exit(1)
    print("PASSED: the official LeRobot library loads this dataset")


if __name__ == "__main__":
    main()
