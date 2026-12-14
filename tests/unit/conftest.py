"""Synthetic dual-arm PiPER LeRobot episode and video encoder for replay tests."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from r2s2r.datasets.storage import (
    ACTION,
    DATA_PATH,
    STATE,
    VIDEO_PATH,
    data_path,
    image_key,
    video_path,
    write_json,
)

ARM_AXES = ("j0", "j1", "j2", "j3", "j4", "j5", "gripper")
JOINT_NAMES = tuple(f"{side}.{axis}" for side in ("left", "right") for axis in ARM_AXES)
GRIPPER_AXES = tuple(i for i, name in enumerate(JOINT_NAMES) if name.endswith(".gripper"))
CAMERA_NAMES = ("cam_high", "cam_left_wrist", "cam_right_wrist")
FPS, FRAMES, WIDTH, HEIGHT, CHUNK_SIZE = 20, 36, 32, 24, 1000
INSTRUCTION = "Synthetic PiPER format check."


def encode_video(path: Path, frames: np.ndarray, fps: int = FPS, *, time_scale: int = 1) -> None:
    """Write uint8 RGB frames as H.264. A `time_scale` above 1 stretches presentation times."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("h264", rate=fps)  # the bundled H.264 encoder
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        for index, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = index * time_scale, Fraction(1, fps)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def camera_frames(channel: int) -> np.ndarray:
    """One saturated colour channel per camera and a bar that moves with the frame index."""
    frames = np.zeros((FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    frames[..., channel] = 160
    for index, frame in enumerate(frames):
        start = (3 * index) % (WIDTH - 4)
        frame[:, start : start + 4] = 240
    return frames


def _stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64).reshape(len(values), -1)
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [len(values)],
    }


def write_piper_dataset(root: Path) -> None:
    """Write one 36-frame episode at 20 Hz."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    frames = np.arange(FRAMES)
    times = (frames / FPS).astype(np.float32)
    phase = times[:, None] * np.linspace(1, 5, len(JOINT_NAMES)) + np.arange(len(JOINT_NAMES))
    state = (0.3 * np.sin(phase)).astype(np.float32)
    action = (0.35 * np.sin(phase + 0.2)).astype(np.float32)
    for array in (state, action):
        array[:, GRIPPER_AXES] = 0.04 + 0.06 * array[:, GRIPPER_AXES]  # metres, inside 0-0.1
    values = {
        "timestamp": times,
        "frame_index": frames,
        "episode_index": frames * 0,
        "index": frames,
        "task_index": frames * 0,
        STATE: state,
        ACTION: action,
    }
    vector = pa.list_(pa.float32())
    types = {STATE: vector, ACTION: vector, "timestamp": pa.float32()}
    table = pa.table({k: pa.array(v.tolist(), types.get(k, pa.int64())) for k, v in values.items()})
    (root / data_path(0, CHUNK_SIZE)).parent.mkdir(parents=True)
    pq.write_table(table, root / data_path(0, CHUNK_SIZE))

    stats = {name: _stats(column) for name, column in values.items()}
    features = {
        name: {"dtype": "float32" if name == "timestamp" else "int64", "shape": [1], "names": None}
        for name in values
    }
    for name in (STATE, ACTION):
        features[name] = {
            "dtype": "float32",
            "shape": [len(JOINT_NAMES)],
            "names": list(JOINT_NAMES),
        }
    for channel, camera in enumerate(CAMERA_NAMES):
        rgb = camera_frames(channel)
        encode_video(root / video_path(0, CHUNK_SIZE, camera), rgb)
        pixels = rgb.astype(np.float64) / 255
        stats[image_key(camera)] = {
            name: getattr(pixels, name)(axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
            for name in ("min", "max", "mean", "std")
        } | {"count": [FRAMES]}
        features[image_key(camera)] = {
            "dtype": "video",
            "shape": [HEIGHT, WIDTH, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": HEIGHT,
                "video.width": WIDTH,
                "video.fps": FPS,
                "video.channels": 3,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }

    write_json(
        root / "meta/info.json",
        {
            "codebase_version": "v2.1",
            "robot_type": "agilex_piper",
            "fps": FPS,
            "total_episodes": 1,
            "total_frames": FRAMES,
            "total_videos": len(CAMERA_NAMES),
            "total_tasks": 1,
            "chunks_size": CHUNK_SIZE,
            "total_chunks": 1,
            "splits": {"train": "0:1"},
            "data_path": DATA_PATH,
            "video_path": VIDEO_PATH,
            "features": features,
        },
    )
    for name, row in (
        ("tasks.jsonl", {"task_index": 0, "task": INSTRUCTION}),
        ("episodes.jsonl", {"episode_index": 0, "length": FRAMES, "tasks": [INSTRUCTION]}),
        ("episodes_stats.jsonl", {"episode_index": 0, "stats": stats}),
    ):
        (root / "meta" / name).write_text(json.dumps(row) + "\n", encoding="utf-8")


@pytest.fixture(scope="session")
def piper_dataset(tmp_path_factory) -> Path:
    """Read-only sample shared by the replay tests."""
    root = tmp_path_factory.mktemp("piper") / "dataset"
    write_piper_dataset(root)
    return root


@pytest.fixture
def video_encoder():
    """`encode_video`, for tests that replace a camera stream."""
    return encode_video
