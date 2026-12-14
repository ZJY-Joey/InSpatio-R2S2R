"""Layout of the dual-arm PiPER LeRobot v2.1 datasets: feature keys, shapes, units and paths.

The key and joint names follow the existing InSpatio single-object datasets, so training configs
can be reused. Unlike the older data, fps equals the control rate of the collection (20 by
default): every row is one control period, with no resampling.

StarVLA files (``meta/modality.json``) are not part of this layout; ``r2s2r.train.starvla``
generates them in a local view (AGENTS.md rule 11).
"""

from __future__ import annotations

from r2s2r.datasets.storage import ACTION, DATA_PATH, STATE, VIDEO_PATH

__all__ = [
    "ACTION",
    "CAMERAS",
    "CHUNK_SIZE",
    "CODEBASE_VERSION",
    "DATA_PATH",
    "EXTRA_PATH",
    "IMAGE_SHAPE",
    "INDEX_KEYS",
    "JOINTS",
    "ROBOT_TYPE",
    "STATE",
    "VIDEO_CODEC",
    "VIDEO_CRF",
    "VIDEO_PATH",
    "VIDEO_PIX_FMT",
    "features",
    "image_key",
    "paths_for",
]

CODEBASE_VERSION = "v2.1"
ROBOT_TYPE = "agilex_piper"
# STATE: measured at the start of the row, per arm 6 joint angles (rad) + total gripper opening (m).
# ACTION: the absolute target sent in this row, in the same order.
JOINTS = [
    f"{side}.{joint}"
    for side in ("left", "right")
    for joint in (*(f"j{i}" for i in range(6)), "gripper")
]
CAMERAS = {
    "top": "cam_high",
    "left_wrist": "cam_left_wrist",
    "right_wrist": "cam_right_wrist",
}  # simulator camera name -> dataset camera name
IMAGE_SHAPE = (480, 640, 3)
INDEX_KEYS = ("frame_index", "episode_index", "index", "task_index")
CHUNK_SIZE = 1000
# This project's extension: seeds, variant, the sampled randomization values (including the
# intrinsics and extrinsics perturbation of every camera) and the success details.
EXTRA_PATH = "meta/inspatio_episodes.jsonl"
VIDEO_CODEC = "h264"
VIDEO_PIX_FMT = "yuv420p"
VIDEO_CRF = 20


def image_key(camera: str) -> str:
    """Feature key of a simulator camera (a key of ``CAMERAS``)."""
    return f"observation.images.{CAMERAS[camera]}"


def features(fps: int) -> dict:
    """The ``features`` section of ``meta/info.json``."""
    height, width, channels = IMAGE_SHAPE
    result = {
        image_key(camera): {
            "dtype": "video",
            "shape": [height, width, channels],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": height,
                "video.width": width,
                "video.codec": VIDEO_CODEC,
                "video.pix_fmt": VIDEO_PIX_FMT,
                "video.is_depth_map": False,
                "video.fps": fps,
                "video.channels": channels,
                "has_audio": False,
            },
        }
        for camera in CAMERAS
    }
    result.update(
        {key: {"dtype": "float32", "shape": [14], "names": JOINTS} for key in (STATE, ACTION)}
    )
    result["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}
    result.update({key: {"dtype": "int64", "shape": [1], "names": None} for key in INDEX_KEYS})
    return result


def paths_for(episode_index: int, **extra) -> dict:
    """Format arguments of ``DATA_PATH`` and ``VIDEO_PATH`` for one episode."""
    return dict(episode_chunk=episode_index // CHUNK_SIZE, episode_index=episode_index, **extra)
