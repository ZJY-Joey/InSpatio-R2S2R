"""One recorded episode as replay QC reads it: per arm the commanded and the measured joint rows
with their times, and per camera the video file with the time of each frame.

A row is an arm's joint positions, base joint first, followed by the gripper opening in metres.
The default source is a LeRobot v2.1 dataset: commands and measurements at the frame times. A
sidecar with the native streams (each at its own rate and on the recording host's clock) is read
instead when it is given: recordings made before the dataset carried what replay needs.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from r2s2r.datasets.storage import ACTION, STATE, data_path, video_path


@dataclass(frozen=True)
class EpisodeLog:
    clock: str
    fps: float
    videos: dict[str, Path]  # by dataset camera key
    frame_times: dict[str, np.ndarray]  # by dataset camera key: seconds on the log's clock
    command: dict[str, tuple[np.ndarray, np.ndarray]]  # by arm: times (M,), rows (M, joints + 1)
    feedback: dict[str, tuple[np.ndarray, np.ndarray]]

    @property
    def start(self) -> float:
        """The first command of either arm: where a replay starts."""
        return float(min(times[0] for times, _ in self.command.values()))

    def measured(self, arm: str, times) -> np.ndarray:
        """Measured rows (N, joints + 1) interpolated at ``times``."""
        stamps, rows = self.feedback[arm]
        times = np.atleast_1d(np.asarray(times, float))
        return np.stack([np.interp(times, stamps, rows[:, c]) for c in range(rows.shape[1])], 1)

    def commanded(self, arm: str, time: float) -> np.ndarray:
        """The command in force at ``time`` (zero-order hold); before the first command, the
        measurement nearest the start of the episode."""
        stamps, rows = self.command[arm]
        index = int(np.searchsorted(stamps, time, side="right")) - 1
        if index >= 0:
            return rows[index]
        measured_at, measured = self.feedback[arm]
        return measured[int(np.argmin(np.abs(measured_at - self.start)))]

    def start_frames(self) -> dict[str, int]:
        """Per camera, the frame nearest the latest first exposure of the cameras: the first
        moment every camera has an image."""
        anchor = max(float(times[0]) for times in self.frame_times.values())
        return {c: int(np.argmin(np.abs(t - anchor))) for c, t in self.frame_times.items()}


def _videos(root: Path, episode: int, chunk_size: int, cameras) -> dict[str, Path]:
    return {camera: root / video_path(episode, chunk_size, camera) for camera in cameras}


def load_lerobot(
    root: str | Path, episode: int, arms: dict[str, str], gripper: str, cameras
) -> EpisodeLog:
    """An episode of a LeRobot v2.1 dataset. ``arms`` maps each arm to the prefix of its axes in
    the state and action vectors (``<prefix>.<axis>``, joints base first), ``gripper`` names the
    opening's axis, ``cameras`` are the dataset camera keys to read."""
    import pyarrow.parquet as pq

    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    table = pq.read_table(root / data_path(episode, info["chunks_size"]))
    times = np.asarray(table.column("timestamp").to_pylist(), float).reshape(-1)
    streams = {}
    for key in (STATE, ACTION):
        names = info["features"][key]["names"]
        values = np.asarray(table.column(key).to_pylist(), float)
        streams[key] = {}
        for arm, prefix in arms.items():
            columns = [i for i, name in enumerate(names) if name.startswith(prefix + ".")]
            if not columns or names[columns[-1]] != f"{prefix}.{gripper}":
                raise ValueError(
                    f"{key}: the axes of {arm} must be '{prefix}.*' ending with {gripper}"
                )
            streams[key][arm] = (times, values[:, columns])
    frame_times = dict.fromkeys(cameras, times)
    videos = _videos(root, episode, info["chunks_size"], cameras)
    return EpisodeLog(
        "episode_seconds", float(info["fps"]), videos, frame_times, streams[ACTION], streams[STATE]
    )


def load_native_streams(
    root: str | Path, episode: int, sidecar: str | Path, arms: dict[str, str], cameras
) -> EpisodeLog:
    """An episode whose commands and measurements come from a sidecar folder with the native
    streams: ``vectors.npz`` holds ``action_qpos:<prefix>_arm.time`` / ``.value`` and
    ``state_qpos:<prefix>_arm.time`` / ``.value``; ``alignment.json`` holds
    ``source_time.<camera>``, the time of each video frame on the same clock. Videos come from the
    dataset at ``root``."""
    root, sidecar = Path(root), Path(sidecar)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    alignment = json.loads((sidecar / "alignment.json").read_text(encoding="utf-8"))
    vectors = np.load(sidecar / "vectors.npz")
    streams = {
        kind: {
            arm: (vectors[f"{kind}:{prefix}_arm.time"], vectors[f"{kind}:{prefix}_arm.value"])
            for arm, prefix in arms.items()
        }
        for kind in ("action_qpos", "state_qpos")
    }
    frame_times = {c: np.asarray(alignment["source_time"][c], float) for c in cameras}
    videos = _videos(root, episode, info["chunks_size"], cameras)
    clock = str(alignment.get("clock", "host_seconds"))
    return EpisodeLog(
        clock,
        float(info["fps"]),
        videos,
        frame_times,
        streams["action_qpos"],
        streams["state_qpos"],
    )


def frames(video: str | Path) -> Iterator[np.ndarray]:
    """The frames of a video file as BGR images, in order."""
    import av

    with av.open(str(video)) as container:
        for frame in container.decode(container.streams.video[0]):
            yield frame.to_ndarray(format="bgr24")
