"""Independent single-episode LeRobot v2.1 and raw simulator readback, without the collector."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np


def _phase_physics(raw, result):
    """Physical readback by recorded phase, preserving the recorder's entity ordering."""
    phase = raw["phase"].astype(str)
    poses = raw["replay_object_pose"]
    names = result["replay_entities"]
    if poses.shape != (len(phase) + 1, len(names), 7):
        raise ValueError("rigid-body trace does not have a terminal sample for each entity")
    side = result["spec"]["variant"]["arm"]
    indices = slice(0, 2) if side == "left" else slice(2, 4)
    summary = {}
    for label in dict.fromkeys(phase.tolist()):
        selection = phase == label
        forces = raw["finger_contact_n"][selection, indices]
        current = poses[:-1][selection]
        summary[label] = {
            "rows": int(selection.sum()),
            "min_per_finger_n": forces.min(axis=0).tolist(),
            "bilateral_rows_at_least_1n": int(np.sum(forces.min(axis=1) >= 1)),
            "entities": {
                name: {
                    "max_lift_m": float(np.max(current[:, i, 2] - poses[0, i, 2])),
                    "max_displacement_m": float(
                        np.linalg.norm(current[:, i, :3] - poses[0, i, :3], axis=1).max()
                    ),
                }
                for i, name in enumerate(names)
            },
        }
    return {
        "phases": summary,
        "terminal_qpos": raw["terminal_qpos"].tolist(),
        "consumer_success": result["success"],
        "consumer_checks": result["attempts"][-1]["checks"],
    }


def verify_episode(dataset: Path, physics: Path, out: Path) -> dict:
    """Decode every video frame and check every parquet column against the raw step clock/state."""
    import av
    import cv2
    import pyarrow as pa
    import pyarrow.parquet as pq

    out.mkdir(parents=True, exist_ok=False)
    info = json.loads((dataset / "meta/info.json").read_text())
    if info["codebase_version"] != "v2.1" or info["total_episodes"] != 1:
        raise ValueError("expected a single LeRobot v2.1 episode")
    frames = info["total_frames"]
    fps = info["fps"]
    parquet = list(dataset.rglob("*.parquet"))
    if len(parquet) != 1 or frames <= 0:
        raise ValueError("expected one non-empty episode")
    table = pq.read_table(parquet[0])
    with np.load(physics, allow_pickle=False) as raw:
        idx = np.arange(frames, dtype=np.int64)
        columns = {
            "observations.state.qpos": raw["qpos"],
            "action.qpos": raw["action"],
            "timestamp": raw["time_s"].astype(np.float32),
            "episode_index": np.zeros_like(idx),
            "frame_index": idx,
            "index": idx,
            "task_index": np.zeros_like(idx),
        }
        errors = []
        observed = {}
        if set(columns) != set(table.column_names):
            errors.append("parquet_schema")
        for key, expected in columns.items():
            values = np.array(table[key].to_pylist())
            dtype = table.schema.field(key).type
            scalar = (
                dtype.value_type
                if pa.types.is_list(dtype) or pa.types.is_fixed_size_list(dtype)
                else dtype
            )
            wire_type = pa.float32() if expected.dtype.kind == "f" else pa.int64()
            ok = (
                scalar == wire_type
                and values.shape == expected.shape
                and np.array_equal(values, expected)
            )
            observed[key] = {
                "arrow_type": str(dtype),
                "shape": list(values.shape),
                "identical": bool(ok),
                "max_abs_error": float(np.max(np.abs(values - expected)))
                if values.shape == expected.shape
                else None,
            }
            if not ok:
                errors.append(key)
        phase = raw["phase"].astype(str)
        motion = _phase_physics(raw, json.loads(physics.with_suffix(".json").read_text()))
        if not motion["consumer_success"]:
            errors.append("original_success")
        replays = raw["replay_joint_pos"][:-1]
        decoded_state = np.c_[
            replays[:, :6],
            replays[:, 6] - replays[:, 7],
            replays[:, 8:14],
            replays[:, 14] - replays[:, 15],
        ]
        fk_error = float(np.max(np.abs(decoded_state - raw["qpos"])))
        if fk_error > 1e-6:
            errors.append("raw_joint_state")
        boundaries = np.r_[0, np.where(phase[1:] != phase[:-1])[0] + 1, frames]
        selected = {
            0,
            frames - 1,
            *((a + b - 1) // 2 for a, b in pairwise(boundaries)),
        }
        video_keys = {k for k, v in info["features"].items() if v["dtype"] == "video"}
        if len(video_keys) != 3 or len(list(dataset.rglob("*.mp4"))) != 3:
            errors.append("camera_count")
        videos = {}
        for key in sorted(video_keys):
            folder = out / key
            folder.mkdir()
            path = dataset / info["video_path"].format(
                video_key=key, episode_index=0, episode_chunk=0
            )
            count, ts_error = 0, 0.0
            with av.open(str(path)) as stream:
                for i, frame in enumerate(stream.decode(video=0)):
                    if (frame.width, frame.height) != (640, 480) or frame.pts is None:
                        raise ValueError(f"{key}: invalid dimensions or PTS at frame {i}")
                    ts_error = max(ts_error, abs(float(frame.pts * frame.time_base) - i / fps))
                    pixels = frame.to_ndarray(format="rgb24")
                    if i in selected:
                        cv2.imwrite(str(folder / f"{i:06d}.png"), pixels[:, :, ::-1])
                    count += 1
            videos[key] = {
                "decoded_frames": count,
                "max_timestamp_error_s": ts_error,
                "file": str(path),
            }
            if count != frames or ts_error > 1e-5:
                errors.append(key)
    result = {
        "status": "FAIL" if errors else "PASS",
        "errors": errors,
        "frames": frames,
        "fps": fps,
        "columns": observed,
        "physics": motion,
        "raw_joint_error": fk_error,
        "videos": videos,
        "keyframes": sorted(map(int, selected)),
    }
    (out / "readback.json").write_text(json.dumps(result, indent=2))
    return result
