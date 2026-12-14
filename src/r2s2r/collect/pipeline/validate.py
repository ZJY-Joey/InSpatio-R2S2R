"""Readback acceptance: read every product of an episode once; it enters the dataset only if they
all agree. No simulator."""

from __future__ import annotations

import numpy as np

from r2s2r.datasets import schema
from r2s2r.datasets.writer import count_video_frames, read_video_frame

from .store import RunStore

MIN_IMAGE_STD = (
    3.0  # below this pixel standard deviation an image is basically flat: nothing rendered
)


def validate_episode(store: RunStore, episode_id: str) -> dict:
    folder = store.episode_dir(episode_id)
    physics, render = store.result(episode_id, "physics"), store.result(episode_id, "render")
    checks, errors = {}, []

    def check(name: str, passed: bool, detail: str = "") -> bool:
        checks[name] = bool(passed)
        if not passed:
            errors.append(f"{name}{': ' + detail if detail else ''}")
        return bool(passed)

    if not check("physics_success", bool(physics and physics["success"])):
        return {"episode_id": episode_id, "accepted": False, "checks": checks, "errors": errors}
    with np.load(folder / "physics.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    rows, fps = len(data["action"]), physics["control_hz"]
    check("rows_positive", rows > 0)
    check(
        "array_shapes",
        data["qpos"].shape == (rows, 14)
        and data["action"].shape == (rows, 14)
        and len(data["phase"]) == rows
        and len(data["replay_joint_pos"]) == rows + 1,
        f"qpos {data['qpos'].shape} action {data['action'].shape}",
    )
    check(
        "values_finite", bool(np.isfinite(data["qpos"]).all() and np.isfinite(data["action"]).all())
    )
    check(
        "clock",
        bool(np.allclose(data["time_s"], np.arange(rows) / fps, atol=1e-6)),
        f"expected 1/{fps} s per row",
    )
    check(
        "gripper_range",
        bool(
            (data["action"][:, [6, 13]] >= -1e-6).all()
            and (data["action"][:, [6, 13]] <= 0.1 + 1e-6).all()
        ),
    )
    if check("render_done", render is not None):
        check(
            "render_frames",
            render["frames"] == rows,
            f"rendered {render['frames']} frames, {rows} trajectory rows",
        )
        check(
            "replay_exact",
            render["replay_readback_max_error"] < 1e-4,
            f"replay readback error {render['replay_readback_max_error']:.2e}",
        )
        for key in schema.CAMERAS.values():
            path = folder / "videos" / f"{key}.mp4"
            if not check(f"video_exists_{key}", path.is_file()):
                continue
            count = count_video_frames(path)
            check(
                f"video_frames_{key}",
                count == rows,
                f"video has {count} frames, trajectory {rows} rows",
            )
            frame = read_video_frame(path, rows // 2)
            check(
                f"video_not_blank_{key}",
                frame.shape == schema.IMAGE_SHAPE and float(frame.std()) > MIN_IMAGE_STD,
                f"shape {frame.shape}, standard deviation {frame.std():.1f}",
            )
    return {
        "episode_id": episode_id,
        "accepted": not errors,
        "rows": rows,
        "checks": checks,
        "errors": errors,
    }
