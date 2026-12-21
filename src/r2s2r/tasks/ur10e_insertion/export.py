"""Write the UR10e 7D adaptation of LeRobot v2.1, validate it, and keep camera comparisons outside it."""

from pathlib import Path

import numpy as np

from r2s2r.datasets import schema, storage, writer
from r2s2r.datasets.inspect import validate_dataset
from r2s2r.tasks.ur10e_insertion.io_utils import _log, load
from r2s2r.tasks.ur10e_insertion.io_utils import digest as sha
from r2s2r.tasks.ur10e_insertion.optics import Camera
from r2s2r.tasks.ur10e_insertion.task_cfg import Station

FPS = 30
VIEWS = ["opst_cam", "wrist_cam"]
TASK = "Pick up the upright yellow block and insert it in the designated tray cell (row 3, column 0, zero-based)."
STATE = "observation.state"
ACTION = "action"


def metadata(task: Station, n: int, total: int) -> dict:
    src = schema.features(FPS)
    features = {k: src[k] for k in (*schema.INDEX_KEYS, "timestamp")}
    for camera in VIEWS:
        features[storage.image_key(camera)] = src[schema.image_key("top")]
    names = task.readconfig("task")["action_joint_order"]
    for key, last in ((STATE, "finger_gap_m"), (ACTION, "close_binary")):
        features[key] = {"dtype": "float32", "shape": [7], "names": [*names, last]}
    return {
        "codebase_version": schema.CODEBASE_VERSION,
        "robot_type": "ur10e_robotiq_2f85",
        "total_episodes": n,
        "total_frames": total,
        "total_tasks": 1,
        "total_videos": len(VIEWS) * n,
        "total_chunks": (n + schema.CHUNK_SIZE - 1) // schema.CHUNK_SIZE,
        "chunks_size": schema.CHUNK_SIZE,
        "fps": FPS,
        "splits": {"train": f"0:{n}"},
        "data_path": schema.DATA_PATH,
        "video_path": schema.VIDEO_PATH,
        "features": features,
    }


def encode_video(path, size):
    import imageio_ffmpeg as ff

    out = ff.write_frames(
        str(path),
        size,
        fps=FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        ffmpeg_log_level="error",
        output_params=[
            "-crf",
            "19",
            "-preset",
            "veryfast",
            "-threads",
            "3",
            "-g",
            "30",
            "-movflags",
            "+faststart",
        ],
    )
    out.send(None)
    return out


def compare(frames, extra, k, name, u, g):
    import cv2 as cv

    rows = []
    for caption, v in [("RTX", frames), ("RTX + 12/10 camera profile", extra)]:
        strip = np.full((32, 1280, 3), [16, 35, 47], dtype=np.uint8)
        for x, cam in ((8, "GLOBAL"), (648, "WRIST")):
            cv.putText(
                strip,
                f"{cam}  |  {caption}",
                (x, 22),
                cv.FONT_HERSHEY_SIMPLEX,
                0.52,
                (220, 240, 243),
                1,
                cv.LINE_AA,
            )
        cv.putText(
            strip,
            f"{name}  {k:03d}  {k / 30.0:.2f} s",
            (405, 22),
            cv.FONT_HERSHEY_SIMPLEX,
            0.51,
            (246, 198, 93),
            1,
            cv.LINE_AA,
        )
        cv.putText(
            strip,
            f"{'CLOSE' if u else 'OPEN'}   {g:.1f} mm",
            (1080, 22),
            cv.FONT_HERSHEY_SIMPLEX,
            0.53,
            (246, 198, 93),
            1,
            cv.LINE_AA,
        )
        rows.extend([strip, np.hstack(v)])
    return np.vstack(rows)


def write_episode(task: Station, root: Path, folder: Path, i: int, start: int):
    import pyarrow.parquet as pq

    scene = load(folder / "scene.json")
    a = load(folder / "audit.json")
    r = load(folder / "render.json")
    assert a["passed"] and r["raw"] and r["physics"] == sha(folder / "physics.npz") == a["sha256"]
    assert a["observations_sha256"] == sha(folder / "observations.npz")
    assert scene["row"] == 3 and scene["column"] == 0 and r["views"] == VIEWS
    rgb = np.load(folder / "rgb.npy", mmap_mode="r", allow_pickle=False)
    n = len(rgb)
    assert (
        (n, 2, 480, 640, 3) == rgb.shape
        and rgb.dtype == np.uint8
        and n == r["frames"] == a["frames"]
    )
    with np.load(folder / "observations.npz") as data:
        obs = data["qpos"].astype("f")
        actions = np.c_[data["q_target"], data["closure"]].astype("f")
        assert obs.shape == actions.shape == (n, 7)
        assert np.isfinite(obs).all() and np.isfinite(actions).all()
        assert set(actions[:, -1]) == {0, 1}
        np.testing.assert_array_equal(data["frame_steps"], 119 + 8 * np.arange(n))
        np.testing.assert_allclose(data["timestamp"], np.arange(n) / FPS)
        np.testing.assert_allclose(obs[:, -1] * 1000, data["opening_mm"], atol=0.00001)
    columns = {
        STATE: obs,
        ACTION: actions,
        "timestamp": (np.arange(n) / FPS).astype("f"),
        "index": np.arange(start, start + n, dtype="int64"),
        "frame_index": np.arange(n, dtype="int64"),
        "episode_index": np.full(n, i, "int64"),
        "task_index": np.zeros(n, "int64"),
    }
    out = root / storage.data_path(i, schema.CHUNK_SIZE)
    writer.write_parquet(out, columns)
    read = pq.read_table(out).to_pydict()
    for key, arr in columns.items():
        np.testing.assert_array_equal(arr, np.asarray(read[key]))
    stats = {key: writer.stats(arr.astype("d")) for key, arr in columns.items()}
    default = [
        writer.VideoWriter(root / storage.video_path(i, schema.CHUNK_SIZE, c), FPS) for c in VIEWS
    ]
    alt = folder / "comparison_1210"
    alt.mkdir(exist_ok=True)
    profiles = [(task.assets / "profiles") / (c + ".json") for c in VIEWS]
    optics = [Camera(path) for path in profiles]
    corrected = [writer.VideoWriter(alt / (c + ".mp4"), FPS) for c in VIEWS]
    test = encode_video(alt / "compare.mp4", (1280, 1024))
    seed = [scene["proposal"]["seed"], scene["proposal"]["index"]]
    for f, pair in enumerate(rgb):
        result = []
        for j, img in enumerate(pair):
            default[j].append(img)
            z = optics[j](img, np.random.SeedSequence([*seed, f, j]))
            corrected[j].append(z)
            result.append(z)
        test.send(compare(pair, result, f, folder.name, actions[f, -1], 1000 * obs[f, -1]))
    test.close()
    for j, cam in enumerate(VIEWS):
        stats[storage.image_key(cam)] = default[j].close()
        corrected[j].close()
    for f in (*[alt / (c + ".mp4") for c in VIEWS], alt / "compare.mp4"):
        assert writer.count_video_frames(f) == n
    record = {
        "episode_index": i,
        "scene": scene,
        "sim": a,
        "render": r,
        "raw_sha256": sha(folder / "rgb.npy"),
        "profile_sha256": {c: sha(path) for c, path in zip(VIEWS, profiles, strict=True)},
        "profile_seed_prefix": seed,
        "comparison": f"../{folder.name}/comparison_1210",
        "timing": "observation and both views precede each action, 30 Hz, held for 8 simulation steps at 240 Hz",
        "units": "absolute joint angles in radians, measured gap in metres, binary command 0 open 1 close",
    }
    _log(
        "EXPORTED",
        folder,
        i,
        n,
    )
    record["visibility"] = next(
        v for v in load(folder.parent / "fov.json")["episodes"] if v["id"] == folder.name
    )
    return {"episode_index": i, "tasks": [TASK], "length": n}, stats, record


def run(task: Station, run_dir: Path) -> None:
    import cv2 as cv

    cv.setNumThreads(1)
    run_dir = Path(run_dir)
    final = run_dir / "dataset"
    if final.exists():
        raise FileExistsError(final)
    root = run_dir / "dataset.partial"
    root.mkdir(exist_ok=False)
    audit = load(run_dir / "audit.json")
    episodes = []
    stats = []
    records = []
    total = 0
    for episode in audit["episodes"]:
        if not episode["passed"]:
            continue
        folder = run_dir / episode["id"]
        assert load(folder / "audit.json") == episode
        entry, data, extra = write_episode(task, root, folder, len(episodes), total)
        episodes.append(entry)
        stats.append(data)
        records.append(extra)
        total += entry["length"]
    assert len(episodes) == audit["passed"] > 0
    meta = root / "meta"
    storage.write_json(meta / "info.json", metadata(task, len(episodes), total))
    storage.write_json(meta / "stats.json", writer.serialize(writer.aggregate(stats)))
    writer.write_jsonl(meta / "tasks.jsonl", [{"task_index": 0, "task": TASK}])
    writer.write_jsonl(meta / "episodes.jsonl", episodes)
    writer.write_jsonl(
        meta / "episodes_stats.jsonl",
        [{"episode_index": i, "stats": writer.serialize(item)} for i, item in enumerate(stats)],
    )
    writer.write_jsonl(root / schema.EXTRA_PATH, records)
    check = validate_dataset(root)
    assert check["frames"] == total and check["episodes"] == len(episodes)
    root.rename(final)
    _log(
        "VALIDATED",
        check,
    )
    storage.write_json(run_dir / "validation.json", check)
