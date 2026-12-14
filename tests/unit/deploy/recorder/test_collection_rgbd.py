from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
import pyarrow.parquet as pq
import pytest
from tests.unit.deploy._piper_urdf import write_test_urdf

from r2s2r.deploy.robots.models.zoo.agilex_piper import AgilexPiper
from r2s2r.deploy.robots.registry import ROBOT_REGISTRY
from r2s2r.deploy.runtime.config import load_config
from r2s2r.deploy.runtime.conversion.native import is_rejected_episode
from r2s2r.deploy.runtime.conversion.pipeline import export_dataset_by_quality
from r2s2r.deploy.runtime.recorder.episode import EpisodeLogger
from r2s2r.deploy.runtime.types import (
    CollectionRawBatch,
    CollectionRawSample,
    RawCollectionSnapshot,
)
from r2s2r.deploy.ui.console.server import _cached_review_episode

_CONFIG = Path(__file__).resolve().parents[4] / "src/r2s2r/deploy/runtime/configs/piper/station.py"


@pytest.fixture(autouse=True)
def _piper_kinematics(tmp_path_factory, monkeypatch):
    """Derive end-effector poses with the real solver on a synthetic arm."""
    urdf = write_test_urdf(tmp_path_factory.mktemp("arm"), visual=False)
    monkeypatch.setattr(AgilexPiper, "URDF", urdf)


def _record(tmp_path, fault=None, *, strict_camera_qc=False, expected_failure=None):
    config = load_config(_CONFIG)
    if strict_camera_qc:
        config.collection.storage.allow_image_skew_for_review = False
    robot = ROBOT_REGISTRY.build(config.robot.type)
    logger = EpisodeLogger(
        tmp_path,
        robot,
        30,
        config.transport.dataset_keys,
        collection=config.collection,
        convert_bgr_to_rgb=config.transport.convert_bgr_to_rgb,
        save_image_width=24,
        save_image_height=24,
    )
    timestamps = [100 + index / 30 for index in range(18)]
    batch = CollectionRawBatch()
    for camera, key in enumerate(config.collection.schema.cameras):
        batch.images[key] = [
            CollectionRawSample(
                t + camera * 0.001,
                np.broadcast_to(np.array([i + camera, 80, 220], np.uint8), (16, 16, 3)),
            )
            for i, t in enumerate(timestamps)
            if not (fault == "color_gap" and camera == 1 and i == 8)
        ]
        batch.images[f"{key}_depth"] = [
            CollectionRawSample(
                t + camera * 0.001 + 0.004, np.full((16, 16), 5000 + i + camera * 100, np.uint16)
            )
            for i, t in enumerate(timestamps)
            if not (fault in {"color_gap", "depth_gap"} and camera == 1 and i == 8)
        ]
    if fault == "missing_depth":
        batch.images[f"{next(iter(config.collection.schema.cameras))}_depth"].clear()
    for side, group in enumerate(robot.actuator_groups):
        for field, offset in (("state_qpos", 0.007), ("action_qpos", -0.006)):
            key = f"{field}:{group.name}"
            batch.vectors[key] = [
                CollectionRawSample(
                    t + offset + 0.002 * side,
                    np.full(
                        group.dof,
                        (i + side + (5 if field == "action_qpos" else 0)) / 100,
                        np.float32,
                    ),
                    "restarted" if fault == "new_session" and i >= 8 else "run-1",
                )
                for i, t in enumerate(timestamps)
                if not (
                    fault == "stale_action" and field == "action_qpos" and side == 1 and 6 <= i <= 8
                )
            ]
    task_dir = tmp_path / "task" / "raw"
    logger.start_episode("task")
    logger.ingest_collection_snapshot(RawCollectionSnapshot(timestamps[-1] + 0.02, lambda: batch))
    if expected_failure:
        with pytest.raises(ValueError, match=expected_failure):
            logger.end_episode()
        assert not list(tmp_path.rglob("*.parquet"))
        logger.finalize()
        return
    assert logger.end_episode()
    logger.finalize()
    return task_dir, batch, config, logger


def test_piper_rgbd_rows_preserve_source_samples_through_native_export(tmp_path):
    source, batch, config, _ = _record(tmp_path / "source")
    schema = config.collection.schema
    row = json.loads((source / "meta/episodes.jsonl").read_text())
    path = source / row["alignment_path"]
    manifest = json.loads(path.read_text())
    table = pq.read_table(source / "data/chunk-000/episode_000000.parquet").to_pydict()
    assert row["quality"] == "green"
    assert manifest["session"] == "run-1"
    assert manifest["grid_time"] == table["capture_time"]
    np.testing.assert_allclose(np.diff(manifest["grid_time"]), 1 / 30)
    for prefix, column in (("state_qpos", "qpos"), ("action_qpos", "action_qpos")):
        parts = []
        for key, samples in batch.vectors.items():
            if not key.startswith(prefix):
                continue
            selected = manifest["source_time"][key]
            lookup = {sample.timestamp: sample.value for sample in samples}
            parts.append([lookup[t] for t in selected])
            if prefix == "action_qpos":
                assert all(
                    t <= grid for t, grid in zip(selected, manifest["grid_time"], strict=True)
                )
        np.testing.assert_array_equal(table[schema.columns[column]], np.concatenate(parts, axis=1))
    for rgb, video_key in schema.cameras.items():
        key = f"{rgb}_depth"
        depth = np.load(path.parent / manifest["depth_files"][key], mmap_mode="r")
        lookup = {sample.timestamp: sample.value for sample in batch.images[key]}
        assert depth.dtype == np.uint16
        np.testing.assert_array_equal(depth, [lookup[t] for t in manifest["source_time"][key]])
        np.testing.assert_allclose(
            np.subtract(manifest["source_time"][key], manifest["source_time"][rgb]), 0.004
        )
        video = source / "videos/chunk-000" / video_key / "episode_000000.mp4"
        with imageio.get_reader(video) as reader:
            assert reader.count_frames() == len(depth)
            frame = reader.get_data(0)
            assert frame.shape == (16, 16, 3)
            original_bgr = {sample.timestamp: sample.value for sample in batch.images[rgb]}
            expected_rgb = original_bgr[manifest["source_time"][rgb][0]][0, 0, ::-1]
            np.testing.assert_allclose(frame.mean(axis=(0, 1)), expected_rgb, atol=5)
    # Every source sample is kept at its own rate, independent of the saved grid.
    with np.load(path.parent / manifest["raw_vector_file"]) as raw:
        for key, samples in batch.vectors.items():
            np.testing.assert_array_equal(raw[f"{key}.time"], [s.timestamp for s in samples])
            np.testing.assert_array_equal(raw[f"{key}.value"], [s.value for s in samples])
            assert raw[f"{key}.time"].dtype == np.float64
            assert manifest["raw_vector_hz"][key] == 30.0
    accepted = tmp_path / "accepted"
    rejected = tmp_path / "rejected"
    export_dataset_by_quality(source, accepted, rejected, dataset_format="lerobot_v21")
    exported = next(
        root for root in (accepted, rejected) if (root / row["alignment_path"]).exists()
    )
    export_path = exported / row["alignment_path"]
    assert export_path.read_bytes() == path.read_bytes()
    for name in manifest["depth_files"].values():
        np.testing.assert_array_equal(
            np.load(export_path.parent / name), np.load(path.parent / name)
        )
    assert (export_path.parent / "vectors.npz").read_bytes() == (
        path.parent / "vectors.npz"
    ).read_bytes()
    # Depth and video are shared with the recording (hard links), small files are copies.
    for name in manifest["depth_files"].values():
        assert (export_path.parent / name).stat().st_ino == (path.parent / name).stat().st_ino
    for video_key in schema.cameras.values():
        clip = f"videos/chunk-000/{video_key}/episode_000000.mp4"
        assert (exported / clip).stat().st_ino == (source / clip).stat().st_ino
    assert export_path.stat().st_ino != path.stat().st_ino


@pytest.mark.parametrize("fault", ["color_gap", "depth_gap"])
def test_piper_rgbd_camera_gap_saves_for_replay_and_manual_qc(tmp_path, fault):
    source, _, config, logger = _record(tmp_path, fault)
    schema = config.collection.schema
    robot = ROBOT_REGISTRY.build(config.robot.type)
    path = source / "meta/episodes.jsonl"
    row = json.loads(path.read_text())
    # One lost depth frame is a note; a lost colour frame makes the episode unusable.
    rejected = fault == "color_gap"
    assert row["quality"] == ("red" if rejected else "yellow")
    issues = {issue["code"]: issue["detail"] for issue in row["quality_issues"]}
    assert "1 affected rows; worst row" in issues["source_skew_exceeded"]
    assert "reused_image_sample" in issues
    if fault == "depth_gap":
        assert "1 affected rows" in issues["depth_grid_skew_exceeded"]
    episode = row["episode_index"]
    ctx = SimpleNamespace(config=config, runtime=SimpleNamespace(active_config=None, robot=robot))
    replay = _cached_review_episode(ctx, source, episode)
    assert replay.scene_qpos.shape == (row["length"], robot.total_action_dim)
    assert replay.video_keys == dict(schema.cameras)
    for video_key in schema.cameras.values():
        with imageio.get_reader(source / f"videos/chunk-000/{video_key}/episode_000000.mp4") as r:
            assert r.count_frames() == row["length"]
    manifest = json.loads((source / row["alignment_path"]).read_text())
    assert len(manifest["depth_files"]) == len(schema.cameras)
    assert not row.get("qc_verdict") and is_rejected_episode(row) == rejected
    assert logger.mark_collection_qc("task", episode, "pass", "reviewed")
    assert not is_rejected_episode(json.loads(path.read_text()))
    assert logger.mark_collection_qc("task", episode, "fail", "motion obscured")
    failed = json.loads(path.read_text())
    assert failed["qc_verdict"] == "fail" and is_rejected_episode(failed)
    assert failed["quality_issues"] == row["quality_issues"]
    assert _cached_review_episode(ctx, source, episode).scene_qpos.shape == replay.scene_qpos.shape


@pytest.mark.parametrize(
    ("fault", "issue", "strict_camera_qc", "stream_count"),
    [
        ("depth_gap", "source_skew_exceeded", True, 10),
        ("stale_action", "source_skew_exceeded", False, 10),
        ("new_session", "invalid_collection_session", False, 10),
        ("missing_depth", "missing_required_stream", False, 9),
    ],
)
def test_piper_rgbd_rejects_incomplete_episodes(
    tmp_path, fault, issue, strict_camera_qc, stream_count
):
    _record(tmp_path, fault, strict_camera_qc=strict_camera_qc, expected_failure=issue)
    (manifest,) = (tmp_path / "task/unaligned").glob("*/manifest.json")
    entry = json.loads(manifest.read_text())
    assert not (tmp_path / "task/raw/meta/episodes.jsonl").exists()
    assert entry["task"] == "task" and entry["fps"] == 30
    assert len(entry["streams"]) == stream_count
    for key, stream in entry["streams"].items():
        with np.load(manifest.parent / stream["metadata"]) as meta:
            samples = np.load(manifest.parent / stream["values"], mmap_mode="r")
            assert len(meta["timestamp"]) == len(samples) == stream["count"]
            if key.endswith("_depth"):
                assert samples.dtype == np.uint16
            if stream["family"] == "vectors":
                assert samples.shape[1:] == (7,)
                assert len(meta["origin"]) == len(meta["session"]) == len(samples)


def _station_batch(seconds: float, camera_hz: float, lost: tuple[int, ...] = ()):
    """Three RGB-D cameras at camera_hz and 200 Hz joint streams, like the station."""
    config = load_config(_CONFIG)
    robot = ROBOT_REGISTRY.build(config.robot.type)
    batch = CollectionRawBatch()
    frames = [100 + i / camera_hz for i in range(int(seconds * camera_hz) + 1)]
    for camera, key in enumerate(config.collection.schema.cameras):
        kept = [(i, t + camera * 0.007) for i, t in enumerate(frames) if i not in lost]
        batch.images[key] = [
            CollectionRawSample(t, np.full((2, 2, 3), i % 250, np.uint8)) for i, t in kept
        ]
        batch.images[f"{key}_depth"] = [
            CollectionRawSample(t + 0.001, np.zeros((2, 2), np.uint16)) for _, t in kept
        ]
    for group in robot.actuator_groups:
        for field in ("state_qpos", "action_qpos"):
            batch.vectors[f"{field}:{group.name}"] = [
                CollectionRawSample(100 + i / 200, np.zeros(group.dof, np.float32), "run-1")
                for i in range(int((frames[-1] - 100) * 200) + 4)
            ]
    depth_keys = {f"{key}_depth": key for key in config.collection.schema.cameras}
    return batch, robot, list(config.collection.schema.cameras), depth_keys


def _select(batch, robot, cameras, depth_keys, fps):
    from r2s2r.deploy.runtime.recorder.collection_alignment import select_collection_samples

    return select_collection_samples(
        batch,
        robot=robot,
        camera_keys=cameras,
        depth_keys=depth_keys,
        fps=fps,
        image_skew_sec=0.020,
        depth_skew_sec=0.012,
        state_skew_sec=0.025,
        action_age_sec=0.050,
        depth_samples={},
        allow_image_skew_for_review=True,
    )


def test_camera_slower_than_the_grid_is_a_yellow_rate_slip_not_a_red_reuse():
    # The station's D435s run at 29.978 Hz: a 30 Hz grid must show some frame twice.
    batch, robot, cameras, depth_keys = _station_batch(60, 29.978205)
    frames, report = _select(batch, robot, cameras, depth_keys, 30)
    assert frames
    codes = {(issue.code, issue.severity) for issue in report.issues}
    assert ("frame_rate_slip", "yellow") in codes
    assert all(issue.severity == "yellow" for issue in report.issues), report.issues
    assert all(stats["rate_slip_rows"] >= 1 for stats in report.image_stream_stats.values())

    # A 20 Hz grid never needs a repeated frame from a 30 Hz camera.
    frames, report = _select(batch, robot, cameras, depth_keys, 20)
    assert frames and report.issues == []


def test_reuse_next_to_a_lost_camera_frame_stays_red():
    batch, robot, cameras, depth_keys = _station_batch(10, 29.978205, lost=(150, 151))
    _, report = _select(batch, robot, cameras, depth_keys, 30)
    red = {
        issue.detail.split(":")[0] for issue in report.issues if issue.code == "reused_image_sample"
    }
    # The depth frame paired with a lost colour frame is red too, not a rate slip.
    assert {"cam_high", "cam_high_depth"} <= red
    assert not any(
        issue.code == "frame_rate_slip" and issue.detail.startswith("cam_high")
        for issue in report.issues
    )


def test_episode_quality_is_red_yellow_or_green():
    from r2s2r.deploy.runtime.recorder.collection import _episode_quality
    from r2s2r.deploy.runtime.recorder.episode import QualityIssue

    yellow = QualityIssue(severity="yellow", code="frame_rate_slip", detail="")
    red = QualityIssue(severity="red", code="reused_image_sample", detail="")
    assert _episode_quality([]) == "green"
    assert _episode_quality([yellow]) == "yellow"
    assert _episode_quality([yellow, red]) == "red"
    assert not is_rejected_episode({"quality": "yellow"})


def test_rate_slip_at_the_first_or_last_frame_is_judged_by_its_one_neighbour():
    from r2s2r.deploy.runtime.recorder.collection_alignment import _evenly_spaced

    stamps = [0.0, 0.0334, 0.0668, 0.1002]
    assert _evenly_spaced(stamps, 0.0, 0.0334)
    assert _evenly_spaced(stamps, 0.1002, 0.0334)
    assert not _evenly_spaced([0.0, 0.1, 0.1334], 0.0, 0.0334)  # lost frame right after
    assert not _evenly_spaced([0.5], 0.5, 0.0334)


def test_follower_held_back_is_a_yellow_note_with_its_time_in_the_source_runs():
    batch, robot, cameras, depth_keys = _station_batch(60, 30.0)
    key = next(key for key in batch.vectors if key.startswith("action_qpos"))
    batch.vectors[key] = [
        dataclasses.replace(sample, origin="saturated_limit" if 20 <= i < 40 else "accepted")
        for i, sample in enumerate(batch.vectors[key])
    ]
    frames, report = _select(batch, robot, cameras, depth_keys, 20)
    assert frames
    assert [(issue.code, issue.severity) for issue in report.issues] == [
        ("follower_saturated", "yellow")
    ]
    assert [origin for _, origin in report.action_source_runs[key]] == [
        "accepted",
        "saturated_limit",
        "accepted",
    ]


def test_stream_two_camera_frames_behind_at_stop_still_saves():
    # 29.978 Hz cameras: two frames are 66.72 ms, just over two 30 Hz grid periods.
    batch, robot, cameras, depth_keys = _station_batch(10, 29.978205)
    del batch.images[cameras[1]][-2:]
    frames, report = _select(batch, robot, cameras, depth_keys, 30)
    assert frames
    assert "incomplete_coverage" not in {issue.code for issue in report.issues}

    # A stream that stopped early is still rejected.
    del batch.images[cameras[1]][-3:]
    frames, report = _select(batch, robot, cameras, depth_keys, 30)
    assert not frames and [issue.code for issue in report.issues] == ["incomplete_coverage"]


def test_archived_capture_is_recovered_as_an_episode_once(tmp_path):
    from r2s2r.deploy.runtime.conversion.recover import recover_unaligned
    from r2s2r.deploy.runtime.recorder.collection_recovery import archive_unaligned

    task_dir, batch, config, _ = _record(tmp_path)
    robot = ROBOT_REGISTRY.build(config.robot.type)
    config.collection.storage.update(image_width=24, image_height=24)
    config.collection.tasks = {"task": [("task", -1)]}
    batch.end_time = 100 + 17 / 30 + 0.02  # Live saving stamps the capture end.
    archive = archive_unaligned(
        task_dir.parent / "unaligned", batch, reason="test", task="task", fps=30.0
    )
    assert recover_unaligned(archive, config, robot) == 1
    first, second = (
        json.loads(line) for line in (task_dir / "meta/episodes.jsonl").read_text().splitlines()
    )
    assert second["length"] == first["length"] and second["quality"] == first["quality"]
    assert second["recovered_from"] == archive.name
    with pytest.raises(ValueError, match="already recovered as episode 1"):
        recover_unaligned(archive, config, robot)

    # A capture that still cannot be aligned is not archived a second time.
    del batch.images[next(iter(config.collection.schema.cameras))][6:]
    broken = archive_unaligned(archive.parent, batch, reason="test", task="task", fps=30.0)
    with pytest.raises(ValueError, match="incomplete_coverage"):
        recover_unaligned(broken, config, robot)
    assert sorted(path.name for path in archive.parent.iterdir()) == sorted(
        [archive.name, broken.name]
    )


def test_episode_begins_where_every_stream_has_data():
    # START RECORD stalls the process briefly; a 200 Hz stream loses its first 0.3 s.
    batch, robot, cameras, depth_keys = _station_batch(10, 29.978205)
    key = next(key for key in batch.vectors if key.startswith("state_qpos"))
    batch.vectors[key] = [s for s in batch.vectors[key] if s.timestamp >= 100.3]
    frames, report = _select(batch, robot, cameras, depth_keys, 30)
    assert frames and frames[0].timestamp >= 100.3 - 0.025
    assert "incomplete_coverage" not in {issue.code for issue in report.issues}

    # A stream that begins much later was not running; nothing is saved.
    batch.vectors[key] = [s for s in batch.vectors[key] if s.timestamp >= 101.5]
    frames, report = _select(batch, robot, cameras, depth_keys, 30)
    assert not frames and [issue.code for issue in report.issues] == ["incomplete_coverage"]


def test_depth_only_loss_is_yellow_until_it_affects_many_rows():
    batch, robot, cameras, depth_keys = _station_batch(10, 29.978205)
    depth = f"{cameras[0]}_depth"
    del batch.images[depth][150]
    frames, report = _select(batch, robot, cameras, depth_keys, 30)
    assert frames and {issue.code for issue in report.issues} >= {"reused_image_sample"}
    assert {issue.severity for issue in report.issues} == {"yellow"}

    del batch.images[depth][60:64]
    _, report = _select(batch, robot, cameras, depth_keys, 30)
    assert "red" in {issue.severity for issue in report.issues if issue.detail.count(depth)}
