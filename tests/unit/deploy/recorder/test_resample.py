"""Re-export a 30 Hz recording at a lower rate from its full-rate samples."""

from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pyarrow.parquet as pq
import pytest
from tests.unit.deploy._piper_urdf import write_test_urdf

from r2s2r.deploy.robots.models.zoo.agilex_piper import AgilexPiper
from r2s2r.deploy.robots.registry import ROBOT_REGISTRY
from r2s2r.deploy.runtime.config import load_config
from r2s2r.deploy.runtime.conversion.resample import resample_dataset
from r2s2r.deploy.runtime.recorder.episode import EpisodeLogger
from r2s2r.deploy.runtime.types import (
    CollectionRawBatch,
    CollectionRawSample,
    RawCollectionSnapshot,
)

_CONFIG = Path(__file__).resolve().parents[4] / "src/r2s2r/deploy/runtime/configs/piper/station.py"
_VECTOR_HZ = 200


@pytest.fixture(autouse=True)
def _piper_kinematics(tmp_path_factory, monkeypatch):
    """Derive end-effector poses with the real solver on a synthetic arm."""
    urdf = write_test_urdf(tmp_path_factory.mktemp("arm"), visual=False)
    monkeypatch.setattr(AgilexPiper, "URDF", urdf)


def _record(root: Path, *, episodes: int = 2, holds: bool = False):
    """Images at 30 Hz, state and action at 200 Hz, for two seconds per episode."""
    config = load_config(_CONFIG)
    robot = ROBOT_REGISTRY.build(config.robot.type)
    logger = EpisodeLogger(
        root,
        robot,
        30,
        config.transport.dataset_keys,
        collection=config.collection,
        convert_bgr_to_rgb=config.transport.convert_bgr_to_rgb,
    )
    for episode in range(episodes):
        origin = 100.0 + 10 * episode
        frames = [origin + index / 30 for index in range(61)]
        batch = CollectionRawBatch()
        for camera, key in enumerate(config.collection.schema.cameras):
            batch.images[key] = [
                CollectionRawSample(t + camera * 0.001, np.full((16, 16, 3), 4 * i, np.uint8))
                for i, t in enumerate(frames)
            ]
            batch.images[f"{key}_depth"] = [
                CollectionRawSample(
                    t + camera * 0.001 + 0.004, np.full((16, 16), 1000 + i, np.uint16)
                )
                for i, t in enumerate(frames)
            ]
        for group in robot.actuator_groups:
            for field, offset in (("state_qpos", 0.0013), ("action_qpos", -0.0021)):
                batch.vectors[f"{field}:{group.name}"] = [
                    CollectionRawSample(
                        origin + offset + i / _VECTOR_HZ,
                        np.full(group.dof, i / 1000, np.float32),
                        "run-1",
                    )
                    for i in range(-4, 2 * _VECTOR_HZ + 8)
                ]
        if holds:
            for side in ("left", "right"):
                for sample in batch.vectors[f"action_qpos:{side}_arm"]:
                    if side == "left":
                        sample.origin = (
                            "accepted" if sample.timestamp < origin + 0.8 else "paused_hold"
                        )
                    else:
                        sample.origin = (
                            "initial_hold" if sample.timestamp < origin + 0.8 else "accepted"
                        )
                    if sample.origin != "accepted":
                        sample.value = np.full(7, 0.011, np.float32)
        logger.start_episode("task")
        snapshot = RawCollectionSnapshot(frames[-1] + 0.02, lambda b=batch: b)
        logger.ingest_collection_snapshot(snapshot)
        assert logger.end_episode()
    logger.finalize()
    return root / "task" / "raw", config, robot


def _episode(dataset: Path, index: int):
    row = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines()][
        index
    ]
    path = dataset / row["alignment_path"]
    table = pq.read_table(dataset / f"data/chunk-000/episode_{index:06d}.parquet").to_pydict()
    return row, json.loads(path.read_text()), path.parent, table


@pytest.mark.parametrize("fps", [10, 15])
def test_resample_selects_from_full_rate_samples_with_the_recording_rules(tmp_path, fps):
    source, config, robot = _record(tmp_path / "source")
    output = resample_dataset(source, tmp_path / "out", config, robot, fps=fps)
    assert output == tmp_path / "out" / "task" / "raw"
    info = json.loads((output / "meta/info.json").read_text())
    assert info["fps"] == fps and info["total_episodes"] == 2

    for index in range(2):
        source_row, source_manifest, source_assets, _ = _episode(source, index)
        row, manifest, assets, table = _episode(output, index)
        grid = np.array(manifest["grid_time"])
        assert row["quality"] == "green" and row["tasks"] == source_row["tasks"]
        assert row["resampled_from_fps"] == 30 and row["resampled_from_episode"] == index
        assert len(grid) == len(table["frame_index"]) >= 2 * fps
        np.testing.assert_allclose(np.diff(grid), 1 / fps)

        with np.load(source_assets / "vectors.npz") as raw:
            for key in raw.files:
                if not key.endswith(".time"):
                    continue
                stream, stamps = key.removesuffix(".time"), raw[key]
                chosen = np.array(manifest["source_time"][stream])
                if stream.startswith("action_qpos"):
                    # Latest accepted action at or before the grid time.
                    expected = stamps[np.searchsorted(stamps, grid, side="right") - 1]
                    assert (chosen <= grid).all()
                else:
                    expected = stamps[np.abs(stamps[None, :] - grid[:, None]).argmin(axis=1)]
                np.testing.assert_array_equal(chosen, expected)
                # 200 Hz samples are used directly: closer than a 30 Hz row could be.
                assert np.abs(chosen - grid).max() <= 1 / _VECTOR_HZ + 1e-6
        with np.load(assets / "vectors.npz") as kept, np.load(source_assets / "vectors.npz") as raw:
            assert kept.files == raw.files  # The export can itself be resampled again.

        for rgb, video_key in config.collection.schema.cameras.items():
            depth_key = f"{rgb}_depth"
            source_depth = np.load(source_assets / source_manifest["depth_files"][depth_key])
            lookup = dict(zip(source_manifest["source_time"][depth_key], source_depth, strict=True))
            depth = np.load(assets / manifest["depth_files"][depth_key])
            assert depth.dtype == np.uint16
            np.testing.assert_array_equal(
                depth, [lookup[t] for t in manifest["source_time"][depth_key]]
            )
            assert set(manifest["source_time"][rgb]) <= set(source_manifest["source_time"][rgb])
            video = output / "videos/chunk-000" / video_key / f"episode_{index:06d}.mp4"
            with imageio.get_reader(video) as reader:
                assert reader.count_frames() == len(grid)
                # Frame i of the export shows the source frame chosen for row i.
                source_index = source_manifest["source_time"][rgb].index(
                    manifest["source_time"][rgb][-1]
                )
                assert abs(reader.get_data(len(grid) - 1).mean() - 4 * source_index) <= 6


def test_resample_refuses_bad_requests_and_leaves_nothing_behind(tmp_path):
    source, config, robot = _record(tmp_path / "source", episodes=1)
    with pytest.raises(ValueError, match="episode 0: recorded at 30 Hz; cannot export at a higher"):
        resample_dataset(source, tmp_path / "up", config, robot, fps=60)
    assert not (tmp_path / "up").exists()
    (tmp_path / "exists").mkdir()
    with pytest.raises(FileExistsError):
        resample_dataset(source, tmp_path / "exists", config, robot, fps=10)
    with pytest.raises(ValueError, match="meta/episodes.jsonl is missing"):
        resample_dataset(tmp_path, tmp_path / "wrong", config, robot, fps=10)

    manifest_path = source / _episode(source, 0)[0]["alignment_path"]
    manifest = json.loads(manifest_path.read_text())
    del manifest["raw_vector_file"]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="episode 0: recorded without raw state/action samples"):
        resample_dataset(source, tmp_path / "old", config, robot, fps=10)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["exists", "source"]


def test_asynchronous_teaching_labels_survive_save_and_resample(tmp_path):
    source, config, robot = _record(tmp_path / "source", episodes=1, holds=True)
    converted = resample_dataset(source, tmp_path / "converted", config, robot, fps=10)
    for dataset in (source, converted):
        row, manifest, _, table = _episode(dataset, 0)
        assert row["quality"] == "green" and manifest["schema_version"] == 2
        assert row["action_alignment"]["mode"] == "per_arm_labeled_target"
        q = np.asarray(table[config.collection.schema.columns.action_qpos])
        assert q.shape == (row["length"], 14)
        for side, col, origins in (
            ("left", slice(0, 7), ["accepted", "paused_hold"]),
            ("right", slice(7, 14), ["initial_hold", "accepted"]),
        ):
            key = f"action_qpos:{side}_arm"
            runs = manifest["action_source_runs"][key]
            assert [origin for _, origin in runs] == origins
            before = np.array(manifest["source_time"][key]) < runs[1][0]
            np.testing.assert_allclose(q[~before if side == "left" else before, col], 0.011)


def test_resample_follows_the_operator_verdict(tmp_path):
    source, config, robot = _record(tmp_path / "source")
    episodes = source / "meta/episodes.jsonl"
    rows = [json.loads(line) for line in episodes.read_text().splitlines()]
    rows[0].update(quality="red", qc_verdict="pass")  # reviewed and accepted
    rows[1].update(quality="green", qc_verdict="fail")  # reviewed and rejected
    episodes.write_text("".join(json.dumps(row) + "\n" for row in rows))

    output = resample_dataset(source, tmp_path / "out", config, robot, fps=10)
    kept = [json.loads(line) for line in (output / "meta/episodes.jsonl").read_text().splitlines()]
    assert [row["resampled_from_episode"] for row in kept] == [0]

    output = resample_dataset(
        source, tmp_path / "all", config, robot, fps=10, include_rejected=True
    )
    kept = [json.loads(line) for line in (output / "meta/episodes.jsonl").read_text().splitlines()]
    assert [row["resampled_from_episode"] for row in kept] == [0, 1]
