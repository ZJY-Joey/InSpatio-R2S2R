"""`r2s2r.datasets.inspect.validate_dataset` on a small dataset written by the writer."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from r2s2r.cli.dataset import main as dataset_cli
from r2s2r.datasets import schema
from r2s2r.datasets.inspect import contact_sheet, main, validate_dataset
from r2s2r.datasets.writer import (
    VideoWriter,
    episode_columns,
    stats,
    write_jsonl,
    write_meta,
    write_parquet,
)

pytestmark = pytest.mark.fast

FPS, LENGTHS = 20, (4, 3)


def write_dataset(root):
    tasks, episodes, episode_stats, first = {"Put the box in the basket": 0}, [], [], 0
    rng = np.random.default_rng(0)
    for index, length in enumerate(LENGTHS):
        qpos = rng.normal(size=(length, 14))
        columns = episode_columns(qpos, qpos + 0.01, FPS, index, first, 0)
        write_parquet(root / schema.DATA_PATH.format(**schema.paths_for(index)), columns)
        summary = {key: stats(values) for key, values in columns.items()}
        for camera in schema.CAMERAS:
            key = schema.image_key(camera)
            writer = VideoWriter(
                root / schema.VIDEO_PATH.format(**schema.paths_for(index, video_key=key)), FPS
            )
            for frame in range(length):
                writer.append(np.full(schema.IMAGE_SHAPE, 40 * frame, np.uint8))
            summary[key] = writer.close()
        episodes.append({"episode_index": index, "tasks": list(tasks), "length": length})
        episode_stats.append(summary)
        first += length
    write_meta(root, FPS, episodes, episode_stats, tasks, first)
    write_jsonl(root / schema.EXTRA_PATH, ({"episode_index": i} for i in range(len(LENGTHS))))
    return root


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("dataset"))


def test_a_written_dataset_is_consistent(dataset):
    summary = validate_dataset(dataset)
    assert summary["episodes"] == 2 and summary["frames"] == sum(LENGTHS)
    assert summary["fps"] == FPS and summary["robot_type"] == schema.ROBOT_TYPE
    assert summary["tasks"] == ["Put the box in the basket"]
    assert sorted(summary["video_keys"]) == sorted(map(schema.image_key, schema.CAMERAS))
    assert summary["seconds_per_episode"] == [round(3 / FPS, 1), round(4 / FPS, 1)]
    assert not (dataset / "meta/modality.json").exists()


def test_inconsistencies_are_all_reported(dataset, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(dataset, broken)
    info_path = broken / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["total_frames"] += 1
    info_path.write_text(json.dumps(info))
    video = broken / schema.VIDEO_PATH.format(
        **schema.paths_for(1, video_key=schema.image_key("top"))
    )
    video.unlink()
    (broken / schema.EXTRA_PATH).write_text("{}\n")
    with pytest.raises(ValueError, match="not self-consistent") as error:
        validate_dataset(broken)
    message = str(error.value)
    assert "frames in all" in message
    assert "episode 1: video observation.images.cam_high has -1 frames" in message
    assert schema.EXTRA_PATH in message


def test_malformed_metadata_is_rejected(dataset, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(dataset, broken)
    info_path = broken / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["codebase_version"] = "v3.0"
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="codebase_version"):
        validate_dataset(broken)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            b"version https://git-lfs.github.com/spec/v1\noid sha256:"
            + b"0" * 64
            + b"\nsize 100\n",
            "is a Git LFS pointer",
        ),
        (b"not a video", "could not be decoded"),
    ],
)
def test_dataset_cli_reports_unreadable_video_as_json(dataset, tmp_path, capsys, payload, message):
    broken = tmp_path / "broken"
    shutil.copytree(dataset, broken)
    key = schema.image_key("top")
    video = broken / schema.VIDEO_PATH.format(**schema.paths_for(0, video_key=key))
    video.write_bytes(payload)
    assert dataset_cli(["validate", str(broken)]) == 1
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert report["ok"] is False
    assert f"episode 0: video {key} {message}" in report["error"]
    assert output.err == ""


def test_command_line_and_contact_sheet(dataset, tmp_path, capsys):
    main([str(dataset), "--sheet", str(tmp_path / "sheet.jpg")])
    out = capsys.readouterr().out
    assert json.loads(out[: out.rindex("}") + 1])["episodes"] == 2
    assert (tmp_path / "sheet.jpg").is_file()
    contact_sheet(dataset, tmp_path / "again.jpg", episodes=1, columns=2)
    assert (tmp_path / "again.jpg").stat().st_size > 0


def test_dataset_cli_reports_missing_metadata_as_json(tmp_path, capsys):
    assert dataset_cli(["validate", str(tmp_path)]) == 1
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert report["ok"] is False and "info.json" in report["error"]
    assert output.err == ""


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"version https://git-lfs.github.com/spec/v1\noid sha256:123", "is a Git LFS pointer"),
        (b"not parquet", "could not be decoded"),
    ],
)
def test_dataset_cli_reports_unreadable_parquet(dataset, tmp_path, capsys, payload, message):
    broken = tmp_path / "broken"
    shutil.copytree(dataset, broken)
    parquet = broken / schema.DATA_PATH.format(**schema.paths_for(0))
    parquet.write_bytes(payload)
    assert dataset_cli(["validate", str(broken)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert (
        report["ok"] is False and f"episode 0: Parquet {parquet.name} {message}" in report["error"]
    )


@pytest.mark.parametrize(("column", "length"), [("index", LENGTHS[0]), ("timestamp", 0)])
def test_dataset_cli_reports_missing_parquet_columns(dataset, tmp_path, capsys, column, length):
    import pyarrow.parquet as pq

    broken = tmp_path / "broken"
    shutil.copytree(dataset, broken)
    parquet = broken / schema.DATA_PATH.format(**schema.paths_for(0))
    table = pq.read_table(parquet).drop_columns([column]).slice(0, length)
    pq.write_table(table, parquet)
    listing = broken / "meta/episodes.jsonl"
    episodes = list(map(json.loads, listing.read_text().splitlines()))
    episodes[0]["length"] = length
    write_jsonl(listing, episodes)
    assert dataset_cli(["validate", str(broken)]) == 1
    message = json.loads(capsys.readouterr().out)["error"]
    assert f"episode 0: Parquet {parquet.name} is missing columns: {column}" in message


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("timestamp", "invalid", "timestamp must contain numbers"),
        (schema.STATE, None, f"{schema.STATE} is not 14-dimensional"),
        (schema.ACTION, 0.0, f"{schema.ACTION} is not 14-dimensional"),
    ],
)
def test_dataset_cli_reports_wrong_parquet_types(dataset, tmp_path, capsys, column, value, message):
    import pyarrow as pa
    import pyarrow.parquet as pq

    broken = tmp_path / "broken"
    shutil.copytree(dataset, broken)
    parquet = broken / schema.DATA_PATH.format(**schema.paths_for(0))
    table = pq.read_table(parquet)
    invalid = pa.array([value] * table.num_rows)
    table = table.set_column(table.schema.get_field_index(column), column, invalid)
    pq.write_table(table, parquet)
    assert dataset_cli(["validate", str(broken)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and f"episode 0: {message}" in report["error"]
