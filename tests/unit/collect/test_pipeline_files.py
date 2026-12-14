"""The collection pipeline without a simulator: finalize's hard links, clean and the config hash."""

from __future__ import annotations

import json
import os

import pytest

from r2s2r.collect.pipeline import plan
from r2s2r.collect.pipeline.clean import clean
from r2s2r.collect.pipeline.finalize import link_or_copy
from r2s2r.datasets import schema

pytestmark = pytest.mark.fast


def test_link_or_copy_shares_data(tmp_path):
    source = tmp_path / "a.mp4"
    source.write_bytes(b"video")
    assert link_or_copy(source, tmp_path / "b.mp4")
    assert (tmp_path / "b.mp4").stat().st_ino == source.stat().st_ino
    source.unlink()
    assert (tmp_path / "b.mp4").read_bytes() == b"video"


def _spec(episode_id, seed, config_hash="abc"):
    return {
        "episode_id": episode_id,
        "task": "demo_task",
        "seed": seed,
        "variant": {"sku": "box", "visual_mode": "clean"},
        "attempt": 0,
        "config_hash": config_hash,
    }


def _run_with_dataset(tmp_path, name, seeds=(11, 12)):
    """A run with two rendered episodes and a dataset that holds its first one (hard links)."""
    run, dataset = tmp_path / "runs" / name, tmp_path / "output" / name
    run.mkdir(parents=True)
    (run / "plan.json").write_text(json.dumps({"task": "demo_task", "config_hash": "abc"}))
    for episode_id, seed in zip(("ep_0", "ep_1"), seeds, strict=True):
        folder = run / "episodes" / episode_id
        (folder / "videos").mkdir(parents=True)
        (folder / "physics.json").write_text(json.dumps({"spec": _spec(episode_id, seed)}))
        for name_ in ("physics.npz", "render.json", "receipt.json"):
            (folder / name_).write_text("x")
        for key in schema.CAMERAS.values():
            (folder / "videos" / f"{key}.mp4").write_bytes(b"v" * 100)
    for camera, key in schema.CAMERAS.items():
        target = dataset / schema.VIDEO_PATH.format(
            **schema.paths_for(0, video_key=schema.image_key(camera))
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(run / "episodes" / "ep_0" / "videos" / f"{key}.mp4", target)
    (dataset / schema.EXTRA_PATH).parent.mkdir(parents=True, exist_ok=True)
    row = {
        "episode_index": 0,
        "episode_id": "ep_0",
        "task_name": "demo_task",
        "spec": _spec("ep_0", seeds[0]),
    }
    (dataset / schema.EXTRA_PATH).write_text(json.dumps(row) + "\n")
    return run, dataset


def test_clean_removes_only_episodes_in_dataset(tmp_path):
    run, dataset = _run_with_dataset(tmp_path, "demo")

    assert clean(run, dataset, dry_run=True)["removed"] == ["ep_0"]
    assert (run / "episodes" / "ep_0" / "videos").is_dir()
    result = clean(run, dataset)
    assert (
        result["removed"] == ["ep_0"]
        and result["freed_bytes"] == 0
        and result["shared_bytes"] == 300
    )
    kept = run / "episodes" / "ep_0"
    assert not (kept / "videos").exists() and not (kept / "receipt.json").exists()
    assert (kept / "physics.npz").exists()
    assert (run / "episodes" / "ep_1" / "videos").is_dir()
    assert (run / "episodes" / "ep_1" / "receipt.json").exists()
    assert all(path.read_bytes() == b"v" * 100 for path in dataset.rglob("*.mp4"))


def test_clean_refuses_the_dataset_of_another_run(tmp_path):
    # Every run numbers its episodes from ep_000000: a dataset of another run (other seeds) must
    # not delete this run's videos
    run, _ = _run_with_dataset(tmp_path, "mine", seeds=(11, 12))
    _, other_dataset = _run_with_dataset(tmp_path, "other", seeds=(21, 22))
    with pytest.raises(ValueError, match="is not a dataset of"):
        clean(run, other_dataset)
    assert all((run / "episodes" / e / "videos").is_dir() for e in ("ep_0", "ep_1"))
    assert (run / "episodes" / "ep_0" / "receipt.json").exists()

    # A different config hash (same seeds) is refused as well
    extra = other_dataset / schema.EXTRA_PATH
    row = json.loads(extra.read_text())
    row["spec"] = _spec("ep_0", 11, config_hash="other")
    extra.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="config hash"):
        clean(run, other_dataset)
    assert (run / "episodes" / "ep_0" / "videos").is_dir()


def test_clean_needs_the_dataset(tmp_path):
    run = tmp_path / "runs" / "demo"
    run.mkdir(parents=True)
    (run / "plan.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="Run finalize first"):
        clean(run, tmp_path / "missing")


class _Config:
    """A task config as the snapshot reads it: asset paths under the asset root."""

    def __init__(self, root) -> None:
        self.root = root

    def to_dict(self) -> dict:
        return {"control_hz": 20, "scene": {"usd": str(self.root / "assets/scenes/a/scene.usdc")}}


def _asset_root(folder, manifest: dict):
    (folder / "assets").mkdir(parents=True)
    (folder / "assets/asset_manifest.json").write_text(json.dumps(manifest))
    return folder


def test_config_hash_uses_the_asset_root_of_the_call(tmp_path, monkeypatch):
    """The root may be set after this module is imported, as the registry reads it on every call."""
    first = _asset_root(tmp_path / "first", {"scenes": {"a": {"sha256": "1"}}})
    second = _asset_root(tmp_path / "second", {"scenes": {"a": {"sha256": "1"}}})

    monkeypatch.setenv("R2S2R_ASSET_ROOT", str(first))
    snapshot = plan.config_snapshot(_Config(first))
    digest = plan.config_hash(_Config(first))
    monkeypatch.setenv("R2S2R_ASSET_ROOT", str(second))

    # The same assets in another folder give the same content, with no absolute path in it.
    assert snapshot["scene"]["usd"] == "assets/scenes/a/scene.usdc"
    assert plan.config_snapshot(_Config(second)) == snapshot
    assert plan.config_hash(_Config(second)) == digest
    # The manifest of the root in use is the one hashed.
    (second / "assets/asset_manifest.json").write_text(
        json.dumps({"scenes": {"a": {"sha256": "2"}}})
    )
    assert plan.config_hash(_Config(second)) != digest
