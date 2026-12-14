"""Evaluation input identity and result integrity on synthetic layouts, without a simulator."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier

import pytest

from r2s2r.collect.experts.context import EpisodeSpec
from r2s2r.eval import identity
from r2s2r.eval.record import summarize, summary
from r2s2r.eval.run import bind_evaluation

pytestmark = pytest.mark.fast


def _selected():
    return [
        (EpisodeSpec(f"e{i}", "demo", i, {"sku": "example", "visual_mode": mode}), [{"x": i}])
        for i, mode in enumerate(("clean", "random"))
    ]


def _record(root):
    return {
        "task": "demo",
        **identity.selection(root, 7, _selected()),
        "layouts_config_hash": "abc",
        "count": 2,
        "modes": {"clean": 1, "random": 1},
        "model": {"name": "example", "config_sha256": "a" * 64},
        "handshake": identity.server_identity(
            {
                "model_id": "demo",
                "seed": 10,
                "weights_sha256": "b" * 64,
                "inference_sha256": "c" * 64,
                "private": "never-record",
            }
        ),
        "data_facts_sha256": "d" * 64,
        "deployment": {"control_hz": 20, "execute_steps": 15, "station_sha256": "e" * 64},
        "eval_set": {"success": "test.check", "max_episode_s": 5.0},
    }


def _row(record, index=0):
    spec, _ = _selected()[index]
    return {
        "spec": identity.episode_spec(spec),
        "mode": spec.variant["visual_mode"],
        "evaluation_id": record["evaluation_id"],
        "success": True,
    }


def _write(root, row):
    folder = root / "episodes" / row["spec"]["episode_id"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"eval_{row['mode']}.json"
    path.write_text(json.dumps(row), encoding="utf-8")
    return path


def test_resume_checks_every_shard_and_marks_partial_summary(tmp_path):
    record = _record(tmp_path)
    assert bind_evaluation(tmp_path, record, 2) == set()
    _write(tmp_path, _row(record))
    assert bind_evaluation(tmp_path, _record(tmp_path), 2) == {"e0"}
    report = summary(tmp_path)
    assert not report["complete"] and (report["completed"], report["expected"]) == (1, 2)
    assert "1/2 (partial)" in (tmp_path / "report.md").read_text()
    _write(tmp_path, _row(record, 1))
    assert summary(tmp_path)["complete"]
    for name in ("eval.json", "report.md", "summary.json"):
        text = (tmp_path / name).read_text()
        assert str(tmp_path) not in text and "never-record" not in text


@pytest.mark.parametrize(
    ("group", "key", "value"),
    [
        ("handshake", "weights_sha256", "f" * 64),
        ("handshake", "inference_sha256", "f" * 64),
        ("handshake", "model_id", "another"),
        ("handshake", "seed", 22),
        ("model", "config_sha256", "f" * 64),
        ("deployment", "station_sha256", "f" * 64),
        ("deployment", "execute_steps", 2),
        (None, "rate_check", {"allowed_mismatch": True}),
        (None, "data_facts_sha256", "f" * 64),
        (None, "plan_seed", 8),
    ],
)
def test_same_output_rejects_changed_inputs(tmp_path, group, key, value):
    original = _record(tmp_path)
    bind_evaluation(tmp_path, original, 2)
    new = deepcopy(original)
    (new[group] if group else new)[key] = value
    with pytest.raises(RuntimeError, match="new --out"):
        bind_evaluation(tmp_path, new, 2)
    assert json.loads((tmp_path / "eval.json").read_text()) == original


def test_changed_layouts_even_at_same_path_and_counts(tmp_path):
    original = _record(tmp_path)
    bind_evaluation(tmp_path, original, 1)
    moved = _selected()
    moved[0][1][0]["x"] = 100
    swapped = _selected()
    for spec, _ in swapped:
        spec.variant["visual_mode"] = "clean" if spec.episode_id == "e1" else "random"
    for chosen in (moved, swapped, _selected()[::-1]):
        changed = {**original, **identity.selection(tmp_path, 7, chosen)}
        with pytest.raises(RuntimeError, match="new --out"):
            bind_evaluation(tmp_path, changed, 1)
    with pytest.raises(ValueError, match="Duplicate episode"):
        identity.selection(tmp_path, 7, _selected() * 2)


def test_concurrent_first_shards_never_overwrite_each_other(tmp_path):
    start = Barrier(2)

    def initial(seed):
        record = _record(tmp_path)
        record["handshake"]["seed"] = seed
        start.wait(timeout=10)
        try:
            bind_evaluation(tmp_path, record, 2)
        except RuntimeError as exc:
            assert "another evaluation" in str(exc)
            return None
        return seed

    with ThreadPoolExecutor(max_workers=2) as pool:
        accepted = list(pool.map(initial, [10, 11]))
    assert accepted.count(None) == 1
    assert json.loads((tmp_path / "eval.json").read_text())["handshake"]["seed"] in accepted


def test_old_server_requires_fresh_single_shard(tmp_path):
    record = _record(tmp_path)
    record["handshake"].pop("weights_sha256")
    with pytest.raises(RuntimeError, match="weights_sha256"):
        bind_evaluation(tmp_path, record, 2)
    assert not (tmp_path / "eval.json").exists()
    assert bind_evaluation(tmp_path, record, 1) == set()
    with pytest.raises(RuntimeError, match="weights_sha256"):
        bind_evaluation(tmp_path, record, 1)


def test_summary_and_resume_reject_foreign_rows_and_wrong_location(tmp_path):
    record = _record(tmp_path)
    bind_evaluation(tmp_path, record, 1)
    row = _row(record)
    row["evaluation_id"] = "0" * 64
    _write(tmp_path, row)
    with pytest.raises(ValueError, match="another evaluation"):
        bind_evaluation(tmp_path, record, 1)
    with pytest.raises(ValueError, match="another evaluation"):
        summary(tmp_path)
    assert not (tmp_path / "summary.json").exists()
    row = _row(record)
    row["spec"]["seed"] += 1
    path = _write(tmp_path, row)
    with pytest.raises(ValueError, match="selected layouts"):
        summary(tmp_path)
    path.write_text(json.dumps(_row(record, 1)))
    with pytest.raises(ValueError, match="Result path"):
        summary(tmp_path)


def test_orphans_and_legacy_results(tmp_path):
    record = _record(tmp_path)
    record.pop("episodes")
    record["evaluation_id"] = "old"
    row = _row(record)
    row.pop("evaluation_id")
    record.pop("evaluation_id")
    _write(tmp_path, row)
    with pytest.raises(RuntimeError, match=r"without eval\.json"):
        bind_evaluation(tmp_path, _record(tmp_path), 1)
    (tmp_path / "eval.json").write_text(json.dumps(record))
    assert summary(tmp_path)["completed"] == 1
    with pytest.raises(RuntimeError, match="new --out"):
        bind_evaluation(tmp_path, _record(tmp_path), 1)
    with pytest.raises(ValueError, match="Duplicate result"):
        summarize(record, [row, row])
    other = deepcopy(row)
    other["spec"]["episode_id"] = "e2"
    with pytest.raises(ValueError, match="More results"):
        summarize(record, [row, other])
    for change in (
        {"mode": "unknown"},
        {"mode": "random"},
        {"success": "false"},
        {"evaluation_id": "new"},
    ):
        with pytest.raises(ValueError):
            summarize(record, [{**row, **change}])
    for path in ("/private/output", "../private", r"C:\private\run"):
        assert not summarize(record, [row], path)["out"]


def test_server_identity_accepts_only_stable_fields():
    server = identity.server_identity({"model_id": "/private/path", "args": ["private"]})
    assert "private" not in str(server)
    for change in ({"seed": "private"}, {"weights_sha256": "invalid"}, {"inference_sha256": "x"}):
        with pytest.raises(ValueError):
            identity.server_identity(change)
