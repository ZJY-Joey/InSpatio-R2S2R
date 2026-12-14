"""Experiment record of `r2s2r eval`: dataset facts, the summary of a result folder, report.md."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from r2s2r.eval import record as record_module
from r2s2r.eval.rates import check_rates

pytestmark = pytest.mark.fast


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def write_dataset(root: Path) -> Path:
    """Three episodes as `r2s2r collect finalize` writes them; two products, two looks."""
    meta = root / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"fps": 20}), encoding="utf-8")
    skus = ["Capture_RI_003", "Capture_RI_006", "Capture_RI_003"]
    modes = ["clean", "random", "random"]
    _jsonl(
        meta / "episodes.jsonl",
        [
            {
                "episode_index": i,
                "tasks": ["Pick up the object and place it in the basket."],
                "length": 100 + i,
            }
            for i in range(3)
        ],
    )
    _jsonl(
        meta / "inspatio_episodes.jsonl",
        [
            {
                "episode_index": i,
                "task_name": "pick_place_basket_train",
                "spec": {"variant": {"sku": sku, "visual_mode": mode}, "config_hash": "abc123"},
                "expert": "r2s2r.tasks.pick_place_basket.expert:run",
                "randomization": {"layout": [], "appearance": [], "camera": {}},
                "control_hz": 20,
                "code_commit": "0123456789abcdef",
                "code_dirty": i == 2,
            }
            for i, (sku, mode) in enumerate(zip(skus, modes, strict=True))
        ],
    )
    return root


def test_dataset_facts_read_the_collection_meta(tmp_path):
    facts = record_module.dataset_facts(write_dataset(tmp_path / "data"))
    assert facts["episodes"] == 3 and facts["frames"] == 303 and facts["fps"] == 20
    assert facts["skus"] == {"Capture_RI_003": 2, "Capture_RI_006": 1}
    assert facts["visual_modes"] == {"clean": 1, "random": 2}
    assert facts["tasks"] == {"pick_place_basket_train": 3}
    assert facts["code_commits"] == ["0123456", "0123456 (uncommitted changes)"]
    assert facts["randomization"] == ["appearance", "camera", "layout"]
    assert facts["control_hz"] == [20]
    only = record_module.dataset_facts(tmp_path / "data", {"sku": ["Capture_RI_006"]})
    assert only["episodes"] == 1 and only["frames"] == 101


def _result(episode: str, sku: str, mode: str, success: bool, failure=None, checks=None) -> dict:
    return {
        "spec": {"episode_id": episode, "variant": {"sku": sku, "visual_mode": mode}},
        "mode": mode,
        "success": success,
        "failure": failure,
        "checks": checks or {},
        "rows": 300,
    }


RECORD = {
    "task": "pick_place_basket_eval",
    "layouts": "runs/eval/pick_place_basket_eval/layouts",
    "layouts_config_hash": "feedbeef",
    "count": 4,
    "modes": {"clean": 2, "random": 2},
    "model": {
        "name": "starvla_pi05_20hz",
        "data": {"source": "simulation", "dataset": "data/train | v2", "note": "six products"},
    },
    "deployment": {
        "client": {"config": "pi05_basket_20hz.py"},
        "execute_steps": 15,
        "control_hz": 20,
        "server": "r2s2r serve starvla /pkg --port {port}",
    },
    "eval_set": {"success": "mdp.object_in_container", "max_episode_s": 60.0},
    "code_commit": "fedcba9876543210",
    "code_dirty": True,
}
RESULTS = [
    _result("e0", "Capture_RI_007", "clean", True),
    _result("e1", "Capture_RI_010", "clean", False, {"kind": "timeout", "reason": "60 s"}),
    _result("e2", "Capture_RI_007", "random", False, None, {"at_rest": True, "released": False}),
]


def test_summarize_counts_successes_by_look_product_and_failure():
    report = record_module.summarize(RECORD, RESULTS, "runs/out")
    clean, random = report["modes"]["clean"], report["modes"]["random"]
    assert (clean["success"], clean["total"], clean["expected"], clean["rate"]) == (1, 2, 2, 0.5)
    assert clean["by_sku"] == {
        "Capture_RI_007": {"success": 1, "total": 1},
        "Capture_RI_010": {"success": 0, "total": 1},
    }
    assert clean["failures"] == {"timeout": 1}
    assert (random["success"], random["total"], random["expected"]) == (0, 1, 2)
    assert random["failures"] == {"success check failed: released": 1}
    assert report["model"] == "starvla_pi05_20hz" and report["out"] == "runs/out"
    empty = record_module.summarize(RECORD, [])
    assert empty["modes"]["clean"]["rate"] is None and empty["modes"]["clean"]["total"] == 0


def test_experiment_markdown_is_one_english_table():
    rate_check = check_rates(
        {"task_cfg.control_hz": 20.0, "dataset.fps": 16.0}, allow_mismatch=True
    )
    record = {**RECORD, "rate_check": rate_check, "data_facts": {}}
    text = record_module.experiment_markdown(record, record_module.summarize(record, RESULTS))
    lines = text.splitlines()
    assert lines[0] == "## starvla_pi05_20hz x pick_place_basket_eval"
    assert lines[2:4] == ["| Part | Item | Value |", "|---|---|---|"]
    assert all(line.count(" | ") >= 2 for line in lines[4:])  # every row has three cells
    assert "| **Data** | Source | simulation |" in text
    assert "data/train" not in text and "six products" not in text
    assert "/pkg" not in text and "r2s2r serve" not in text
    assert "| **Deployment** | Control rate (Hz) | 20 |" in text
    assert "| Rows executed per chunk | 15 |" in text
    assert "first 4 layouts the expert solved" in text
    assert "MISMATCH, allowed (--allow-rate-mismatch)" in text
    assert "| dataset.fps | 16.0000 Hz |" in text
    assert "| clean | 1/2 (50%, expected 2); failures: timeout 1 |" in text
    assert "| random | 0/1 (0%, expected 2)" in text
    assert "| clean by product | Capture_RI_007 1/1, Capture_RI_010 0/1 |" in text
    assert "fedcba9 (uncommitted changes)" in text
    assert text.isascii()


def test_first_draw_report_includes_unsolved_layouts():
    selection = "first draw of every planned episode, solved by the expert or not"
    record = {**RECORD, "eval_set": {**RECORD["eval_set"], "layouts": selection}}
    text = record_module.experiment_markdown(record, record_module.summarize(record, RESULTS))
    assert "first 4 planned episodes" in text
    assert selection in text
    assert "layouts the expert solved" not in text


def test_experiment_markdown_lists_dataset_facts(tmp_path):
    facts = record_module.dataset_facts(write_dataset(tmp_path / "data"))
    record = {**RECORD, "data_facts": facts, "rate_check": check_rates({"a": 20.0})}
    text = record_module.experiment_markdown(record, record_module.summarize(record, RESULTS))
    assert "| Episodes / frames / frame rate | 3 / 303 / 20 Hz |" in text
    assert "| Products (2) | Capture_RI_003 2, Capture_RI_006 1 |" in text
    assert "| **Rate check** | Verdict | agree:" in text


def test_summary_writes_summary_and_report_next_to_eval_json(tmp_path):
    out = tmp_path / "out"
    (out / "episodes").mkdir(parents=True)
    (out / "eval.json").write_text(json.dumps(RECORD), encoding="utf-8")
    for result in RESULTS:
        folder = out / "episodes" / result["spec"]["episode_id"]
        folder.mkdir()
        (folder / f"eval_{result['mode']}.json").write_text(json.dumps(result), encoding="utf-8")
    report = record_module.summary(out)
    assert json.loads((out / "summary.json").read_text()) == report
    assert (
        (out / "report.md").read_text().startswith("## starvla_pi05_20hz x pick_place_basket_eval")
    )
    assert report["modes"]["clean"]["success"] == 1


def test_report_allows_only_public_details_from_legacy_records(tmp_path):
    facts = record_module.dataset_facts(write_dataset(tmp_path / "data"))
    facts["experts"] = [str(tmp_path / "private-expert")]
    facts["instructions"] = ["private-instruction"]
    facts["randomization"] = ["wall | table"]
    record = {
        **RECORD,
        "layouts": str(tmp_path / "private-layouts"),
        "model": {
            **RECORD["model"],
            "data": {
                "source": "simulation",
                "dataset": str(tmp_path),
                "extra": {"private": ["private-metadata"]},
                "only": {"sku": ["example"], "secret": ["private-option"]},
            },
        },
        "deployment": {
            "control_hz": 20,
            "server": "demo --key private-arg",
            "client": {"config": str(tmp_path / "private-client"), "env": ["private-env"]},
            "other": ["private-field"],
        },
        "data_facts": facts,
    }
    report = record_module.summarize(record, RESULTS)
    report["modes"][str(tmp_path / "private-mode")] = report["modes"]["clean"]
    text = record_module.experiment_markdown(record, report)
    assert "private" not in text and str(tmp_path) not in text
    assert "sku example" in text and "config hash feedbeef" in text
    assert "wall \\| table" in text
    assert "| clean | 1/2 (50%, expected 2)" in text
    record.pop("layouts")
    assert record_module.experiment_markdown(record, report) == text
