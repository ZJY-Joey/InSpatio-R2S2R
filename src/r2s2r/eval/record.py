"""Experiment record: which data trained the model, how it was deployed, on which evaluation set it
ran, whether the control rates agreed, and the results, as one table per experiment (report.md).
The training itself (recipe, weights, EMA, ...) is not part of the evaluation record.

Where each part comes from:
- Data: the model config's ``data`` (optional). With ``data.dataset`` pointing to a LeRobot
  dataset written by ``r2s2r collect finalize`` (optionally ``data.only`` to keep some products or
  looks), its meta files give the collection task, config hash, code version, expert, products,
  looks, randomization terms, episode and frame counts and the frame rate.
- Deployment: recorded at evaluation time: the control rate and rows executed per chunk.
- Rate check: every stated control rate and the verdict (r2s2r.eval.rates).
- Evaluation set: task, layout config hash, counts per look, success check, time limit, code version.
- Results: successes / attempts per look, by product and by failure reason (summary.json).
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

from r2s2r.datasets import schema
from r2s2r.datasets.inspect import read_jsonl
from r2s2r.eval import identity
from r2s2r.eval.model_cfg import record_data

logger = logging.getLogger(__name__)


def dataset_facts(path: str | Path, only: dict | None = None) -> dict:
    """Facts of a LeRobot dataset written by `r2s2r collect finalize`. Each episode's task, variant,
    expert and randomization are in its meta/inspatio_episodes.jsonl."""
    root = Path(path)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    episodes = {row["episode_index"]: row for row in read_jsonl(root / "meta" / "episodes.jsonl")}
    rows = [
        row
        for row in read_jsonl(root / schema.EXTRA_PATH)
        if all(row["spec"]["variant"][key] in values for key, values in (only or {}).items())
    ]
    variants = [row["spec"]["variant"] for row in rows]
    commits = {
        row["code_commit"][:7] + (" (uncommitted changes)" if row["code_dirty"] else "")
        for row in rows
    }
    return {
        "episodes": len(rows),
        "frames": sum(episodes[row["episode_index"]]["length"] for row in rows),
        "fps": info["fps"],
        "instructions": sorted(
            {task for row in rows for task in episodes[row["episode_index"]]["tasks"]}
        ),
        "skus": dict(sorted(Counter(variant["sku"] for variant in variants).items())),
        "visual_modes": dict(Counter(variant["visual_mode"] for variant in variants)),
        "tasks": dict(Counter(row["task_name"] for row in rows)),
        "config_hashes": sorted({row["spec"]["config_hash"] for row in rows}),
        "code_commits": sorted(commits),
        "experts": sorted({row["expert"] for row in rows}),
        "randomization": sorted({term for row in rows for term in row["randomization"]}),
        "control_hz": sorted({row["control_hz"] for row in rows}),
    }


def _counts(counter: dict) -> str:
    return ", ".join(f"{_cell(key)} {_cell(value)}" for key, value in counter.items())


def _cell(value) -> str:
    if isinstance(value, dict):
        return "; ".join(f"{_cell(key)} {_cell(item)}" for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(_cell(item) for item in value)
    if "/" in str(value) or "\\" in str(value):
        return "[path omitted]"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _commit(record: dict) -> str:
    commit = (record.get("code_commit") or "")[:7] or "unknown"
    return commit + (" (uncommitted changes)" if record.get("code_dirty") else "")


def failure_reason(result: dict) -> str:
    """One label per failed episode: the failure kind, or the success checks that did not pass."""
    failure = result.get("failure")
    if failure:
        return failure["kind"]
    failed = [key for key, value in (result.get("checks") or {}).items() if value is False]
    return "success check failed: " + ", ".join(failed)


def experiment_markdown(record: dict, report: dict) -> str:
    """One experiment as one table: data, deployment, rate check, evaluation set, results."""
    rows: list[tuple[str, str, str]] = []

    # Existing eval.json files may still contain plain commands, paths and free-form metadata.
    # Allowlist inputs here as well as at collection time.
    data = record_data(record["model"].get("data") or {})
    facts = record.get("data_facts") or {}
    for key, label in (("source", "Source"), ("only", "Subset")):
        if key in data:
            rows.append(("Data", label, _cell(data[key])))
    if facts:
        rows.append(
            (
                "Data",
                "Collection task",
                f"{_counts(facts['tasks'])} (config hash {_cell(facts['config_hashes'])}, "
                f"code {_cell(facts['code_commits'])})",
            )
        )
        rows.append(("Data", "Expert", _cell(facts["experts"])))
        rows.append(("Data", "Randomization terms", _cell(facts["randomization"])))
        rows.append(("Data", f"Products ({len(facts['skus'])})", _counts(facts["skus"])))
        rows.append(("Data", "Looks", _counts(facts["visual_modes"])))
        rows.append(
            (
                "Data",
                "Episodes / frames / frame rate",
                f"{facts['episodes']} / {facts['frames']} / {facts['fps']} Hz",
            )
        )

    deployment = record.get("deployment", {})
    for key, label in (
        ("control_hz", "Control rate (Hz)"),
        ("execute_steps", "Rows executed per chunk"),
    ):
        if isinstance(deployment.get(key), (int, float)):
            rows.append(("Deployment", label, str(deployment[key])))

    rate = record.get("rate_check")
    if rate:
        verdict = (
            "agree"
            if rate["ok"]
            else (
                "MISMATCH, allowed (--allow-rate-mismatch)"
                if rate["allowed_mismatch"]
                else "MISMATCH"
            )
        )
        rows.append(
            (
                "Rate check",
                "Verdict",
                f"{verdict}: spread {rate['spread_hz']:.4f} Hz, tolerance {rate['tolerance_hz']:g} Hz",
            )
        )
        rows += [
            ("Rate check", _cell(name), f"{value:.4f} Hz")
            for name, value in rate["sources_hz"].items()
        ]

    eval_set = record["eval_set"]
    rows.append(
        (
            "Evaluation",
            "Evaluation set",
            f"{_cell(record['task'])} (config hash {_cell(record['layouts_config_hash'])})",
        )
    )
    per_mode = ", ".join(f"{_cell(mode)} {count}" for mode, count in record["modes"].items())
    selection = eval_set.get("layouts")
    episodes = "planned episodes" if selection else "layouts the expert solved"
    rows.append(("Evaluation", "Episodes", f"first {record['count']} {episodes} ({per_mode})"))
    if selection:
        rows.append(("Evaluation", "Layout selection", _cell(selection)))
    rows.append(("Evaluation", "Success check", _cell(eval_set["success"])))
    rows.append(("Evaluation", "Time limit (s)", str(eval_set["max_episode_s"])))
    rows.append(("Evaluation", "Code", _cell(_commit(record))))

    status = "complete" if report["complete"] else "partial"
    rows.append(
        ("Evaluation", "Progress", f"{report['completed']}/{report['expected']} ({status})")
    )
    if "plan_seed" in record:
        rows.append(("Evaluation", "Plan seed", _cell(record["plan_seed"])))

    for mode, row in report["modes"].items():
        rate_text = f"{row['rate'] * 100:.0f}%" if row["rate"] is not None else "n/a"
        text = f"{row['success']}/{row['total']} ({rate_text}, expected {row['expected']})"
        if row["failures"]:
            text += f"; failures: {_cell(row['failures'])}"
        rows.append(("Results", _cell(mode), text))
        if row["by_sku"]:
            by_sku = ", ".join(
                f"{_cell(sku)} {cell['success']}/{cell['total']}"
                for sku, cell in row["by_sku"].items()
            )
            rows.append(("Results", f"{_cell(mode)} by product", by_sku))

    lines = [
        f"## {_cell(report['model'])} x {_cell(record['task'])}",
        "",
        "| Part | Item | Value |",
        "|---|---|---|",
    ]
    previous = None
    for part, key, value in rows:
        lines.append(f"| {'**' + part + '**' if part != previous else ''} | {key} | {value} |")
        previous = part
    return "\n".join(lines) + "\n"


def summarize(record: dict, results: list[dict], out: str = "") -> dict:
    """Success counts per look (mode), with products and failure reasons, from the episode results
    of one evaluation folder."""
    identity.validate_results(record, results)
    rows = defaultdict(list)
    for result in results:
        rows[result["mode"]].append(result)
    location = PureWindowsPath(out)
    report = {
        "task": record["task"],
        "model": record["model"]["name"],
        "out": "" if location.anchor or ".." in location.parts else str(out),
        "completed": len(results),
        "expected": record["count"],
        "complete": len(results) == record["count"],
        "modes": {},
    }
    for mode, expected in record["modes"].items():
        found = rows.get(mode, [])
        by_sku: dict = defaultdict(lambda: [0, 0])
        failures: Counter = Counter()
        for result in found:
            sku = result["spec"]["variant"].get("sku", "")
            by_sku[sku][0] += bool(result["success"])
            by_sku[sku][1] += 1
            if not result["success"]:
                failures[failure_reason(result)] += 1
        success = sum(bool(result["success"]) for result in found)
        report["modes"][mode] = {
            "success": success,
            "total": len(found),
            "expected": expected,
            "rate": success / len(found) if found else None,
            "by_sku": {
                sku: {"success": hits, "total": total}
                for sku, (hits, total) in sorted(by_sku.items())
            },
            "failures": dict(failures),
        }
    return report


def summary(out_dir: str | Path) -> dict:
    """Summarize one evaluation folder: log the success counts and write summary.json and
    report.md next to eval.json."""
    from r2s2r.collect.pipeline.store import read_json, write_json

    out = Path(out_dir)
    record = read_json(out / "eval.json")
    report = summarize(record, identity.read_results(out))
    for mode, row in report["modes"].items():
        logger.info(
            "%-6s %d/%d (expected %d)  %s%s",
            mode,
            row["success"],
            row["total"],
            row["expected"],
            "  ".join(f"{sku} {c['success']}/{c['total']}" for sku, c in row["by_sku"].items()),
            f"  failures: {row['failures']}" if row["failures"] else "",
        )
    write_json(out / "summary.json", report)
    (out / "report.md").write_text(experiment_markdown(record, report), encoding="utf-8")
    logger.info("experiment record: report.md (%d/%d)", report["completed"], report["expected"])
    return report
