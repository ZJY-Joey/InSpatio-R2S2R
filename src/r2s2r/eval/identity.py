"""Bind a shard and its episode results to the same inputs without storing the layouts."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def digest(value: object) -> str:
    """Stable across JSON round trips and dictionary insertion orders."""
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def server_identity(handshake: dict) -> dict:
    """Keep stable inference fields only. Never write arbitrary server metadata to disk."""
    public = {}
    for key in ("server_name", "model_id"):
        if key in handshake:
            value = str(handshake[key])
            public[key] = value if re.fullmatch(r"[\w.-]{1,128}", value) else digest(value)
    for key in ("weights_sha256", "inference_sha256"):
        if key in handshake:
            if not re.fullmatch("[0-9a-f]{64}", str(handshake[key])):
                raise ValueError(f"Invalid {key} in policy handshake")
            public[key] = handshake[key]
    for key in ("seed", "control_hz", "action_chunk_size", "period_s"):
        if key in handshake:
            if type(handshake[key]) not in (int, float):
                raise ValueError(f"Invalid {key} in policy handshake")
            public[key] = handshake[key]
    return public


def episode_spec(spec) -> dict:
    """Fields written alongside a rollout and checked on resume."""
    return {
        "episode_id": spec.episode_id,
        "task": spec.task,
        "seed": spec.seed,
        "attempt": spec.attempt,
        "variant": spec.variant,
    }


def selection(layouts: Path, seed: int, chosen: list) -> dict:
    """Fingerprint the ordered selection after filtering, retries and mode balancing."""
    episodes = {}
    inputs = []
    for spec, layout in chosen:
        if spec.episode_id in episodes:
            raise ValueError("Duplicate episode ID in selected layouts")
        episodes[spec.episode_id] = {
            "mode": spec.variant["visual_mode"],
            "spec_sha256": digest(episode_spec(spec)),
        }
        inputs.append((spec.to_json(), layout))
    return {
        "plan_seed": seed,
        "layouts_sha256": digest([str(layouts.resolve()), inputs]),
        "episodes": episodes,
    }


def evaluation_id(record: dict) -> str:
    """Identify the inputs, not the free notes, config filename or checkout revision."""
    model = {k: v for k, v in record["model"].items() if k not in ("note", "config")}
    fields = (
        "task",
        "layouts",
        "layouts_config_hash",
        "plan_seed",
        "layouts_sha256",
        "episodes",
        "count",
        "modes",
        "eval_set",
        "handshake",
        "rate_check",
        "data_facts",
        "data_facts_sha256",
        "deployment",
    )
    return digest({"model": model, **{k: record.get(k) for k in fields}})


def validate_results(record: dict, results: list[dict]) -> set[str]:
    """Reject mixed or duplicated results, but permit incomplete and legacy summaries."""
    expected = record["modes"]
    if sum(expected.values()) != record["count"]:
        raise ValueError("Inconsistent expected episode counts")
    planned = record.get("episodes")
    if planned is not None or "evaluation_id" in record:
        if planned is None or record.get("evaluation_id") != evaluation_id(record):
            raise ValueError("Evaluation identity does not match eval.json")
        if Counter(x["mode"] for x in planned.values()) != expected:
            raise ValueError("Selected episodes do not match expected mode counts")
    seen = set()
    counts = Counter()
    for result in results:
        spec = result["spec"]
        episode_id = spec["episode_id"]
        mode = result["mode"]
        if episode_id in seen:
            raise ValueError(f"Duplicate result for {episode_id}")
        if mode not in expected or spec["variant"]["visual_mode"] != mode:
            raise ValueError(f"Unexpected visual mode for {episode_id}")
        if spec.get("task", record["task"]) != record["task"]:
            raise ValueError(f"Unexpected task for {episode_id}")
        if type(result["success"]) is not bool:
            raise ValueError(f"Invalid success flag for {episode_id}")
        if planned is not None:
            if result.get("evaluation_id") != record["evaluation_id"]:
                raise ValueError(f"Result for {episode_id} belongs to another evaluation")
            if planned.get(episode_id) != {"mode": mode, "spec_sha256": digest(spec)}:
                raise ValueError(f"Result for {episode_id} does not match the selected layouts")
        elif "evaluation_id" in result:
            raise ValueError("Cannot combine fingerprinted results with a legacy evaluation")
        counts[mode] += 1
        if counts[mode] > expected[mode]:
            raise ValueError(f"More results than planned for {mode}")
        seen.add(episode_id)
    return seen


def read_results(folder: Path) -> list[dict]:
    """Read complete JSON files only, checking both path components against each result."""
    rows = []
    for path in sorted((folder / "episodes").glob("*/eval_*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if (
            path.parent.name != result["spec"]["episode_id"]
            or path.name != f"eval_{result['mode']}.json"
        ):
            raise ValueError("Result path does not match its episode ID and visual mode")
        rows.append(result)
    return rows
