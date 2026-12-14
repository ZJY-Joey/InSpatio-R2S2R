"""Progress of a collection: how far each stage got and why episodes failed. No simulator."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .store import RunStore


def status(run_dir: Path) -> dict:
    store = RunStore(run_dir)
    plan, specs = store.plan(), store.specs()
    counts, reasons, by_object = Counter(), Counter(), {}
    for spec in specs:
        physics = store.result(spec.episode_id, "physics")
        if physics is None:
            counts["physics pending"] += 1
            continue
        key = spec.variant.get("sku", "-")
        ok, total = by_object.get(key, (0, 0))
        by_object[key] = (ok + bool(physics["success"]), total + 1)
        if not physics["success"]:
            counts["physics failed"] += 1
            failure = physics["attempts"][-1]["failure"]
            if failure:
                reasons[f"{failure['kind']}: {failure['reason'][:60]}"] += 1
            else:
                failed = [
                    name
                    for name, value in physics["attempts"][-1]["checks"].items()
                    if value is False
                ]
                reasons["success checks failed: " + ", ".join(failed)] += 1
            continue
        receipt = store.result(spec.episode_id, "receipt")
        if receipt is None:
            counts["physics succeeded, render pending"] += 1
        elif receipt["accepted"]:
            counts["accepted"] += 1
        else:
            counts["acceptance failed"] += 1
            reasons["acceptance: " + "; ".join(receipt["errors"])[:80]] += 1
    print(
        f"task {plan['task']}, {len(specs)} episodes, config hash {plan['config_hash']}, {plan['control_hz']} Hz"
    )
    for name, value in counts.items():
        print(f"  {name}: {value}")
    if by_object:
        print(
            "  physics success rate by object: "
            + ", ".join(f"{k} {ok}/{n}" for k, (ok, n) in sorted(by_object.items()))
        )
    for reason, value in reasons.most_common(8):
        print(f"  [{value}] {reason}")
    return {"counts": dict(counts), "reasons": dict(reasons), "by_object": by_object}
