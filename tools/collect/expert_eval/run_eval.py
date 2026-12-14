"""Unified L0 (offline Pinocchio) + L1 (Isaac Lab physics) CRN evaluation & forensic diagnosis CLI.

Examples:
  # L0 fast offline planning coverage scan (no simulator startup!)
  tools/collect/isaac.sh -m tools.collect.expert_eval.run_eval offline --task pick_place_basket_eval_object_ood --count 240 --seed 1001

  # L1 live Isaac Lab physics benchmark (single-attempt strict gate + ledger)
  tools/collect/isaac.sh -m tools.collect.expert_eval.run_eval physics --task pick_place_basket_eval_object_ood --split dev --tag v0_baseline

  # Sharded parallel Isaac physics + merge report
  tools/collect/isaac.sh -m tools.collect.expert_eval.run_eval physics --task pick_place_basket_eval_object_ood --split sealed --tag v3 --shard 0/4
  tools/collect/isaac.sh -m tools.collect.expert_eval.run_eval summarize --task pick_place_basket_eval_object_ood --split sealed --tag v3
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

EVAL_ROOT = Path("runs/expert_eval")

# Fixed deterministic Dev vs Sealed CRN splits (never change sealed seeds!)
# (episodes per SKU, base seed)
SPLITS = {"smoke": (1, 3001), "dev": (4, 3001), "sealed": (8, 20261204)}


def _resolve_specs(
    task: str, split: str, count: int | None, seed: int | None, only_items: list[str] | None
):
    from r2s2r.collect.pipeline.plan import make_specs, parse_only
    from r2s2r.tasks.registry import get_task

    cfg = get_task(task)()
    only = parse_only(list(only_items or ["visual_mode=clean"]), cfg.variation)
    per_sku, preset_seed = SPLITS[split]
    n = count if count is not None else per_sku * len(only.get("sku", cfg.variation["sku"]))
    s = seed if seed is not None else preset_seed
    specs, digest = make_specs(get_task(task), n, seed=s, only=only)
    return cfg, specs, digest, s


def _run_dir(task: str, split: str, tag: str) -> Path:
    return EVAL_ROOT / f"{tag}__{task}__{split}"


def cmd_offline(args) -> None:
    """L0 offline planning scan without launching Isaac Sim."""
    from r2s2r.collect.experts.context import ContainerState, ExpertFailure, ObjectState
    from r2s2r.collect.experts.planning.kinematics import ArmKinematics
    from r2s2r.collect.pipeline.robot import load_robot_info
    from r2s2r.simulators.isaac.assets.registry import get_container, get_object, get_scene

    cfg, specs, _, seed = _resolve_specs(args.task, args.split, args.count, args.seed, args.only)
    robot = load_robot_info()
    kin = {side: ArmKinematics(arm) for side, arm in robot.arms.items()}
    scene = get_scene()
    basket_asset = get_container()

    # Import task-specific layout sampler & planner
    import importlib

    expert_entry = args.expert or cfg.expert
    mod_name, _, _ = expert_entry.partition(":")
    expert_mod = importlib.import_module(mod_name)
    plan_fn = getattr(expert_mod, "plan_pick_place", None)
    if plan_fn is None:
        raise ValueError(f"{mod_name} does not expose plan_pick_place for offline scan")

    # The task samples the layout itself, with its own randomization ranges
    if not hasattr(cfg, "sample_offline_layout"):
        raise ValueError(
            f"task {args.task} does not define sample_offline_layout for the offline scan"
        )
    sampler = cfg.sample_offline_layout

    ok_total = 0
    by_face = defaultdict(lambda: [0, 0])
    by_sku = defaultdict(lambda: [0, 0])
    reasons = Counter()
    tilts = []
    t0 = time.monotonic()

    for spec in specs:
        item_asset = get_object(spec.variant["sku"])
        item_pose, basket_pose, rec = sampler(spec)
        item = ObjectState(
            item_asset.name,
            item_asset.label_zh,
            item_asset.label_en,
            item_pose,
            item_asset.bounds_m,
            item_asset.hull_m,
            item_asset.mass_kg,
        )
        basket = ContainerState(
            basket_asset.name,
            basket_pose,
            basket_asset.inner_half_extent_m,
            basket_asset.rim_height_m,
            basket_asset.floor_top_m,
        )
        arm = spec.variant.get("arm", "auto")
        arms_to_try = [arm] if arm in ("left", "right") else ["left", "right"]

        passed = False
        last_err = ""
        for side in arms_to_try:
            try:
                import inspect

                if "side" in inspect.signature(plan_fn).parameters:
                    plan = plan_fn(
                        kin[side], item, basket, side=side, table_top_z_m=scene.table_top_z_m
                    )
                else:
                    plan = plan_fn(kin[side], item, basket)
                passed = True
                if hasattr(plan, "tilt_deg"):
                    tilts.append(float(plan.tilt_deg))
                break
            except ExpertFailure as err:
                last_err = str(err)

        face = str(rec.get("rest_face", "upright"))
        sku = str(spec.variant["sku"])
        by_face[face][1] += 1
        by_sku[sku][1] += 1
        if passed:
            ok_total += 1
            by_face[face][0] += 1
            by_sku[sku][0] += 1
        else:
            reasons[last_err[:80]] += 1

    wall = time.monotonic() - t0
    print(f"[offline] task={args.task} split={args.split} seed={seed} expert={expert_entry}")
    print(
        f"[offline] feasible: {ok_total}/{len(specs)} ({100.0 * ok_total / max(1, len(specs)):.1f}%) in {wall:.2f}s"
    )
    print("  By rest face:")
    for z in sorted(by_face):
        ok, tot = by_face[z]
        print(f"    {z:12s}: {ok:3d}/{tot:3d} ({100.0 * ok / max(1, tot):5.1f}%)")
    print("  By SKU:")
    for s in sorted(by_sku):
        ok, tot = by_sku[s]
        print(f"    {s:20s}: {ok:3d}/{tot:3d} ({100.0 * ok / max(1, tot):5.1f}%)")
    if reasons:
        print("  Top failure reasons:")
        for msg, cnt in reasons.most_common(5):
            print(f"    {cnt:3d}x {msg}")


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np

    n = len(records)
    task_ok = sum(1 for r in records if r["audit"]["task_success"])
    strict_ok = sum(1 for r in records if r["audit"]["strict_pass"])
    cats = Counter(r["audit"]["category"] for r in records)
    by_face = defaultdict(lambda: [0, 0, 0])  # [strict, task, total]
    by_sku = defaultdict(lambda: [0, 0, 0])
    # The expert gave up before moving (no arm has a plan). The collector would move on to the next layout
    # without counting a failure, so report the rest separately as "planned".
    no_plan = sum(1 for r in records if (r.get("failure") or {}).get("kind") == "layout_infeasible")

    shifts, tilts, durs, pauses = [], [], [], []
    for r in records:
        a = r["audit"]
        v = r["variant"]
        z = str((r.get("layout") or {}).get("rest_face", "upright"))
        s = str(v["sku"])
        for d, k in ((by_face, z), (by_sku, s)):
            d[k][2] += 1
            if a["task_success"]:
                d[k][1] += 1
            if a["strict_pass"]:
                d[k][0] += 1
        shifts.append(a["basket_max_shift_mm"])
        tilts.append(a["basket_max_tilt_deg"])
        if a["task_success"]:
            durs.append(a["expert_duration_s"])
            pauses.append(a["max_continuous_pause_s"])

    return {
        "count": n,
        "task_success": task_ok,
        "task_success_rate": round(task_ok / max(1, n), 4),
        "strict_pass": strict_ok,
        "strict_pass_rate": round(strict_ok / max(1, n), 4),
        "planned": n - no_plan,
        "planned_rate": round((n - no_plan) / max(1, n), 4),
        "task_success_rate_of_planned": round(task_ok / max(1, n - no_plan), 4),
        "basket_upright_rate": round(
            sum(1 for r in records if r["audit"]["basket_upright"]) / max(1, n), 4
        ),
        "basket_shift_ok_rate": round(
            sum(1 for r in records if r["audit"]["basket_shift_ok"]) / max(1, n), 4
        ),
        "no_env_collision_rate": round(
            sum(1 for r in records if r["audit"]["no_env_collision"]) / max(1, n), 4
        ),
        "no_obvious_pause_rate": round(
            sum(1 for r in records if r["audit"]["no_obvious_pause"]) / max(1, n), 4
        ),
        "max_basket_shift_mm": round(max(shifts), 2) if shifts else 0.0,
        "p95_basket_shift_mm": round(float(np.percentile(shifts, 95)), 2) if shifts else 0.0,
        "max_basket_tilt_deg": round(max(tilts), 2) if tilts else 0.0,
        "mean_duration_s": round(float(np.mean(durs)), 2) if durs else 0.0,
        "max_duration_s": round(float(np.max(durs)), 2) if durs else 0.0,
        "mean_max_pause_s": round(float(np.mean(pauses)), 2) if pauses else 0.0,
        "categories": dict(cats.most_common()),
        "by_rest_face": dict(sorted(by_face.items())),
        "by_sku": dict(sorted(by_sku.items())),
    }


def _print_summary(header: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    n = summary["count"]
    print(f"\n=== {header} ({n} episodes) ===")
    print(
        f"  Task success : {summary['task_success']}/{n} ({summary['task_success_rate'] * 100:.2f}%)"
    )
    print(
        f"  STRICT PASS  : {summary['strict_pass']}/{n} ({summary['strict_pass_rate'] * 100:.2f}%)"
    )
    print(
        f"  Planned      : {summary['planned']}/{n} ({summary['planned_rate'] * 100:.2f}%); task success among planned "
        f"{summary['task_success']}/{summary['planned']} ({summary['task_success_rate_of_planned'] * 100:.2f}%)"
    )
    print(
        f"  Hard checks  : upright={summary['basket_upright_rate'] * 100:.1f}%  "
        f"shift<=25mm={summary['basket_shift_ok_rate'] * 100:.1f}% (p95={summary['p95_basket_shift_mm']}mm, max={summary['max_basket_shift_mm']}mm)  "
        f"no_coll={summary['no_env_collision_rate'] * 100:.1f}%  "
        f"no_pause={summary['no_obvious_pause_rate'] * 100:.1f}%"
    )
    print(
        f"  Smoothness   : mean_dur={summary['mean_duration_s']}s (max={summary['max_duration_s']}s)  "
        f"mean_max_pause={summary['mean_max_pause_s']}s"
    )
    print(f"  Categories   : {summary['categories']}")
    print("  By rest face (strict / task / total):")
    for z, (st, tk, tot) in summary["by_rest_face"].items():
        print(
            f"    {z:12s}: {st:3d} / {tk:3d} / {tot:3d}  (strict {100.0 * st / max(1, tot):5.1f}%)"
        )
    print("  By SKU (strict / task / total):")
    for s, (st, tk, tot) in summary["by_sku"].items():
        print(
            f"    {s:20s}: {st:3d} / {tk:3d} / {tot:3d}  (strict {100.0 * st / max(1, tot):5.1f}%)"
        )
    fails = [r for r in records if not r["audit"]["strict_pass"]]
    if fails:
        print(f"  Sample failures ({min(12, len(fails))}/{len(fails)}):")
        for r in fails[:12]:
            a = r["audit"]
            reason = (r.get("failure") or {}).get("reason", "")
            extra = reason or (",".join(a["collision_events"]) if a["collision_events"] else "")
            print(
                f"    {r['episode_id']} [{a['category']}] {r['variant']} "
                f"shift={a['basket_max_shift_mm']}mm tilt={a['basket_max_tilt_deg']}deg "
                f"dur={a['expert_duration_s']}s pause={a['max_continuous_pause_s']}s {extra[:80]}"
            )


def cmd_physics(args) -> None:
    """L1 live Isaac Lab physics benchmark (single-attempt strict gate by default)."""
    from isaaclab.app import AppLauncher

    shard_idx, _, shard_cnt = args.shard.partition("/")
    shard_i, shard_n = int(shard_idx), int(shard_cnt)

    # Launch headless Isaac Sim without cameras (same as collect/run.py)
    _app = AppLauncher()
    try:
        from tools.collect.expert_eval.metrics import TrajectoryAuditor

        from r2s2r.collect.experts.context import load_entry
        from r2s2r.collect.pipeline.physics import build_env, rollout
        from r2s2r.collect.pipeline.robot import load_robot_info
        from r2s2r.tasks.registry import get_task

        cfg, all_specs, digest, seed = _resolve_specs(
            args.task, args.split, args.count, args.seed, args.only
        )
        expert_entry = args.expert or cfg.expert
        expert = load_entry(expert_entry)
        auditor = TrajectoryAuditor(load_robot_info())

        out_dir = _run_dir(args.task, args.split, args.tag)
        ep_dir = out_dir / "episodes"
        ep_dir.mkdir(parents=True, exist_ok=True)

        my_specs = [s for i, s in enumerate(all_specs) if i % shard_n == shard_i]
        if args.limit:
            my_specs = my_specs[: args.limit]

        groups: dict[tuple, list] = {}
        for spec in my_specs:
            groups.setdefault(cfg.scene_key(spec.variant), []).append(spec)

        done_records = []
        t_start = time.monotonic()
        for _key, specs in groups.items():
            env = build_env(get_task(args.task), specs[0].variant, "physics", cameras=False)
            try:
                for spec in specs:
                    rec_path = ep_dir / f"{spec.episode_id}.json"
                    if rec_path.is_file() and not args.overwrite:
                        done_records.append(json.loads(rec_path.read_text()))
                        continue
                    traj, res = rollout(env, spec, expert)
                    audit = auditor.audit(
                        traj, res, spec.variant, env.cfg.rigid_entities(), env.cfg.control_hz
                    )
                    record = {
                        "episode_id": spec.episode_id,
                        "seed": spec.seed,
                        "variant": spec.variant,
                        "expert": expert_entry,
                        "wall_s": round(res["wall_s"], 2),
                        "rows": res["rows"],
                        "failure": res["failure"],
                        "checks": res["checks"],
                        "layout": (res.get("randomization", {}).get("layout") or [{}])[0],
                        "physics_dr": res.get("randomization", {}).get("physics", {}),
                        "audit": audit,
                    }
                    tmp = rec_path.with_suffix(".tmp")
                    tmp.write_text(
                        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8"
                    )
                    tmp.replace(rec_path)
                    done_records.append(record)
                    mark = "PASS" if audit["strict_pass"] else f"FAIL[{audit['category']}]"
                    print(
                        f"[eval {shard_i}/{shard_n}] {spec.episode_id} {spec.variant['sku']} "
                        f"{(res.get('randomization', {}).get('layout') or [{}])[0].get('rest_face', '-')} -> {mark} "
                        f"dur={audit['expert_duration_s']}s shift={audit['basket_max_shift_mm']}mm "
                        f"pause={audit['max_continuous_pause_s']}s ({res['wall_s']:.1f}s)",
                        flush=True,
                    )
            finally:
                env.close()

        meta = {
            "tag": args.tag,
            "task": args.task,
            "split": args.split,
            "seed": seed,
            "total_planned": len(all_specs),
            "expert": expert_entry,
            "config_hash": digest,
        }
        (out_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        if shard_n == 1:
            summary = _aggregate_records(done_records)
            _print_summary(f"{args.tag} | {args.task} ({args.split})", summary, done_records)
            _write_ledger(out_dir, meta, summary)
        else:
            print(
                f"[eval {shard_i}/{shard_n}] shard done ({len(done_records)} eps in {time.monotonic() - t_start:.1f}s)",
                flush=True,
            )
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    # All results are on disk. Closing the Kit app occasionally hangs (about 1 process in 7), so exit directly.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _write_ledger(out_dir: Path, meta: dict[str, Any], summary: dict[str, Any]) -> None:
    (out_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, ensure_ascii=False, indent=2)
    )
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    entry = dict(timestamp=dt.datetime.now().isoformat(timespec="seconds"), **meta, **summary)
    with (EVAL_ROOT / "ledger.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def cmd_summarize(args) -> None:
    out_dir = _run_dir(args.task, args.split, args.tag)
    ep_dir = out_dir / "episodes"
    records = [json.loads(p.read_text()) for p in sorted(ep_dir.glob("ep_*.json"))]
    meta = (
        json.loads((out_dir / "meta.json").read_text())
        if (out_dir / "meta.json").is_file()
        else {"tag": args.tag, "task": args.task, "split": args.split}
    )
    summary = _aggregate_records(records)
    _print_summary(f"{args.tag} | {args.task} ({args.split})", summary, records)
    if args.record_ledger:
        _write_ledger(out_dir, meta, summary)


def cmd_diagnose(args) -> None:
    out_dir = _run_dir(args.task, args.split, args.tag)
    p = out_dir / "episodes" / f"{args.episode_id}.json"
    rec = json.loads(p.read_text())
    print(json.dumps(rec, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Expert CRN evaluation & forensic diagnostics")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("offline", "physics"):
        p = sub.add_parser(name)
        p.add_argument("--task", default="pick_place_basket_eval_object_ood")
        p.add_argument("--split", choices=SPLITS, default="dev")
        p.add_argument("--count", type=int, default=None)
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--only", nargs="*", default=[])
        p.add_argument("--expert", default=None)
        if name == "physics":
            p.add_argument("--tag", required=True)
            p.add_argument("--shard", default="0/1")
            p.add_argument("--limit", type=int, default=None)
            p.add_argument("--overwrite", action="store_true")

    ps = sub.add_parser("summarize")
    ps.add_argument("--task", default="pick_place_basket_eval_object_ood")
    ps.add_argument("--split", default="dev")
    ps.add_argument("--tag", required=True)
    ps.add_argument("--record-ledger", action="store_true")

    pd = sub.add_parser("diagnose")
    pd.add_argument("--task", default="pick_place_basket_eval_object_ood")
    pd.add_argument("--split", default="dev")
    pd.add_argument("--tag", required=True)
    pd.add_argument("episode_id")

    args = parser.parse_args()
    if args.cmd == "offline":
        cmd_offline(args)
    elif args.cmd == "physics":
        cmd_physics(args)
    elif args.cmd == "summarize":
        cmd_summarize(args)
    elif args.cmd == "diagnose":
        cmd_diagnose(args)


if __name__ == "__main__":
    main()
