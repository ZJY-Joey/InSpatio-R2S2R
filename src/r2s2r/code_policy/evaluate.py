"""Deterministic evaluation station, AST zero-privilege auditor, parallel runner, and hash-linked ledger."""

from __future__ import annotations

import ast
import atexit
import hashlib
import importlib.util
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from r2s2r.code_policy.contract import (
    resolve_stage_config,
    sha256_canonical_json,
    sha256_file,
    verify_binding,
)
from r2s2r.code_policy.gate import GateReport, evaluate_gate
from r2s2r.policies.code_policy.interfaces import EpisodeResult, PolicyBase, TaskBackend

FORBIDDEN_PRIVILEGED_ATTRS = frozenset(
    {
        "qpos_gt",
        "gt_poses",
        "privileged_state",
        "hidden_judge",
        "scene_mjdata",
    }
)

# Per-process worker cache for spawn-safe parallel evaluation
_WORKER_STATE: dict[str, Any] = {}


def audit_policy_source(policy_file: Path) -> list[str]:
    """Static AST hygiene scan to detect obvious privileged-state leakage inside policy source."""
    warnings: list[str] = []
    if not policy_file.is_file():
        return warnings
    tree = ast.parse(policy_file.read_text(encoding="utf-8"), filename=str(policy_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "backend" in node.module.split("."):
            warnings.append(
                f"Line {node.lineno}: policy imports backend module '{node.module}' directly"
            )
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_PRIVILEGED_ATTRS:
            warnings.append(
                f"Line {node.lineno}: suspicious privileged attribute access '.{node.attr}'"
            )
    return warnings


def _load_module_from_file(path: Path, module_name: str):
    path = path.resolve()
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Python module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def resolve_policy_file(policy_spec: str | Path, task_dir: Path) -> tuple[Path, str]:
    spec_str = str(policy_spec)
    if ":" in spec_str and not Path(spec_str).exists():
        file_part, symbol = spec_str.rsplit(":", 1)
    else:
        file_part, symbol = spec_str, ""
    p = Path(file_part)
    if not p.is_absolute():
        cand = (task_dir.resolve() / p).resolve()
        p = cand if cand.exists() else p.resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Policy file not found: {p}")
    return p, symbol


def load_backend(task_dir: Path, contract: dict[str, Any]) -> TaskBackend:
    """Instantiate the task's `TaskBackend` from `evaluation.backend` (`file.py:ClassName`)."""
    spec = str(contract["evaluation"]["backend"]).strip()
    if ":" not in spec:
        raise ValueError(
            f"evaluation.backend must use 'path/to/backend.py:ClassName', got: {spec!r}"
        )
    file_part, cls_name = spec.split(":", 1)
    file_path = Path(file_part)
    if not file_path.is_absolute():
        file_path = (task_dir.resolve() / file_path).resolve()
    mod = _load_module_from_file(
        file_path, f"s2r_backend_{hashlib.md5(str(file_path).encode()).hexdigest()[:10]}"
    )
    cls = getattr(mod, cls_name)
    return cls(task_dir=task_dir.resolve(), contract=contract)


def load_policy(
    policy_spec: str | Path, task_dir: Path, task_info: dict[str, Any]
) -> tuple[PolicyBase, Path]:
    """Load a `PolicyBase` from `path/to/policy.py[:ClassOrFactory]`."""
    p, symbol = resolve_policy_file(policy_spec, task_dir)
    mod = _load_module_from_file(p, f"s2r_policy_{hashlib.md5(str(p).encode()).hexdigest()[:10]}")
    if symbol:
        target = getattr(mod, symbol)
        return target(task_info), p

    if hasattr(mod, "build_policy"):
        return mod.build_policy(task_info), p

    candidates = [
        obj
        for obj in vars(mod).values()
        if isinstance(obj, type) and issubclass(obj, PolicyBase) and obj is not PolicyBase
    ]
    if len(candidates) == 1:
        return candidates[0](task_info), p
    raise ValueError(
        f"Ambiguous or missing PolicyBase in {p}. Provide `build_policy(task_info)` or pass `file.py:ClassName`."
    )


def ledger_path(task_dir: Path) -> Path:
    return task_dir.resolve() / "runs" / "campaign_ledger.jsonl"


def append_ledger_entry(task_dir: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Append an immutable SHA-256 hash-linked entry to `runs/campaign_ledger.jsonl`."""
    lp = ledger_path(task_dir)
    lp.parent.mkdir(parents=True, exist_ok=True)
    prev_hash = "GENESIS"
    if lp.is_file():
        lines = [ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            prev_hash = json.loads(lines[-1])["entry_hash"]
    record = dict(entry)
    record["prev_hash"] = prev_hash
    record["entry_hash"] = sha256_canonical_json(record)
    with lp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def verify_ledger(task_dir: Path) -> tuple[bool, int, list[str]]:
    """Verify hash-chain integrity of `runs/campaign_ledger.jsonl`."""
    lp = ledger_path(task_dir)
    if not lp.is_file():
        return True, 0, []
    errors: list[str] = []
    expected_prev = "GENESIS"
    lines = [ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for idx, ln in enumerate(lines, start=1):
        rec = json.loads(ln)
        stored_hash = rec.pop("entry_hash", "")
        if rec.get("prev_hash") != expected_prev:
            errors.append(f"Row {idx}: prev_hash mismatch (broken chain)")
        recomputed = sha256_canonical_json(rec)
        if stored_hash != recomputed:
            errors.append(f"Row {idx}: entry_hash mismatch (tampered record)")
        expected_prev = stored_hash
    return len(errors) == 0, len(lines), errors


def _run_single_episode(
    backend: TaskBackend,
    policy: PolicyBase,
    task_info: dict[str, Any],
    *,
    regime: str,
    split: str,
    seed: int,
    max_steps: int,
    episode_timeout_s: float | None = None,
    slow_act_warn_s: float = 3.0,
    progress: bool = False,
) -> tuple[EpisodeResult, list[float]]:
    # reset() takes no split argument. Stateful backends select the appropriate
    # scene catalog via list_regimes, including inside spawned workers.
    backend.list_regimes(split)
    obs = backend.reset(regime, int(seed))
    policy.reset(task_info)
    ep_t0 = time.perf_counter()
    step_latencies_ms: list[float] = []
    steps = 0
    terminated = False
    timed_out = False
    slow_warns_emitted = 0

    while steps < max_steps and not terminated:
        t0 = time.perf_counter()
        action = policy.act(obs)
        act_ms = (time.perf_counter() - t0) * 1000.0
        step_latencies_ms.append(act_ms)
        if (
            progress
            and slow_act_warn_s > 0.0
            and act_ms >= slow_act_warn_s * 1000.0
            and slow_warns_emitted < 3
        ):
            slow_warns_emitted += 1
            print(
                f"  [SLOW ACT WARN] {regime} seed={seed} step={steps} act() took {act_ms / 1000.0:.2f}s "
                "(real-hardware heartbeat risk; avoid brute-force IK grids inside act())",
                flush=True,
            )
        obs, terminated = backend.step(action)
        steps += 1
        if action.done:
            break
        if episode_timeout_s is not None and (time.perf_counter() - ep_t0) >= episode_timeout_s:
            timed_out = True
            break

    ep_wall = time.perf_counter() - ep_t0
    res = backend.grade()
    res.regime = regime
    res.split = split
    res.seed = int(seed)
    res.steps = steps
    res.wall_time_s = ep_wall
    res.mean_step_ms = float(np.mean(step_latencies_ms)) if step_latencies_ms else 0.0
    res.p95_step_ms = float(np.percentile(step_latencies_ms, 95)) if step_latencies_ms else 0.0
    res.max_step_ms = float(np.max(step_latencies_ms)) if step_latencies_ms else 0.0
    if timed_out:
        res.success = False
        res.safety_passed = False
        if "episode_timeout" not in res.safety_violations:
            res.safety_violations.append("episode_timeout")
        tag = f"episode_timeout>{episode_timeout_s:.1f}s"
        res.failure_reason = f"{res.failure_reason}, {tag}" if res.failure_reason else tag
    return res, step_latencies_ms


def _worker_cleanup() -> None:
    pol = _WORKER_STATE.get("policy")
    be = _WORKER_STATE.get("backend")
    if pol is not None:
        try:
            pol.close()
        except Exception:
            pass
    if be is not None:
        try:
            be.close()
        except Exception:
            pass
    _WORKER_STATE.clear()


def _worker_init(task_dir_str: str, policy_spec: str, contract: dict[str, Any]) -> None:
    # Prevent BLAS/OpenMP thread oversubscription across spawned MuJoCo worker processes
    for env_key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(env_key, "1")
    td = Path(task_dir_str)
    backend = load_backend(td, contract)
    task_info = backend.task_info()
    policy, _ = load_policy(policy_spec, td, task_info)
    _WORKER_STATE["backend"] = backend
    _WORKER_STATE["policy"] = policy
    _WORKER_STATE["task_info"] = task_info
    atexit.register(_worker_cleanup)


def _worker_exec_job(
    job: tuple[int, str, str, int, int, float | None, bool],
) -> tuple[int, EpisodeResult, list[float]]:
    idx, regime, split, seed, max_steps, episode_timeout_s, progress = job
    res, lats = _run_single_episode(
        _WORKER_STATE["backend"],
        _WORKER_STATE["policy"],
        _WORKER_STATE["task_info"],
        regime=regime,
        split=split,
        seed=seed,
        max_steps=max_steps,
        episode_timeout_s=episode_timeout_s,
        progress=progress,
    )
    return idx, res, lats


def _format_progress_line(done_cnt: int, total_cnt: int, res: EpisodeResult) -> str:
    tag = "PASS" if res.success else "FAIL"
    safe_s = "OK" if res.safety_passed else f"VIOL({','.join(res.safety_violations[:2])})"
    extra = f" | {res.failure_reason[:70]}" if (not res.success and res.failure_reason) else ""
    return (
        f"  [{done_cnt:2d}/{total_cnt:<2d}] {res.regime:24s} seed={res.seed:<5d} "
        f"{tag:4s} sub={res.subgoals_completed}/{res.subgoals_total} safe={safe_s} "
        f"steps={res.steps:<4d} ({res.wall_time_s:.2f}s){extra}"
    )


def evaluate_policy(
    task_dir: Path,
    policy_spec: str | Path,
    *,
    split: str = "dev",
    stage: str | None = None,
    regimes_filter: list[str] | None = None,
    seeds_filter: list[int] | None = None,
    max_episodes_per_regime: int | None = None,
    workers: int = 1,
    fail_fast: bool = False,
    progress: bool = False,
    episode_timeout_s: float | None = None,
    strict_zero_privilege: bool = True,
) -> tuple[dict[str, Any], Path, GateReport]:
    """Run deterministic CRN evaluation across `dev` or `sealed` regimes (serial or spawn-parallel) and log to ledger."""
    task_dir = task_dir.resolve()
    if split not in ("dev", "sealed"):
        raise ValueError("split must be 'dev' or 'sealed'")
    if stage and split == "sealed":
        raise ValueError(
            "`--stage` cannot be used with `--split sealed` (sealed gate always enforces all sealed regimes)."
        )
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if episode_timeout_s is not None and episode_timeout_s <= 0.0:
        raise ValueError("episode_timeout_s must be > 0")

    contract, binding, _ = verify_binding(task_dir)
    policy_file, _ = resolve_policy_file(policy_spec, task_dir)
    ast_warnings = audit_policy_source(policy_file)
    if strict_zero_privilege and ast_warnings:
        raise PermissionError(
            "Zero-privilege policy AST audit failed:\n  - " + "\n  - ".join(ast_warnings)
        )

    split_key = "dev_regimes" if split == "dev" else "sealed_regimes"
    regime_map: dict[str, list[int]] = {
        str(k): [int(s) for s in v] for k, v in contract["evaluation"][split_key].items()
    }
    if stage:
        st_cfg = resolve_stage_config(contract, stage)
        stage_regs = st_cfg["regimes"]
        regime_map = {r: regime_map[r] for r in stage_regs if r in regime_map}
    if regimes_filter:
        unknown = [r for r in regimes_filter if r not in regime_map]
        if unknown:
            raise ValueError(
                f"Unknown regime(s) for split={split}: {unknown}. Available: {sorted(regime_map)}"
            )
        regime_map = {r: regime_map[r] for r in regimes_filter}

    seed_set = {int(s) for s in seeds_filter} if seeds_filter else None
    max_steps = int(contract["evaluation"].get("max_episode_steps", 600))

    jobs: list[tuple[int, str, str, int, int, float | None, bool]] = []
    for regime, seeds in regime_map.items():
        filtered = [s for s in seeds if (seed_set is None or s in seed_set)]
        if max_episodes_per_regime is not None:
            filtered = filtered[:max_episodes_per_regime]
        for seed in filtered:
            jobs.append(
                (len(jobs), regime, split, int(seed), max_steps, episode_timeout_s, progress)
            )

    if not jobs:
        raise ValueError(
            f"No episodes matched filters (split={split}, regimes={regimes_filter}, seeds={seeds_filter})."
        )

    use_workers = min(int(workers), len(jobs))
    ncpu = os.cpu_count() or 2
    if progress and use_workers > max(1, ncpu // 2):
        print(
            f"  [INFO] workers={use_workers} exceeds half of {ncpu} CPU cores; "
            "avoid running multiple concurrent --workers eval pools.",
            flush=True,
        )
    ordered_results: dict[int, EpisodeResult] = {}
    all_step_ms: list[float] = []
    eval_t0 = time.perf_counter()

    if use_workers == 1:
        backend = load_backend(task_dir, contract)
        task_info = backend.task_info()
        policy, _ = load_policy(policy_spec, task_dir, task_info)
        try:
            for done_i, (idx, regime, sp, seed, m_steps, ep_to, prog) in enumerate(jobs, start=1):
                res, lats = _run_single_episode(
                    backend,
                    policy,
                    task_info,
                    regime=regime,
                    split=sp,
                    seed=seed,
                    max_steps=m_steps,
                    episode_timeout_s=ep_to,
                    progress=prog,
                )
                ordered_results[idx] = res
                all_step_ms.extend(lats)
                if progress:
                    print(_format_progress_line(done_i, len(jobs), res), flush=True)
                if fail_fast and not res.success:
                    break
        finally:
            policy.close()
            backend.close()
    else:
        ctx = multiprocessing.get_context("spawn")
        done_i = 0
        # Inject single-thread BLAS/OpenMP vars into parent env BEFORE spawn launches child processes
        # so child workers inherit them prior to importing numpy / libopenblas!
        blas_keys = (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
        prev_env = {k: os.environ.get(k) for k in blas_keys}
        for k in blas_keys:
            os.environ.setdefault(k, "1")
        try:
            with ProcessPoolExecutor(
                max_workers=use_workers,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(str(task_dir), str(policy_spec), contract),
            ) as ex:
                fut_map = {ex.submit(_worker_exec_job, job): job for job in jobs}
                for fut in as_completed(fut_map):
                    idx, res, lats = fut.result()
                    ordered_results[idx] = res
                    all_step_ms.extend(lats)
                    done_i += 1
                    if progress:
                        print(_format_progress_line(done_i, len(jobs), res), flush=True)
                    if fail_fast and not res.success:
                        for pending in fut_map:
                            pending.cancel()
                        break
        finally:
            for k, old_v in prev_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v

    total_wall_s = time.perf_counter() - eval_t0
    records = [ordered_results[i] for i in sorted(ordered_results)]

    # Aggregate statistics & top failure diagnostics
    n_eps = len(records)
    n_succ = sum(1 for r in records if r.success)
    n_safe = sum(1 for r in records if r.safety_passed)
    tot_sub = sum(r.subgoals_total for r in records)
    ok_sub = sum(r.subgoals_completed for r in records)

    by_regime: dict[str, Any] = {}
    for regime in regime_map:
        r_recs = [r for r in records if r.regime == regime]
        if not r_recs:
            continue
        r_succ = sum(1 for r in r_recs if r.success)
        r_safe = sum(1 for r in r_recs if r.safety_passed)
        by_regime[regime] = {
            "episodes": len(r_recs),
            "successes": r_succ,
            "episode_pass_rate": round(r_succ / len(r_recs), 4),
            "safety_rate": round(r_safe / len(r_recs), 4),
            "subgoals_completed": sum(r.subgoals_completed for r in r_recs),
            "subgoals_total": sum(r.subgoals_total for r in r_recs),
            "mean_wall_s": round(float(np.mean([r.wall_time_s for r in r_recs])), 3),
        }

    metric_buckets: dict[str, list[float]] = {}
    reason_counts: Counter[str] = Counter()
    violation_counts: Counter[str] = Counter()
    for r in records:
        for k, v in r.metrics.items():
            metric_buckets.setdefault(k, []).append(float(v))
        if not r.success and r.failure_reason:
            for part in r.failure_reason.split(","):
                tok = part.strip()
                if tok:
                    reason_counts[tok] += 1
        for v in r.safety_violations:
            violation_counts[str(v)] += 1
    mean_metrics = {k: round(float(np.mean(vs)), 4) for k, vs in metric_buckets.items() if vs}
    mean_ep_wall = float(np.mean([r.wall_time_s for r in records])) if records else 0.0

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{split}_{policy_file.stem}"
    scorecard: dict[str, Any] = {
        "schema_version": "sim2real_station_scorecard_v1",
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_name": contract["project"].get("name", task_dir.name),
        "split": split,
        "stage": stage,
        "workers": use_workers,
        "contract_sha256": binding["contract_sha256"],
        "backend_sha256": binding["backend_sha256"],
        "policy_file": str(policy_file.relative_to(task_dir))
        if policy_file.is_relative_to(task_dir)
        else str(policy_file),
        "policy_sha256": sha256_file(policy_file),
        "ast_warnings": ast_warnings,
        "summary": {
            "episodes": n_eps,
            "successes": n_succ,
            "episode_pass_rate": round(n_succ / max(1, n_eps), 4),
            "subgoals_completed": ok_sub,
            "subgoals_total": tot_sub,
            "subgoal_rate": round(ok_sub / max(1, tot_sub), 4),
            "safety_passed": n_safe,
            "safety_rate": round(n_safe / max(1, n_eps), 4),
            "mean_step_ms": round(float(np.mean(all_step_ms)), 4) if all_step_ms else 0.0,
            "p95_step_ms": round(float(np.percentile(all_step_ms, 95)), 4) if all_step_ms else 0.0,
            "max_step_ms": round(float(np.max(all_step_ms)), 4) if all_step_ms else 0.0,
            "mean_episode_wall_s": round(mean_ep_wall, 3),
            "total_wall_s": round(total_wall_s, 3),
            "mean_metrics": mean_metrics,
            "top_failure_reasons": dict(reason_counts.most_common(8)),
            "top_safety_violations": dict(violation_counts.most_common(8)),
        },
        "by_regime": by_regime,
        "records": [r.to_dict() for r in records],
    }

    gate_report = evaluate_gate(
        contract, scorecard, require_sealed=(split == "sealed"), stage=stage
    )
    scorecard["gate"] = gate_report.to_dict()

    sc_dir = task_dir / "runs" / "scorecards"
    sc_dir.mkdir(parents=True, exist_ok=True)
    sc_path = sc_dir / f"{run_id}.json"
    sc_path.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")

    append_ledger_entry(
        task_dir,
        {
            "run_id": run_id,
            "timestamp_utc": scorecard["created_at_utc"],
            "split": split,
            "stage": stage,
            "workers": use_workers,
            "contract_sha256": scorecard["contract_sha256"],
            "policy_file": scorecard["policy_file"],
            "policy_sha256": scorecard["policy_sha256"],
            "episodes": n_eps,
            "episode_pass_rate": scorecard["summary"]["episode_pass_rate"],
            "subgoal_rate": scorecard["summary"]["subgoal_rate"],
            "safety_rate": scorecard["summary"]["safety_rate"],
            "p95_step_ms": scorecard["summary"]["p95_step_ms"],
            "mean_episode_wall_s": scorecard["summary"]["mean_episode_wall_s"],
            "gate_passed": gate_report.passed,
            "scorecard_relpath": str(sc_path.relative_to(task_dir)),
            "scorecard_sha256": sha256_file(sc_path),
        },
    )

    return scorecard, sc_path, gate_report


def _recommend_cards_from_diagnosis(
    *,
    result: EpisodeResult,
    longest_stall_phase: str | None,
    longest_stall_steps: int,
    final_grip_open_ok: bool,
    final_park_ok: bool,
    control_hz: float,
) -> list[dict[str, str]]:
    """Map observed episode symptoms deterministically to Sim2Real Know-How Experience Cards."""
    recs: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(card: str, why: str) -> None:
        if card not in seen:
            seen.add(card)
            recs.append({"card": card, "reason": why})

    text_blob = (
        f"{result.failure_reason} {' '.join(result.safety_violations)} "
        f"{' '.join(result.logs[-10:])} {longest_stall_phase or ''}"
    ).lower()

    if longest_stall_steps >= max(40, int(round(1.5 * control_hz))):
        if "bin" in str(longest_stall_phase or "").lower():
            _add(
                "bin_interior_bleed_3d_wall_guard_and_wait_bin.md",
                f"Stalled {longest_stall_steps} steps in phase={longest_stall_phase!r} (likely wait_bin occlusion/jitter).",
            )
        elif any(k in str(longest_stall_phase or "").lower() for k in ("close", "release", "open")):
            _add(
                "physical_gripper_encoder_close_release_wait.md",
                f"Stalled {longest_stall_steps} steps in gripper phase={longest_stall_phase!r}.",
            )
        else:
            _add(
                "real_servo_droop_arrived_and_phantom_chunk.md",
                f"Stalled {longest_stall_steps} steps in phase={longest_stall_phase!r} (check arrived() droop tolerance & timeout).",
            )

    if not final_grip_open_ok:
        _add(
            "physical_gripper_encoder_close_release_wait.md",
            "End-of-episode gripper(s) did not reopen to safe park opening.",
        )
    if not final_park_ok and result.steps > 5:
        _add(
            "real_servo_droop_arrived_and_phantom_chunk.md",
            "End-of-episode arm joints did not converge back to park_rest_q_deg / startup_q_deg.",
        )
    if result.max_step_ms > 2000.0:
        _add(
            "obb_no_scrape_grasp.md",
            f"max_step_ms={result.max_step_ms:.1f} ms (>2s latency spike; filter grasp candidates geometrically before IK).",
        )
    if any(
        k in text_blob
        for k in ("straddle", "rim", "crowded", "stack", "bin_tip", "bin_pose", "wall")
    ):
        _add(
            "bin_interior_bleed_3d_wall_guard_and_wait_bin.md",
            "Container wall/rim/straddle or bin excursion detected.",
        )
        _add(
            "crowded_bin_2d_slot_height.md",
            "Check live 2D interior slot & height-aware transit/release.",
        )
    if any(
        k in text_blob for k in ("flat", "glossy", "snickers", "sausage", "missed", "single_pad")
    ):
        _add(
            "flat_glossy_rgb_depth.md",
            "Ultra-flat / glossy perception or low-Z grasp issue detected.",
        )
    if any(k in text_blob for k in ("bin_grasp", "empty_table", "false_grasp")):
        _add("empty_table_bin_grasp_lock.md", "Empty-table container false-grasp detected.")
    if any(k in text_blob for k in ("drop", "slip", "shift", "moving_bin", "dynamic")):
        _add(
            "dynamic_disturbance_preopen_gate.md",
            "Dynamic container shift or mid-air drop detected.",
        )
    if result.subgoals_completed > 0 and result.subgoals_completed < result.subgoals_total:
        _add(
            "multi_item_retiring_occlusion_and_j5_tilt.md",
            f"Only {result.subgoals_completed}/{result.subgoals_total} subgoals finished (check retiring-arm empty_views & wrist-limit tilt).",
        )
    if any(k in text_blob for k in ("behind", "lying", "wrist", "j5", "j6", "ik")):
        _add("lying_long_behind_bin_45deg.md", "Reach/wrist orientation failure detected.")
    return recs


def diagnose_episode(
    task_dir: Path,
    policy_spec: str | Path,
    *,
    split: str = "dev",
    regime: str | None = None,
    seed: int | None = None,
    episode_timeout_s: float | None = 120.0,
    strict_zero_privilege: bool = True,
) -> dict[str, Any]:
    """Run a single deterministic episode with structured forensic phase/gripper/homing trace.

    Designed for BOTH text-only and multimodal AI agents so they can pinpoint exact phase stalls,
    gripper timing failures, homing gaps, latency spikes, and matching Experience Cards in seconds
    without writing ad-hoc throwaway debug scripts.
    """
    task_dir = task_dir.resolve()
    if split not in ("dev", "sealed"):
        raise ValueError("split must be 'dev' or 'sealed'")

    contract, _, _ = verify_binding(task_dir)
    policy_file, _ = resolve_policy_file(policy_spec, task_dir)
    ast_warnings = audit_policy_source(policy_file)
    if strict_zero_privilege and ast_warnings:
        raise PermissionError(
            "Zero-privilege policy AST audit failed:\n  - " + "\n  - ".join(ast_warnings)
        )

    split_key = "dev_regimes" if split == "dev" else "sealed_regimes"
    regime_map: dict[str, list[int]] = {
        str(k): [int(s) for s in v] for k, v in contract["evaluation"][split_key].items()
    }

    target_regime = regime
    target_seed = int(seed) if seed is not None else None
    if target_regime is None:
        if target_seed is not None:
            for r_name, r_seeds in regime_map.items():
                if target_seed in r_seeds:
                    target_regime = r_name
                    break
            if target_regime is None:
                raise ValueError(
                    f"Seed {target_seed} not found in split={split} regimes: {sorted(regime_map)}"
                )
        else:
            target_regime = next(iter(regime_map))
            target_seed = int(regime_map[target_regime][0])
    else:
        if target_regime not in regime_map:
            raise ValueError(
                f"Unknown regime {target_regime!r} for split={split}. Available: {sorted(regime_map)}"
            )
        if target_seed is None:
            target_seed = int(regime_map[target_regime][0])

    control_hz = float(contract["policy_io"]["control_hz"])
    max_steps = int(contract["evaluation"].get("max_episode_steps", 600))
    park_q = np.radians(np.asarray(contract["robot"]["park_rest_q_deg"], dtype=np.float64))
    startup_q = np.radians(
        np.asarray(
            contract["robot"].get("startup_q_deg", contract["robot"]["park_rest_q_deg"]),
            dtype=np.float64,
        )
    )
    grip_cfg = contract["robot"].get("gripper") or {}
    grip_max_m = float(grip_cfg.get("max_opening_m", 0.0))

    backend = load_backend(task_dir, contract)
    task_info = backend.task_info()
    policy, _ = load_policy(policy_spec, task_dir, task_info)

    timeline: list[dict[str, Any]] = []
    phase_steps: Counter[str] = Counter()
    grip_stats: dict[str, dict[str, float]] = {}
    step_lat_ms: list[float] = []
    slowest_step: dict[str, Any] = {"step": -1, "ms": 0.0, "phase": None}
    longest_stall_steps = 0
    longest_stall_phase: str | None = None
    longest_stall_start = 0
    cur_stall_steps = 0
    cur_stall_phase: str | None = None
    cur_stall_start = 0

    try:
        backend.list_regimes(split)
        obs = backend.reset(target_regime, int(target_seed))
        policy.reset(task_info)
        for s, g in obs.gripper_pos.items():
            g_mm = float(g) * 1000.0
            grip_stats[s] = {
                "initial_mm": round(g_mm, 1),
                "min_mm": round(g_mm, 1),
                "max_mm": round(g_mm, 1),
                "final_mm": round(g_mm, 1),
            }

        ep_t0 = time.perf_counter()
        steps = 0
        terminated = False
        timed_out = False
        last_phase: str | None = None
        last_arm: str | None = None

        while steps < max_steps and not terminated:
            t0 = time.perf_counter()
            action = policy.act(obs)
            act_ms = (time.perf_counter() - t0) * 1000.0
            step_lat_ms.append(act_ms)

            phase = str(
                action.metadata.get("phase")
                or action.metadata.get("stage")
                or ("hold" if action.hold else "active")
            )
            arm = str(action.metadata.get("arm") or action.metadata.get("active_arm") or "")
            note = str(action.metadata.get("status") or action.metadata.get("note") or "")
            phase_steps[phase] += 1

            if act_ms > slowest_step["ms"]:
                slowest_step = {
                    "step": steps,
                    "ms": round(act_ms, 2),
                    "phase": phase,
                    "arm": arm or None,
                }

            if phase != last_phase or arm != last_arm:
                if timeline:
                    timeline[-1]["end_step"] = steps - 1
                    timeline[-1]["duration_steps"] = steps - int(timeline[-1]["start_step"])
                timeline.append(
                    {
                        "start_step": steps,
                        "end_step": steps,
                        "duration_steps": 1,
                        "phase": phase,
                        "arm": arm or None,
                        "grip_mm": {
                            s: round(float(g) * 1000.0, 1)
                            for s, g in sorted(obs.gripper_pos.items())
                        },
                        "note": note[:80] if note else None,
                    }
                )
                last_phase = phase
                last_arm = arm

            max_vel = max(
                (float(np.max(np.abs(v))) for v in obs.q_vel.values() if len(v) > 0), default=0.0
            )
            if max_vel < 0.015 and phase == cur_stall_phase:
                cur_stall_steps += 1
            elif max_vel < 0.015:
                cur_stall_phase = phase
                cur_stall_start = steps
                cur_stall_steps = 1
            else:
                cur_stall_steps = 0
                cur_stall_phase = None

            if cur_stall_steps > longest_stall_steps:
                longest_stall_steps = cur_stall_steps
                longest_stall_phase = cur_stall_phase
                longest_stall_start = cur_stall_start

            obs, terminated = backend.step(action)
            steps += 1

            for s, g in obs.gripper_pos.items():
                g_mm = float(g) * 1000.0
                st = grip_stats.setdefault(
                    s,
                    {
                        "initial_mm": round(g_mm, 1),
                        "min_mm": round(g_mm, 1),
                        "max_mm": round(g_mm, 1),
                        "final_mm": round(g_mm, 1),
                    },
                )
                st["min_mm"] = round(min(st["min_mm"], g_mm), 1)
                st["max_mm"] = round(max(st["max_mm"], g_mm), 1)
                st["final_mm"] = round(g_mm, 1)

            if action.done:
                break
            if episode_timeout_s is not None and (time.perf_counter() - ep_t0) >= episode_timeout_s:
                timed_out = True
                break

        if timeline:
            timeline[-1]["end_step"] = max(int(timeline[-1]["start_step"]), steps - 1)
            timeline[-1]["duration_steps"] = steps - int(timeline[-1]["start_step"])

        ep_wall = time.perf_counter() - ep_t0
        res = backend.grade()
        res.regime = target_regime
        res.split = split
        res.seed = int(target_seed)
        res.steps = steps
        res.wall_time_s = ep_wall
        res.mean_step_ms = float(np.mean(step_lat_ms)) if step_lat_ms else 0.0
        res.p95_step_ms = float(np.percentile(step_lat_ms, 95)) if step_lat_ms else 0.0
        res.max_step_ms = float(np.max(step_lat_ms)) if step_lat_ms else 0.0
        if timed_out:
            res.success = False
            res.safety_passed = False
            if "episode_timeout" not in res.safety_violations:
                res.safety_violations.append("episode_timeout")
            tag = f"episode_timeout>{episode_timeout_s:.1f}s"
            res.failure_reason = f"{res.failure_reason}, {tag}" if res.failure_reason else tag

        final_park_err_deg: dict[str, float] = {}
        for s, q in sorted(obs.q_pos.items()):
            q_arr = np.asarray(q, dtype=np.float64)
            if len(q_arr) == len(park_q):
                err_park = float(np.max(np.abs(np.degrees(q_arr - park_q))))
                err_start = float(np.max(np.abs(np.degrees(q_arr - startup_q))))
                final_park_err_deg[s] = round(min(err_park, err_start), 2)
        final_park_ok = (
            all(err <= 6.0 for err in final_park_err_deg.values()) if final_park_err_deg else True
        )

        final_grip_open_ok = True
        if grip_max_m > 0.0 and obs.gripper_pos:
            open_floor_mm = max(0.0, grip_max_m * 1000.0 * 0.85)
            final_grip_open_ok = all(
                float(g) * 1000.0 >= open_floor_mm for g in obs.gripper_pos.values()
            )

        recs = _recommend_cards_from_diagnosis(
            result=res,
            longest_stall_phase=longest_stall_phase,
            longest_stall_steps=longest_stall_steps,
            final_grip_open_ok=final_grip_open_ok,
            final_park_ok=final_park_ok,
            control_hz=control_hz,
        )

        return {
            "regime": target_regime,
            "split": split,
            "seed": int(target_seed),
            "policy_file": str(policy_file),
            "result": res.to_dict(),
            "phase_steps": dict(phase_steps.most_common()),
            "timeline": timeline[:40],
            "timeline_truncated": len(timeline) > 40,
            "longest_stall": {
                "phase": longest_stall_phase,
                "start_step": longest_stall_start,
                "steps": longest_stall_steps,
                "seconds": round(longest_stall_steps / max(1.0, control_hz), 2),
            },
            "slowest_step": slowest_step,
            "gripper_summary": grip_stats,
            "final_park_err_deg": final_park_err_deg,
            "final_park_ok": final_park_ok,
            "final_grip_open_ok": final_grip_open_ok,
            "recommended_cards": recs,
        }
    finally:
        policy.close()
        backend.close()
