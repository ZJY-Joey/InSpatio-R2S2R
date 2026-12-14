"""Implementation of the `r2s2r code-policy` commands: the code-as-policy harness an agent drives."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from r2s2r.code_policy.asset_audit import audit_task_assets
from r2s2r.code_policy.contract import binding_path, validate_contract, write_binding
from r2s2r.code_policy.evaluate import (
    diagnose_episode,
    evaluate_policy,
    ledger_path,
    verify_ledger,
)
from r2s2r.code_policy.freeze import export_trial_deliverable, freeze_deliverable
from r2s2r.code_policy.real_worker import RealRobotWorker


def _assets_dir() -> Path:
    return Path(__file__).resolve().parent / "assets"


def _cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.target_dir).resolve()
    tmpl = _assets_dir() / "new_task"
    if not tmpl.is_dir():
        print(f"[ERROR] Template directory not found: {tmpl}", file=sys.stderr)
        return 2
    if target.exists() and any(target.iterdir()):
        print(f"[ERROR] Target directory is not empty: {target}", file=sys.stderr)
        return 2
    shutil.copytree(tmpl, target, dirs_exist_ok=True)
    if args.name:
        contract_file = target / "task_contract.yaml"
        txt = contract_file.read_text(encoding="utf-8").replace("my_sim2real_task", args.name)
        contract_file.write_text(txt, encoding="utf-8")
    print(f"[INIT] Created new task workspace at {target}")
    print(
        f"Next: edit {target / 'task_contract.yaml'} and run `r2s2r code-policy validate {target}`."
    )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    task_dir = Path(args.task_dir).resolve()
    contract, report = validate_contract(task_dir)
    for w in report.warnings:
        print(f"[WARN] {w}")
    if not report.valid:
        print("[VALIDATE FAILED]", file=sys.stderr)
        for e in report.errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    bp = binding_path(task_dir)
    if bp.is_file() and not args.rebind:
        existing = json.loads(bp.read_text(encoding="utf-8"))
        if (
            existing.get("contract_sha256") != report.contract_sha256
            or existing.get("backend_sha256") != report.backend_sha256
        ):
            print(
                "[VALIDATE FAILED] Contract or backend changed since binding.json! "
                "Pass `--rebind` only when intentionally updating user requirements.",
                file=sys.stderr,
            )
            return 1
        print(f"[VALIDATE OK] Existing binding verified: {bp}")
    else:
        bp = write_binding(report, contract)
        print(f"[VALIDATE OK] Contract bound to {bp}")
    print(f"  contract_sha256: {report.contract_sha256[:16]}...")
    print(f"  backend_sha256 : {report.backend_sha256[:16]}...")
    return 0


def _cmd_audit_assets(args: argparse.Namespace) -> int:
    res = audit_task_assets(Path(args.task_dir), check_mujoco_load=not args.skip_mujoco)
    print(f"Audited {res['stl_count']} STL mesh(es) in {res['task_dir']}:")
    for item in res["stl_results"]:
        tag = (
            "PASS(hollow)"
            if (item["passed"] and item["is_hollow"])
            else ("PASS" if item["passed"] else "FAIL")
        )
        print(
            f"  {item['name']:32s} tris={item['triangles']:6d} vol={item['signed_vol_cm3']:+9.2f}cm3 "
            f"outward={item['outward_frac'] * 100:5.1f}% topUp={item['top_up_frac'] * 100:5.1f}% [{tag}]"
        )
    mc = res["mujoco_check"]
    print(f"MuJoCo XML check: {'PASS' if mc['passed'] else 'FAIL'} ({mc['detail']})")
    if not res["passed"]:
        print(
            "[AUDIT FAILED] Fix inverted normals or MJCF load errors before policy iteration.",
            file=sys.stderr,
        )
        return 1
    print("[AUDIT PASSED] All assets are physically consistent for MuJoCo simulation.")
    return 0


def _print_scorecard_and_gate(scorecard: dict, sc_path: Path, gate_report) -> None:
    s = scorecard["summary"]
    print(f"\nRun ID   : {scorecard['run_id']}")
    print(
        f"Split    : {scorecard['split']} (workers={scorecard.get('workers', 1)}, wall={s.get('total_wall_s', 0.0):.1f}s)"
    )
    print(f"Scorecard: {sc_path}")
    print(
        f"Summary  : episodes={s['successes']}/{s['episodes']} ({s['episode_pass_rate'] * 100:.1f}%), "
        f"subgoals={s['subgoals_completed']}/{s['subgoals_total']} ({s['subgoal_rate'] * 100:.1f}%), "
        f"safety={s['safety_passed']}/{s['episodes']} ({s['safety_rate'] * 100:.1f}%), "
        f"p95_step={s['p95_step_ms']:.2f} ms, max_step={s.get('max_step_ms', 0.0):.1f} ms, "
        f"mean_ep={s.get('mean_episode_wall_s', 0.0):.2f}s"
    )
    print("\nPer-regime breakdown:")
    for regime, st in sorted(scorecard["by_regime"].items()):
        print(
            f"  - {regime:28s} {st['successes']:3d}/{st['episodes']:<3d} "
            f"({st['episode_pass_rate'] * 100:5.1f}%) safety={st['safety_rate'] * 100:5.1f}% "
            f"({st.get('mean_wall_s', 0.0):.2f}s/ep)"
        )
    top_viol = s.get("top_safety_violations", {})
    top_fail = s.get("top_failure_reasons", {})
    if top_viol:
        print("\nTop safety violations:", ", ".join(f"{k}={v}" for k, v in top_viol.items()))
    if top_fail:
        print("Top failure reasons  :", ", ".join(f"{k}={v}" for k, v in top_fail.items()))
    if float(s.get("mean_episode_wall_s", 0.0)) > 15.0:
        print(
            f"\n[PERF WARN] Slow episodes detected ({s['mean_episode_wall_s']:.1f}s/ep). "
            "Use LazyCameraMap on-demand rendering in backend.py and pass `--workers 4..8`!"
        )
    if float(s.get("max_step_ms", 0.0)) > 3000.0:
        print(
            f"[LATENCY SPIKE WARN] Worst single act() step took {s['max_step_ms'] / 1000.0:.2f}s! "
            "Eliminate brute-force IK grids inside act() to prevent real-hardware heartbeat timeouts."
        )
    if gate_report.passed:
        print(
            f"\n[GATE PASSED] split={gate_report.split} cleared all {len(gate_report.checks)} acceptance checks."
        )
    else:
        print(f"\n[GATE FAILED] split={gate_report.split}:", file=sys.stderr)
        for f in gate_report.failures:
            print(f"  - {f}", file=sys.stderr)


def _cmd_eval(args: argparse.Namespace) -> int:
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()] if args.regimes else None
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    scorecard, sc_path, gate_report = evaluate_policy(
        Path(args.task_dir),
        args.policy,
        split=args.split,
        stage=args.stage,
        regimes_filter=regimes,
        seeds_filter=seeds,
        max_episodes_per_regime=args.max_episodes,
        workers=args.workers,
        fail_fast=args.fail_fast,
        progress=not args.quiet,
        episode_timeout_s=args.episode_timeout,
    )
    _print_scorecard_and_gate(scorecard, sc_path, gate_report)
    return 0


def _cmd_diagnose(args: argparse.Namespace) -> int:
    report = diagnose_episode(
        Path(args.task_dir),
        args.policy,
        split=args.split,
        regime=args.regime,
        seed=args.seed,
        episode_timeout_s=args.episode_timeout,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if report["result"]["success"] else 1

    res = report["result"]
    status = "PASS" if res["success"] else "FAIL"
    print(
        f"[DIAGNOSE] {report['regime']} (split={report['split']}, seed={report['seed']}) -> {status} "
        f"sub={res['subgoals_completed']}/{res['subgoals_total']} "
        f"safe={'OK' if res['safety_passed'] else res['safety_violations']} "
        f"steps={res['steps']} wall={res['wall_time_s']:.2f}s"
    )
    if res.get("failure_reason"):
        print(f"  Failure reason : {res['failure_reason']}")
    if res.get("safety_violations"):
        print(f"  Violations     : {', '.join(res['safety_violations'])}")
    sl = report["slowest_step"]
    st = report["longest_stall"]
    print(
        f"  Timing         : mean={res['mean_step_ms']:.2f} ms, p95={res['p95_step_ms']:.2f} ms, "
        f"max={res['max_step_ms']:.1f} ms (step={sl['step']} phase={sl['phase']})"
    )
    print(
        f"  Longest stall  : {st['steps']} steps ({st['seconds']:.2f}s) starting at step={st['start_step']} phase={st['phase']}"
    )
    print(
        f"  End-of-episode : park_ok={report['final_park_ok']} (err_deg={report['final_park_err_deg']}), "
        f"grip_open_ok={report['final_grip_open_ok']}"
    )
    if report["gripper_summary"]:
        print(
            "  Gripper (mm)   :",
            ", ".join(
                f"{s}[init={g['initial_mm']} min={g['min_mm']} max={g['max_mm']} final={g['final_mm']}]"
                for s, g in sorted(report["gripper_summary"].items())
            ),
        )
    if report["timeline"]:
        print("  Phase timeline :")
        for seg in report["timeline"][:20]:
            arm_s = f" arm={seg['arm']}" if seg.get("arm") else ""
            note_s = f" note={seg['note']}" if seg.get("note") else ""
            print(
                f"    step {seg['start_step']:4d}..{seg['end_step']:<4d} ({seg['duration_steps']:4d} st) "
                f"phase={seg['phase']}{arm_s} grip={seg['grip_mm']}{note_s}"
            )
        if report["timeline_truncated"] or len(report["timeline"]) > 20:
            print("    ... (pass --json for full timeline)")
    if report["recommended_cards"]:
        print("  Matched Know-How Cards:")
        for rec in report["recommended_cards"]:
            print(f"    - cards/{rec['card']}  <- {rec['reason']}")
    return 0 if res["success"] else 1


def _cmd_gate(args: argparse.Namespace) -> int:
    scorecard, sc_path, gate_report = evaluate_policy(
        Path(args.task_dir),
        args.policy,
        split=args.split,
        workers=args.workers,
        progress=not args.quiet,
        episode_timeout_s=args.episode_timeout,
    )
    _print_scorecard_and_gate(scorecard, sc_path, gate_report)
    return 0 if gate_report.passed else 1


def _cmd_freeze(args: argparse.Namespace) -> int:
    sc = Path(args.scorecard) if args.scorecard else None
    out_dir, manifest = freeze_deliverable(
        Path(args.task_dir), Path(args.policy), scorecard_path=sc
    )
    print(f"[FROZEN] Immutable deployable bundle created: {out_dir}")
    print(f"  policy_sha256  : {manifest['policy_sha256'][:16]}...")
    print(f"  contract_sha256: {manifest['contract_sha256'][:16]}...")
    print(f"  Next step (read-only): python {out_dir / 'deploy_real.py'} --check-only")
    return 0


def _cmd_export_trial(args: argparse.Namespace) -> int:
    sc = Path(args.scorecard) if args.scorecard else None
    out_dir, manifest = export_trial_deliverable(
        Path(args.task_dir),
        Path(args.policy),
        scorecard_path=sc,
        stage=args.stage,
        allow_unsealed_trial=args.allow_unsealed_trial,
        vel_scale=args.vel_scale,
    )
    stage_note = f" (stage={manifest['stage']})" if manifest.get("stage") else ""
    print(
        f"[TRIAL EXPORTED — UNSEALED]{stage_note} Supervised hardware-trial bundle created: {out_dir}"
    )
    print(f"  policy_sha256  : {manifest['policy_sha256'][:16]}...")
    print(f"  tested_regimes : {', '.join(manifest['tested_regimes'])}")
    print(f"  vel_scale      : {manifest['default_vel_scale']:.2f}x (conservative trial speed cap)")
    print(f"  Next step (read-only): python {out_dir / 'deploy_real.py'} --check-only")
    return 0


def _cmd_ledger(args: argparse.Namespace) -> int:
    task_dir = Path(args.task_dir).resolve()
    ok, count, errs = verify_ledger(task_dir)
    if not ok:
        print("[LEDGER CORRUPTED]", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"[LEDGER OK] {count} hash-linked run(s) verified in {ledger_path(task_dir)}")
    if count > 0:
        lines = [
            ln
            for ln in ledger_path(task_dir).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        print(f"{'Run ID':36s} {'Split':7s} {'EpRate':8s} {'Safety':8s} {'p95ms':7s} {'Gate':6s}")
        print("-" * 78)
        for ln in lines[-20:]:
            rec = json.loads(ln)
            print(
                f"{rec['run_id'][:36]:36s} {rec['split']:7s} {rec['episode_pass_rate'] * 100:6.1f}% "
                f"{rec['safety_rate'] * 100:6.1f}% {rec['p95_step_ms']:6.2f} {'PASS' if rec['gate_passed'] else 'FAIL':>6s}"
            )
    return 0


def _cmd_cards(args: argparse.Namespace) -> int:
    cards_dir = _assets_dir() / "cards"
    query = (args.query or "").strip().lower()
    matches = []
    for fp in sorted(cards_dir.glob("*.md")):
        if fp.name == "INDEX.md":
            continue
        txt = fp.read_text(encoding="utf-8")
        if not query or query in fp.name.lower() or query in txt.lower():
            title = txt.splitlines()[0].lstrip("# ").strip()
            matches.append((fp.name, title, fp))
    if not matches:
        print(f"No know-how cards matched {query!r}.")
        return 1
    for name, title, fp in matches:
        print(f"  - {name:36s} {title}  ({fp})")
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    """Check the local Python and MuJoCo environment and what the harness ships."""
    assets = _assets_dir()
    print("r2s2r code-policy harness doctor\n")
    print(f"Python  : {sys.version.split()[0]} ({sys.executable})")
    for pkg in ("numpy", "scipy", "yaml", "mujoco"):
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK]   {pkg:10s} {ver}")
        except ImportError:
            tag = "[WARN]" if pkg == "mujoco" else "[MISS]"
            print(f'  {tag} {pkg:10s} not installed (install via `pip install -e ".[mujoco]"`)')
    cards_dir = assets / "cards"
    n_cards = len([p for p in cards_dir.glob("*.md") if p.name != "INDEX.md"])
    transports = sorted(
        p.stem
        for p in (Path(__file__).resolve().parent / "transports").glob("*.py")
        if not p.name.startswith("_")
    )
    print(f"\nAssets  : {n_cards} know-how cards · task template at {assets / 'new_task'}")
    print(f"Hardware: transports={transports} (r2s2r.code_policy.transports)")
    return 0


def _cmd_deploy(args: argparse.Namespace) -> int:
    worker = RealRobotWorker(Path(args.deliverable_dir), transport_override=args.transport)
    if args.check_only:
        return worker.run_check_only()
    if args.home:
        return worker.run_home(vel_scale=args.vel_scale, open_gripper_first=not args.keep_gripper)
    return worker.run_execute(
        max_steps=args.max_steps, vel_scale=args.vel_scale, chunk_steps=args.chunk_steps
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="r2s2r code-policy",
        description="InSpatio Sim2Real Policy Station — task contract, sealed MuJoCo eval, and frozen handoff CLI.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Scaffold a new standardized task directory.")
    p_init.add_argument("target_dir", help="Path to create the new task directory.")
    p_init.add_argument("--name", default=None, help="Optional project name.")
    p_init.set_defaults(func=_cmd_init)

    p_val = sub.add_parser(
        "validate", help="Validate task_contract.yaml and create/verify SHA-256 binding.json."
    )
    p_val.add_argument("task_dir", help="Path to task directory containing task_contract.yaml.")
    p_val.add_argument(
        "--rebind",
        action="store_true",
        help="Re-bind SHA-256 after intentional requirement change.",
    )
    p_val.set_defaults(func=_cmd_validate)

    p_aud = sub.add_parser(
        "audit-assets", help="Audit STL outward normals and MuJoCo XML loadability."
    )
    p_aud.add_argument("task_dir", help="Path to task directory.")
    p_aud.add_argument("--skip-mujoco", action="store_true", help="Skip MuJoCo XML loading test.")
    p_aud.set_defaults(func=_cmd_audit_assets)

    p_ev = sub.add_parser(
        "eval", help="Evaluate a policy on dev (or sealed) regimes and log to campaign ledger."
    )
    p_ev.add_argument("task_dir", help="Path to task directory.")
    p_ev.add_argument(
        "--policy", required=True, help="Policy path (`policies/my_policy.py[:ClassName]`)."
    )
    p_ev.add_argument(
        "--split", choices=["dev", "sealed"], default="dev", help="Evaluation split (default: dev)."
    )
    p_ev.add_argument(
        "--stage",
        default=None,
        help="Optional named stage under `evaluation.stages` (e.g. `stage1`).",
    )
    p_ev.add_argument("--regimes", default=None, help="Comma-separated subset of regimes to run.")
    p_ev.add_argument(
        "--seeds", default=None, help="Comma-separated seed IDs for rapid single-case debugging."
    )
    p_ev.add_argument(
        "--max-episodes", type=int, default=None, help="Optional cap on episodes per regime."
    )
    p_ev.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes using spawn (e.g. 4 or 8).",
    )
    p_ev.add_argument(
        "--episode-timeout",
        type=float,
        default=None,
        help="Optional per-episode wall-time limit in seconds.",
    )
    p_ev.add_argument(
        "--fail-fast", action="store_true", help="Stop immediately on first failed episode."
    )
    p_ev.add_argument(
        "--quiet", action="store_true", help="Suppress live per-episode progress lines."
    )
    p_ev.set_defaults(func=_cmd_eval)

    p_diag = sub.add_parser(
        "diagnose",
        help="Run a single deterministic episode and print phase timeline, stall/gripper/homing forensic trace, and matched cards.",
    )
    p_diag.add_argument("task_dir", help="Path to task directory.")
    p_diag.add_argument(
        "--policy", required=True, help="Policy path (`policies/my_policy.py[:ClassName]`)."
    )
    p_diag.add_argument(
        "--split",
        choices=["dev", "sealed"],
        default="dev",
        help="Split to diagnose (default: dev).",
    )
    p_diag.add_argument(
        "--regime",
        default=None,
        help="Optional regime name (auto-inferred from --seed if omitted).",
    )
    p_diag.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed ID (defaults to first seed of regime).",
    )
    p_diag.add_argument(
        "--episode-timeout",
        type=float,
        default=120.0,
        help="Per-episode wall-time limit in seconds.",
    )
    p_diag.add_argument(
        "--json", action="store_true", help="Emit full structured JSON diagnostic report."
    )
    p_diag.set_defaults(func=_cmd_diagnose)

    p_gate = sub.add_parser(
        "gate", help="Run hard acceptance gate (returns exit code 0 iff all thresholds pass)."
    )
    p_gate.add_argument("task_dir", help="Path to task directory.")
    p_gate.add_argument("--policy", required=True, help="Policy path.")
    p_gate.add_argument(
        "--split",
        choices=["dev", "sealed"],
        default="sealed",
        help="Split to gate (default: sealed).",
    )
    p_gate.add_argument(
        "--workers", type=int, default=1, help="Parallel worker processes (default: 1)."
    )
    p_gate.add_argument(
        "--episode-timeout",
        type=float,
        default=None,
        help="Optional per-episode wall-time limit in seconds.",
    )
    p_gate.add_argument(
        "--quiet", action="store_true", help="Suppress live per-episode progress lines."
    )
    p_gate.set_defaults(func=_cmd_gate)

    p_frz = sub.add_parser(
        "freeze", help="Freeze a sealed-gate-passing policy into deliverables/<run_id>/."
    )
    p_frz.add_argument("task_dir", help="Path to task directory.")
    p_frz.add_argument("--policy", required=True, help="Policy path.")
    p_frz.add_argument(
        "--scorecard", default=None, help="Optional explicit sealed scorecard JSON path."
    )
    p_frz.set_defaults(func=_cmd_freeze)

    p_trl = sub.add_parser(
        "export-trial",
        help="Export a supervised UNSEALED intermediate hardware-trial bundle into trials/<run_id>_trial/ (requires 100%% dev safety).",
    )
    p_trl.add_argument("task_dir", help="Path to task directory.")
    p_trl.add_argument("--policy", required=True, help="Policy path.")
    p_trl.add_argument(
        "--stage",
        default=None,
        help="Optional named stage under `evaluation.stages` (e.g. `stage1`) to qualify before exporting.",
    )
    p_trl.add_argument(
        "--allow-unsealed-trial",
        action="store_true",
        help="Explicit human operator opt-in to export an unsealed intermediate trial package.",
    )
    p_trl.add_argument(
        "--scorecard",
        default=None,
        help="Optional explicit dev scorecard JSON path (must have safety_rate=1.0).",
    )
    p_trl.add_argument(
        "--vel-scale",
        type=float,
        default=0.75,
        help="Conservative velocity cap multiplier in (0.05, 1.0] for hardware trial (default: 0.75).",
    )
    p_trl.set_defaults(func=_cmd_export_trial)

    p_led = sub.add_parser(
        "ledger", help="Inspect and verify SHA-256 chain integrity of campaign_ledger.jsonl."
    )
    p_led.add_argument("task_dir", help="Path to task directory.")
    p_led.set_defaults(func=_cmd_ledger)

    p_cards = sub.add_parser("cards", help="Search Sim2Real know-how experience cards.")
    p_cards.add_argument("query", nargs="?", default="", help="Optional keyword filter.")
    p_cards.set_defaults(func=_cmd_cards)

    p_doc = sub.add_parser(
        "doctor",
        help="Check local environment, bundled skills/rules, adapters, and cross-CLI readiness.",
    )
    p_doc.set_defaults(func=_cmd_doctor)

    p_dep = sub.add_parser(
        "deploy",
        help="Run a frozen/trial bundle on hardware (`--check-only`, `--home`, or `--execute`).",
    )
    p_dep.add_argument(
        "deliverable_dir",
        help="Path to deliverables/<run_id>/ or trials/<run_id>_trial/ directory.",
    )
    dm = p_dep.add_mutually_exclusive_group(required=True)
    dm.add_argument(
        "--check-only", action="store_true", help="Read-only Day-0 commissioning check."
    )
    dm.add_argument(
        "--home",
        action="store_true",
        help="Open grippers safely first and smoothly return arms to rest.",
    )
    dm.add_argument(
        "--execute",
        action="store_true",
        help="Live execution with safety envelope & 100 Hz chunking.",
    )
    p_dep.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional max control steps (defaults to contract evaluation.max_episode_steps).",
    )
    p_dep.add_argument(
        "--vel-scale",
        type=float,
        default=None,
        help="Optional velocity cap multiplier in (0.05, 1.0] (trials default to 0.75).",
    )
    p_dep.add_argument(
        "--chunk-steps",
        type=int,
        default=None,
        help="Optional max trajectory chunk length (1 disables chunking; default auto-detects transport capability).",
    )
    p_dep.add_argument(
        "--keep-gripper",
        action="store_true",
        help="Used with --home: keep current gripper opening instead of opening safely first.",
    )
    p_dep.add_argument(
        "--transport", default=None, help="Optional override `file.py:TransportClass`."
    )
    p_dep.set_defaults(func=_cmd_deploy)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, PermissionError, FileExistsError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
