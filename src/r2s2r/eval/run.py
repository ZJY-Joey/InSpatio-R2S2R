"""Closed-loop policy evaluation in the collection simulation (`r2s2r eval launch|policy|summary`).

The evaluation reuses the collection task as it is: scene, assets, layouts, physics and visual
randomization are those the task collects data with. The expert is replaced by the policy, and the
success check by the task's evaluation check (the task config's method eval_success(); the success
check when the task has none). Three settings (src/r2s2r/eval/README.md):
- in distribution: the task the training data came from, e.g. pick_place_basket_train;
- environment OOD: pick_place_basket_train_appearance_ood (table and basket textures, walls and
  lights the collection never shows);
- object OOD: pick_place_basket_eval_object_ood (ten held-out products with Rich DR).

Two inputs decide what is evaluated, without code changes:
- the evaluation set: a layout folder, i.e. a collection run after `plan` and `physics`;
- the model: a model config (r2s2r.eval.model_cfg; templates in src/r2s2r/eval/configs/).

For Object OOD, give each seed its own layouts and each (seed, model) pair its own output
folder. See the Object OOD section of src/r2s2r/eval/README.md for the three-seed recipe,
including layout preparation and the alternative for an existing policy server.

    root=runs/eval/object_ood/2026
    tools/collect/isaac.sh -m r2s2r.cli eval launch --model "$MODEL_JSON" \\
        --layouts "$root/layouts" --out "$root/starvla_pi05_20hz" --count 100 --first-draw --gpus 0 --per-gpu 1

When both visual modes are enabled, evaluation splits the selected layouts evenly between
clean and random before assigning episodes to shards. The reset uses the
render stage's config: appearance, camera and imaging randomization are applied as in the render
stage (rollout(stage="render")), so the policy sees the images the dataset holds. Before the first
episode the control rates of the task, the station model file, the server handshake and the
training dataset are compared (r2s2r.eval.rates); --allow-rate-mismatch evaluates anyway and
records it.

Result folder (default runs/eval/<task>/<model name>):
├── eval.json                    task, input fingerprints, deployment, rate check, code
├── summary.json                 success rates (written by launch, or by summary)
├── report.md                    experiment record, one table per experiment
├── logs/                        output of the policy servers and shards started by launch
└── episodes/<id>/
    ├── eval_<clean|random>.json result: success, failure reason, checks, rows, randomization
    ├── eval_<clean|random>.npz  measured joints and sent actions of every row
    └── videos/                  with --videos: the three camera videos, replayed as the render
                                 stage does (r2s2r.collect.pipeline.render.replay_videos)
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
import traceback
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from r2s2r.eval import identity

EVAL_ROOT = Path("runs/eval")

logger = logging.getLogger("r2s2r.eval")


def setup_logging() -> None:
    """Progress goes to stdout through the r2s2r.eval logger, flushed per line, whatever the
    simulation app does with the root logger."""
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def parse_shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    shard = int(index), int(count)
    if not 0 <= shard[0] < shard[1]:
        raise argparse.ArgumentTypeError(f"a shard is i/n with 0 <= i < n, got {text}")
    return shard


def default_out(task: str, model_name: str) -> Path:
    return EVAL_ROOT / task / model_name


def git_state(folder: Path | None = None) -> dict:
    """The commit of the code (this checkout by default), and whether the working tree has
    uncommitted changes."""
    import subprocess

    folder = folder or Path(__file__).resolve().parent

    def git(*args):
        try:
            result = subprocess.run(
                ["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=30
            )
        except subprocess.TimeoutExpired:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    status = git("status", "--porcelain")
    return {
        "code_commit": git("rev-parse", "HEAD") or "",
        "code_dirty": bool(status) if status is not None else None,
    }


def feasible_specs(layouts: Path, count: int, first_draw: bool = False) -> list:
    """The first `count` specs of a layout folder that the expert solved: (spec, layout record).
    Each spec takes the retry index of the expert's successful attempt, and the rest face that
    attempt drew (as the render stage does). With first_draw, the first `count` specs whether the
    expert solved them or not, each at the layout of its first attempt: for products the expert
    was not built for, its retries would keep only the layouts it can do. A spec without a physics
    result stops the selection: passing over it would choose another set than a run after the
    physics stage has finished."""
    from r2s2r.collect.experts.context import EpisodeSpec
    from r2s2r.collect.pipeline.store import RunStore

    store = RunStore(layouts)
    chosen = []
    for spec in store.specs():
        physics = store.result(spec.episode_id, "physics")
        if physics is None:
            raise RuntimeError(
                f"{spec.episode_id} in {layouts} has no physics result; finish the physics stage "
                "before evaluating"
            )
        if not (first_draw or physics["success"]):
            continue
        layout = physics["attempts"][0 if first_draw else -1]["randomization"]["layout"]
        solved = EpisodeSpec(**physics["spec"])
        if first_draw:
            solved = replace(solved, attempt=0)
        if layout and "rest_face" in layout[0]:
            solved = replace(
                solved, variant={**solved.variant, "rest_face": layout[0]["rest_face"]}
            )
        chosen.append((solved, layout))
        if len(chosen) == count:
            break
    if len(chosen) < count:
        found = "planned" if first_draw else "the expert solved"
        raise RuntimeError(
            f"{layouts} has {len(chosen)} layouts {found}, fewer than {count}; plan more episodes"
        )
    return chosen


def balance_visual_modes(chosen: list, plan: dict) -> list:
    """Split each seed evenly without changing the selected layouts or single-mode plans."""
    modes = plan["only"].get("visual_mode", plan["config"]["variation"]["visual_mode"])
    if set(modes) != {"clean", "random"}:
        return chosen

    by_mode = {"clean": [], "random": []}
    for index, (spec, _) in enumerate(chosen):
        by_mode[spec.variant["visual_mode"]].append(index)
    clean, random = by_mode["clean"], by_mode["random"]
    excess = abs(len(clean) - len(random)) // 2
    if not excess:
        return chosen

    # Keep as many planned modes as possible. Every shard uses the same seed and episode IDs.
    candidates, target = (random, "clean") if len(random) > len(clean) else (clean, "random")

    def rank(index: int) -> bytes:
        key = f"{plan['seed']}/{chosen[index][0].episode_id}"
        return hashlib.sha256(key.encode()).digest()

    balanced = chosen.copy()
    for index in sorted(candidates, key=rank)[:excess]:
        spec, layout = chosen[index]
        balanced[index] = (replace(spec, variant={**spec.variant, "visual_mode": target}), layout)
    return balanced


def assert_same_evaluation(folder: Path, before: dict, record: dict) -> None:
    """Reject a change in any of the inputs that defined the original run."""
    if identity.evaluation_id(before) != identity.evaluation_id(record):
        raise RuntimeError(
            f"{folder.name} holds another evaluation or a legacy record. Use a new --out "
            "when changing layouts, model, dataset, server or evaluation settings."
        )


def bind_evaluation(folder: Path, record: dict, shards: int) -> set[str]:
    """Serialize the first writer across shards, then check completed results before skipping."""
    import fcntl

    from r2s2r.collect.pipeline.store import read_json, write_json

    path = folder / "eval.json"
    record["evaluation_id"] = identity.evaluation_id(record)
    with (folder / ".eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            before = read_json(path)
            assert_same_evaluation(folder, before, record)
            if before.get("evaluation_id") != record["evaluation_id"]:
                raise RuntimeError("Inconsistent eval.json. Use a new --out")
        elif any((folder / "episodes").glob("*/eval_*.json")):
            raise RuntimeError("Results exist without eval.json. Use a new --out")
        if (path.exists() or shards > 1) and not record["handshake"].get("weights_sha256"):
            raise RuntimeError(
                "Resume and parallel shards require a weights_sha256 handshake. "
                "Update the policy server or use one shard with a new --out."
            )
        if not path.exists():
            write_json(path, record)
    return identity.validate_results(record, identity.read_results(folder))


def dataset_facts_of(model) -> dict:
    """Facts of the model's training dataset, or {} when the model config names none."""
    from r2s2r.eval.record import dataset_facts

    dataset = model.data.get("dataset")
    return dataset_facts(dataset, model.data.get("only")) if dataset else {}


def run_policy(args) -> None:
    """Evaluate one shard: every pending episode of the shard, with the policy closed-loop."""
    from r2s2r.collect.experts.adapters import reactive
    from r2s2r.collect.pipeline.physics import build_env, reset_episode, rollout
    from r2s2r.collect.pipeline.plan import assert_same_config
    from r2s2r.collect.pipeline.render import replay_videos
    from r2s2r.collect.pipeline.store import RunStore, write_json, write_npz
    from r2s2r.eval.model_cfg import load_model
    from r2s2r.eval.policies import make_policy
    from r2s2r.eval.policies.r2s2r_client import station_config_path
    from r2s2r.eval.rates import check_rates, describe, rate_sources
    from r2s2r.tasks.registry import get_task

    model = load_model(args.model)
    model.check_resolved(server=False)
    if args.port is None:
        raise ValueError("pass --port of the running policy server")
    plan = RunStore(args.layouts).plan()
    task = plan["task"]
    task_cls = get_task(task)
    # The task config (asset manifest included) must equal the one the layouts were planned with,
    # or the expert's scenes cannot be reproduced.
    assert_same_config(plan, task_cls)
    task_cfg = task_cls()
    out = RunStore(args.out or default_out(task, model.name))
    chosen = feasible_specs(args.layouts, args.count, args.first_draw)
    chosen = balance_visual_modes(chosen, plan)
    modes = dict(Counter(spec.variant["visual_mode"] for spec, _ in chosen))
    facts = dataset_facts_of(model)
    policy = make_policy(model.policy, **model.client, host=args.host, port=args.port)
    rate_check = check_rates(
        rate_sources(task_cfg.control_hz, policy.config_rates, policy.handshake, facts.get("fps")),
        allow_mismatch=args.allow_rate_mismatch,
    )
    logger.info("[eval] %s", describe(rate_check))
    out.root.mkdir(parents=True, exist_ok=True)
    record = {
        "task": task,
        **identity.selection(args.layouts, plan["seed"], chosen),
        "layouts_config_hash": plan["config_hash"],
        "count": args.count,
        "modes": modes,
        "model": model.record(),
        **git_state(),
    }
    eval_success = getattr(task_cfg, "eval_success", None)  # the task's evaluation check, if any
    judge = task_cfg.success if eval_success is None else eval_success()
    success = judge.func
    eval_set = {
        "success": f"{success.__module__}.{success.__name__}",
        "max_episode_s": task_cfg.max_episode_s,
    }
    if args.first_draw:
        eval_set["layouts"] = "first draw of every planned episode, solved by the expert or not"
    deployment = policy.deployment()
    station = deployment.get("client", {}).get("config")
    record.update(
        handshake=identity.server_identity(policy.handshake),
        rate_check=rate_check,
        data_facts={k: v for k, v in facts.items() if k != "instructions"},
        data_facts_sha256=identity.digest(facts),
        deployment={
            "control_hz": task_cfg.control_hz,
            "execute_steps": deployment.get("execute_steps"),
            "station_sha256": hashlib.sha256(station_config_path(station).read_bytes()).hexdigest()
            if station
            else None,
        },
        eval_set=eval_set,
    )
    index, total = args.shard
    completed = bind_evaluation(out.root, record, total)
    todo = [
        (spec, layout)
        for position, (spec, layout) in enumerate(chosen)
        if position % total == index and spec.episode_id not in completed
    ]
    todo = todo[: args.limit] if args.limit is not None else todo
    if not todo:
        logger.info("[eval] no pending episode in this shard")
        return
    groups: dict[tuple, list] = defaultdict(list)
    for item in todo:
        groups[task_cfg.scene_key(item[0].variant)].append(item)
    expert = reactive(policy)
    done = Counter()
    for items in groups.values():
        # Every policy reads the cameras, so the environment is built with them.
        env = build_env(task_cls, items[0][0].variant, "physics", cameras=True)
        if eval_success is not None:  # the task's evaluation check, if it has its own
            env.cfg.success = env.cfg.eval_success()
        try:
            for spec, layout in items:
                mode = spec.variant["visual_mode"]
                stage = f"eval_{mode}"
                with out.claim(spec.episode_id, stage) as folder:
                    if folder is None:
                        continue
                    # Another worker may have finished between the initial scan and the claim.
                    existing = out.result(spec.episode_id, stage)
                    if existing is not None:
                        if identity.validate_results(record, [existing]) != {spec.episode_id}:
                            raise ValueError("Existing result does not match the claimed episode")
                        continue
                    trajectory, result = rollout(env, spec, expert, stage="render")
                    if policy.fatal is not None:
                        raise RuntimeError(
                            f"{spec.episode_id}: the policy client failed ({policy.fatal}); "
                            "this is not a policy failure, so the episode is left pending"
                        ) from policy.fatal
                    if env.dr_report["layout"] != layout:  # the render stage's check
                        raise RuntimeError(
                            f"{spec.episode_id}: the reproduced layout differs from the expert's; "
                            "the task config or code may have changed"
                        )
                    if args.videos:  # replayed as the render stage does, after a render reset
                        reset_episode(env, spec, "render")
                        replay_videos(
                            env,
                            trajectory["replay_joint_pos"],
                            trajectory["replay_object_pose"],
                            len(trajectory["action"]),
                            folder / "videos",
                        )
                    write_npz(
                        folder / f"{stage}.npz",
                        qpos=trajectory["qpos"],
                        action=trajectory["action"],
                    )
                    write_json(
                        folder / f"{stage}.json",
                        {
                            **result,
                            "spec": identity.episode_spec(spec),
                            "mode": mode,
                            "evaluation_id": record["evaluation_id"],
                        },
                    )
                done[mode, result["success"]] += 1
                reason = ""
                if not result["success"]:
                    reason = (
                        f" reason: {(result['failure'] or {}).get('reason') or result['checks']}"
                    )
                logger.info(
                    "[eval] %s %s %s -> %s (%d rows)%s",
                    spec.episode_id,
                    spec.variant.get("sku", ""),
                    mode,
                    "success" if result["success"] else "failure",
                    result["rows"],
                    reason,
                )
        finally:
            env.close()
    logger.info(
        "[eval] done: %s",
        ", ".join(
            f"{mode} {done[mode, True]}/{done[mode, True] + done[mode, False]}" for mode in modes
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="r2s2r eval",
        description="closed-loop policy evaluation in the collection simulation (Isaac Lab)",
        epilog=(
            "launch and policy start Isaac Sim: run them in Isaac Lab's Python through "
            "tools/collect/isaac.sh. Model config templates: src/r2s2r/eval/configs/."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub) -> None:
        sub.add_argument(
            "--model",
            type=Path,
            required=True,
            help="model config (JSON); templates in src/r2s2r/eval/configs/",
        )
        sub.add_argument(
            "--layouts",
            type=Path,
            required=True,
            help="layout folder: a collection run after plan and physics",
        )
        sub.add_argument(
            "--out", type=Path, help=f"result folder; default {EVAL_ROOT}/<task>/<model name>"
        )
        sub.add_argument(
            "--count",
            type=int,
            default=200,
            help="number of layouts to evaluate, split evenly when both visual modes are enabled",
        )
        sub.add_argument(
            "--first-draw",
            action="store_true",
            help=(
                "evaluate the first N planned episodes at the layout of their first attempt, "
                "whether the expert solved them or not (object OOD)"
            ),
        )
        sub.add_argument(
            "--videos",
            action="store_true",
            help="also replay every episode as the render stage does and write three camera videos",
        )
        sub.add_argument(
            "--allow-rate-mismatch",
            action="store_true",
            help=(
                "evaluate even when the task, model file, server and dataset control rates "
                "disagree (an ablation); the rate check is recorded in eval.json and report.md"
            ),
        )
        sub.add_argument(
            "--kit-root",
            type=Path,
            help="give the simulation app its own Kit caches, configuration and logs (no spaces)",
        )

    sub = commands.add_parser(
        "policy", help="evaluate one shard against a policy server that is already running"
    )
    common(sub)
    sub.add_argument("--host", default="127.0.0.1")
    sub.add_argument("--port", type=int, help="port of the policy server")
    sub.add_argument("--shard", type=parse_shard, default=(0, 1), metavar="i/n")
    sub.add_argument("--limit", type=int, help="evaluate at most this many episodes")

    sub = commands.add_parser(
        "launch",
        help="evaluate on local GPUs: one policy server and --per-gpu shards per GPU, then summarize",
    )
    common(sub)
    sub.add_argument("--gpus", required=True, help="nvidia-smi indices, comma separated, e.g. 0,1")
    sub.add_argument(
        "--per-gpu", type=int, default=3, help="shards per GPU (they share it with its server)"
    )
    sub.add_argument(
        "--port", type=int, default=18000, help="server port of the first GPU, +1 per further GPU"
    )

    sub = commands.add_parser(
        "summary", help="summarize an evaluation folder (summary.json, report.md)"
    )
    sub.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    if args.command == "summary":
        from r2s2r.eval.record import summary

        summary(args.out)
        return 0
    if args.command == "launch":
        from r2s2r.eval.launch import launch

        return launch(
            args.model,
            args.layouts,
            args.out,
            [int(gpu) for gpu in args.gpus.split(",")],
            args.per_gpu,
            args.port,
            args.count,
            videos=args.videos,
            first_draw=args.first_draw,
            allow_rate_mismatch=args.allow_rate_mismatch,
            kit_root=args.kit_root,
        )
    # The simulation app starts first; modules that use the simulator are imported after it.
    from isaaclab.app import AppLauncher

    launch_args = (
        {"kit_args": f"--portable-root {args.kit_root.resolve()}"} if args.kit_root else {}
    )
    app = AppLauncher(enable_cameras=True, **launch_args)
    try:
        run_policy(args)
    except BaseException:
        # Closing the simulation app ends the process before the exception is printed, so print
        # it first and exit with a non-zero status.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
