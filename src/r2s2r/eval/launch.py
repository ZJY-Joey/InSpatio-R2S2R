"""`r2s2r eval launch`: evaluate one model on several local GPUs.

Per GPU: one policy server from the model config, then `per_gpu` shards (`r2s2r eval policy`)
connected to it. Shards = GPUs x per_gpu; layouts are dealt to the shards in turn. Shards and the
server share their GPU. When every shard has ended, the servers stop and summary.json and
report.md are written.

- Before any server starts, the control rates of the task (from the layout plan), the station
  model file and the training dataset are compared; every shard compares them again with the
  server's handshake.
- Shards are separate simulation processes run by the interpreter that runs launch (through
  tools/collect/isaac.sh, Isaac Lab's Python), with its environment and CUDA_VISIBLE_DEVICES set
  to their GPU's UUID.
- Interrupting (Ctrl-C, SIGTERM) stops every shard and server. Each finished episode has its
  result file, so the same command resumes the pending ones.
- A failing shard does not stop the others; the end lists failed shards with their logs.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from r2s2r.eval.model_cfg import load_model
from r2s2r.eval.server import PolicyServer, gpu_uuid

POLL_S = 60
SHARD_STOP_GRACE_S = 60

logger = logging.getLogger(__name__)


def _terminate(*_):
    raise KeyboardInterrupt


def _stop_shard(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=SHARD_STOP_GRACE_S)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):  # it may end before the kill
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        process.wait()


def precheck_rates(model, plan: dict, allow_mismatch: bool) -> dict:
    """Rates of the task (the plan records control_hz), the model file and the dataset, before
    any server starts; the shards check again with the server handshake."""
    from r2s2r.eval.policies import policy_class
    from r2s2r.eval.rates import check_rates, describe, rate_sources
    from r2s2r.eval.run import dataset_facts_of

    static = getattr(policy_class(model.policy), "static_rates", None)
    model_rates = static(**model.client) if static else {}
    facts = dataset_facts_of(model)
    record = check_rates(
        rate_sources(plan.get("control_hz"), model_rates, None, facts.get("fps")),
        allow_mismatch=allow_mismatch,
    )
    logger.info("[launch] %s", describe(record))
    return record


def launch(
    model_path: Path,
    layouts: Path,
    out: Path | None,
    gpus: list[int],
    per_gpu: int,
    base_port: int,
    count: int,
    videos: bool = False,
    first_draw: bool = False,
    allow_rate_mismatch: bool = False,
    kit_root: Path | None = None,
) -> int:
    from r2s2r.collect.pipeline.store import RunStore
    from r2s2r.eval.record import summary
    from r2s2r.eval.run import default_out

    model = load_model(model_path)
    if model.server is None:
        raise ValueError(
            f"{model_path} has no server settings; launch starts the policy servers. "
            "Use `r2s2r eval policy --port N` for a server that is already running"
        )
    model.check_resolved()
    if per_gpu < 1 or not gpus:
        raise ValueError("launch needs at least one GPU and --per-gpu >= 1")
    if len(set(gpus)) != len(gpus):
        raise ValueError(f"--gpus names a GPU more than once ({gpus}); one server runs per GPU")
    plan = RunStore(layouts).plan()
    precheck_rates(model, plan, allow_rate_mismatch)
    out = Path(out or default_out(plan["task"], model.name))
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    total = len(gpus) * per_gpu
    logger.info(
        "[launch] %s on %s: first %d %s, GPUs %s with %d shards each, results in %s",
        model.name,
        plan["task"],
        count,
        "planned episodes (first draw)" if first_draw else "solved layouts",
        gpus,
        per_gpu,
        out.name,
    )
    signal.signal(signal.SIGTERM, _terminate)
    servers: dict[int, PolicyServer] = {}
    children: list[tuple[int, int, subprocess.Popen, Path]] = []
    try:
        for index, gpu in enumerate(gpus):
            server = PolicyServer(model, gpu, base_port + index, logs / f"server_gpu{gpu}.log")
            server.start()
            servers[gpu] = server
        for server in servers.values():  # all GPUs load their weights at once, then wait in turn
            server.wait_ready()
        for index, gpu in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_uuid(gpu))
            for k in range(per_gpu):
                shard = index * per_gpu + k
                argv = [
                    sys.executable,
                    "-m",
                    "r2s2r.eval.run",
                    "policy",
                    "--model",
                    str(model_path),
                    "--layouts",
                    str(layouts),
                    "--out",
                    str(out),
                    "--count",
                    str(count),
                    "--shard",
                    f"{shard}/{total}",
                    "--port",
                    str(servers[gpu].port),
                ]
                if videos:
                    argv.append("--videos")
                if first_draw:
                    argv.append("--first-draw")
                if allow_rate_mismatch:
                    argv.append("--allow-rate-mismatch")
                if kit_root is not None:
                    argv += ["--kit-root", str(Path(kit_root) / f"shard_{shard}")]
                log = logs / f"eval_{shard}.log"
                with log.open("ab") as handle:
                    process = subprocess.Popen(
                        argv,
                        env=env,
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                children.append((shard, gpu, process, log))
        while any(process.poll() is None for _, _, process, _ in children):
            time.sleep(POLL_S)
            finished = len(list((out / "episodes").glob("*/eval_*.json")))
            running = sum(process.poll() is None for _, _, process, _ in children)
            logger.info(
                "[launch] %s: %d/%d episodes done, %d/%d shards running",
                time.strftime("%H:%M:%S"),
                finished,
                count,
                running,
                total,
            )
    except KeyboardInterrupt:
        logger.info(
            "[launch] interrupted: stopping every shard and server; the same command resumes the "
            "pending episodes"
        )
        raise
    finally:
        # Shards first, then servers (an exit stack runs its callbacks last in, first out); each
        # one is stopped even when stopping another raises
        with contextlib.ExitStack() as stops:
            for server in servers.values():
                stops.callback(server.stop)
            for _, _, process, _ in children:
                stops.callback(_stop_shard, process)
    failed = [(s, g, p.returncode, log) for s, g, p, log in children if p.returncode != 0]
    for shard, gpu, code, log in failed:
        logger.info(
            "[launch] shard %d (GPU %d) exited with code %s; see logs/%s",
            shard,
            gpu,
            code,
            log.name,
        )
    if not (out / "eval.json").is_file():
        logger.error("[launch] missing eval.json")
        return 1
    report = summary(out)
    logger.info("[launch] finished: %d/%d episodes", report["completed"], count)
    return 1 if failed or not report["complete"] or report["expected"] != count else 0
