"""Run the live acceptance probe (``r2s2r.collect.acceptance.probe``) in Isaac Sim's Python.

``run_acceptance`` starts a separate interpreter, headless, with this repository's ``src`` on
``PYTHONPATH`` and the asset root set to ``source`` (a consumer namespace whose assets were bound
by ``r2s2r.collect.acceptance.binding.bind_assets``), and keeps the whole process log. It refuses
to start while another process computes on the GPU: a shared machine may be serving a policy to a
real robot.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

SRC = Path(__file__).resolve().parents[3]  # the folder that holds the r2s2r package


def gpu_compute_processes() -> int | None:
    """How many processes compute on the GPU right now; None if that cannot be told."""
    query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=15, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return len(out.split())


def task_entry(task: type | str) -> str:
    """``module:Class`` of a task config class (or the entry itself), for the worker's argv."""
    if isinstance(task, str):
        return task
    return f"{task.__module__}:{task.__qualname__}"


def run_acceptance(python: Path, source: Path, run: Path, out: Path, task: type | str) -> dict:
    """Run the probe on the first episode of ``run`` and return its receipt (``out/probe.json``).

    ``python``: Isaac Sim's Python. ``source``: the asset root, which holds
    ``assets/asset_manifest.json``. ``task``: the run's task config class or its ``module:Class``
    entry, looked up in the task registry by the caller (layer 5); a caller that runs outside
    Isaac Sim's Python cannot import the class and passes the entry
    (``r2s2r.tasks.registry.task_entry``). Raises when the GPU is not verifiably idle, when
    ``out`` exists, when the process fails or when the probe does not pass.
    """
    if gpu_compute_processes() != 0:
        raise RuntimeError("a verified idle GPU is required before the acceptance probe")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), env.get("PYTHONPATH", "")]))
    env["R2S2R_ASSET_ROOT"] = str(source.resolve())
    env["HEADLESS"] = "1"
    # absolute(), not resolve(): the python of a virtual environment is a link to the base
    # interpreter, which runs without the environment's packages when started by its own path.
    args = [str(python.absolute()), "-m", __name__, str(run.resolve()), str(out.resolve())]
    args.append(task_entry(task))
    with out.with_suffix(".log").open("x") as log:
        subprocess.run(args, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    receipt = json.loads((out / "probe.json").read_text())
    if receipt["status"] != "PASS":
        raise ValueError(f"acceptance probe failed: {out}")
    return receipt


def main() -> None:
    """The worker: start Isaac Lab before importing any simulator-dependent module."""
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True)
    try:
        from r2s2r.collect.acceptance.probe import probe
        from r2s2r.collect.experts.context import load_entry

        run, out, entry = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
        result = probe(run, out, load_entry(entry))
        code = int(result["status"] != "PASS")
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stderr.flush()
    app.app.close(exit_code=code)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
