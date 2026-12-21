"""Run one job in Isaac Sim's Python, headless, under a watchdog.

A job is a small JSON file: ``{"task": <name>, "arguments": {...}}``. Paths in it are relative to
the job file's folder, where the worker runs, so a prepared job can be carried to the machine
that has Isaac Sim. ``run`` starts the worker (``<isaac python> -m
r2s2r.real2sim.qc.isaac_process <job>``) in its own process group and watches it: no GUI, a
limit on the time until Isaac Sim is up and on the whole run, one retry after a timeout, and no
start at all while another process computes on the GPU (a shared machine may be serving a policy
to a real robot). Isaac Sim is the user's own installation; nothing of it is bundled.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path

READY, DONE, FAILED = "ISAAC READY", "JOB DONE", "JOB FAILED"


class IsaacJobError(OSError):
    """An Isaac job was not started, failed or timed out."""


TASKS = {
    "static_preview": "r2s2r.real2sim.qc.static_projection:render",
    "reconstruction_engineer": "r2s2r.real2sim.qc.reconstruction_engineering:engineer",
    "reconstruction_local": "r2s2r.real2sim.qc.reconstruction_motion:local",
    "reconstruction_impact": "r2s2r.real2sim.qc.reconstruction_motion:impact",
    "reconstruction_appearance": "r2s2r.real2sim.qc.reconstruction_appearance:appearance",
    "probe": "r2s2r.real2sim.qc.isaac_process:probe",
    "robot": "r2s2r.real2sim.importers.robot_description:import_urdf",
    "object_box": "r2s2r.real2sim.assembly.primitives:author_box",
    "object_usd": "r2s2r.real2sim.importers.object_asset:inspect_usd",
    "station": "r2s2r.real2sim.assembly.station_layer:author",
    "export_collect": "r2s2r.real2sim.assembly.collect_export:author_export",
    "bundle_inspection": "r2s2r.real2sim.qc.collect_bundle:inspect_bundle",
    "photo_assets": "r2s2r.real2sim.assembly.photo_assets:author",
    "photo_atlas": "r2s2r.real2sim.assembly.photo_atlas:bake",
    "product_render": "r2s2r.real2sim.qc.product_render:render",
    "contact_surface": "r2s2r.real2sim.qc.contact_surface:review",
    "photo_inspection": "r2s2r.real2sim.qc.photo_inspection:inspect_scene",
    "compose": "r2s2r.real2sim.assembly.world:compose",
    "replay": "r2s2r.real2sim.qc.replay:run",
    "render": "r2s2r.real2sim.qc.compare:render",
}
NEEDS_APP = {
    "static_preview",
    "reconstruction_engineer",
    "reconstruction_local",
    "reconstruction_impact",
    "reconstruction_appearance",
    "probe",
    "robot",
    "replay",
    "render",
    "photo_inspection",
    "contact_surface",
    "product_render",
}


def write_job(path: str | Path, task: str, arguments: dict) -> Path:
    """Write a job file (``arguments``: the task function's keyword arguments); returns its path."""
    if task not in TASKS:
        raise ValueError(f"unknown Isaac task {task!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"task": task, "arguments": arguments}, indent=1) + "\n", encoding="utf-8"
    )
    return path


def result_path(job: Path) -> Path:
    return job.with_name(job.stem + ".result.json")


def gpu_compute_processes() -> int | None:
    """How many processes compute on the GPU right now; None if that cannot be told."""
    query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=15, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return len(out.split())


def _stop(process: subprocess.Popen) -> None:
    if os.name == "nt":
        # The Python launcher is a batch file. Terminating only its cmd process
        # would leave the simulator and GPU running into the next attempt.
        if process.poll() is None:
            stopped = subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                timeout=15,
                check=False,
            )
            if stopped.returncode and process.poll() is None:
                raise IsaacJobError(f"Could not terminate Isaac process tree {process.pid}")
            process.wait(timeout=10)
        return
    for sign in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sign)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            continue


def run(
    job: str | Path,
    isaac_python: str | Path,
    start_timeout: float = 180.0,
    timeout: float = 900.0,
    allow_busy_gpu: bool = False,
    *,
    on_retry: Callable[[], None] | None = None,
) -> dict:
    """Run a job file and return its result. Raises if the job fails, if it times out twice, or
    if another process computes on the GPU (unless ``allow_busy_gpu``)."""
    job = Path(job).resolve()
    log, result = job.with_suffix(".log"), result_path(job)
    package_root = str(Path(__file__).resolve().parents[3])
    paths = [package_root, *filter(None, [os.environ.get("PYTHONPATH")])]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "PYTHONNOUSERSITE": "1"}
    command = [str(isaac_python), "-m", "r2s2r.real2sim.qc.isaac_process", str(job)]
    for attempt in (1, 2):
        if attempt > 1 and on_retry is not None:
            on_retry()
        busy = gpu_compute_processes()
        if busy and not allow_busy_gpu:
            raise IsaacJobError(
                f"{busy} process(es) compute on the GPU: not starting Isaac Sim next to them. "
                "Wait for them, or pass --allow-busy-gpu if sharing the GPU is your decision"
            )
        result.unlink(missing_ok=True)
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(
                command,
                stdout=stream,
                stderr=subprocess.STDOUT,
                cwd=job.parent,
                env=environment,
                start_new_session=os.name != "nt",
            )
        started, ready = time.monotonic(), False
        with log.open(encoding="utf-8", errors="ignore") as reader:
            text = ""
            while True:
                exited = process.poll() is not None
                text = (text + reader.read())[-20000:]
                ready = ready or READY in text
                if exited:
                    if DONE in text and result.is_file():
                        outcome = json.loads(result.read_text(encoding="utf-8"))
                        return {"result": outcome, "attempts": attempt, "log": str(log)}
                    tail = "\n".join(text.splitlines()[-15:])
                    raise IsaacJobError(f"Isaac job {job.name} failed (see {log}):\n{tail}")
                elapsed = time.monotonic() - started
                if (not ready and elapsed > start_timeout) or elapsed > timeout:
                    _stop(process)
                    break
                time.sleep(0.5)
    limit = f"{start_timeout:.0f} s to start, {timeout:.0f} s in all"
    raise IsaacJobError(f"Isaac job {job.name} timed out twice ({limit}); see {log}")


def probe() -> dict:
    """What the Isaac Sim installation is: a first check that it starts headless."""
    import carb
    import numpy

    settings = carb.settings.get_settings()
    return {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "app": settings.get("/app/name"),
        "version": settings.get("/app/version"),
    }


def main(argv: list[str] | None = None) -> int:
    """The worker: runs inside Isaac Sim's Python."""
    job_path = Path((argv if argv is not None else sys.argv[1:])[0]).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    os.chdir(job_path.parent)
    app, code = None, 1
    try:
        if job["task"] in NEEDS_APP or importlib.util.find_spec("pxr") is None:
            from isaacsim import SimulationApp

            config = {"headless": True}
            if job["task"].startswith("reconstruction_"):
                config["multi_gpu"] = False
            if job["task"] == "reconstruction_appearance":
                config.update(renderer="PathTracing", width=1024, height=1024)
            app = SimulationApp(config)
        sys.stdout.write(READY + "\n")
        sys.stdout.flush()
        module, _, function = TASKS[job["task"]].partition(":")
        if job["task"] in {"reconstruction_engineer", "reconstruction_appearance"}:
            job["arguments"]["app"] = app
        outcome = getattr(importlib.import_module(module), function)(**job["arguments"])
        result_path(job_path).write_text(
            json.dumps(outcome, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        sys.stdout.write(DONE + "\n")
        code = 0
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.write(FAILED + "\n")
    finally:
        sys.stdout.flush()
        if app is not None:
            app.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
