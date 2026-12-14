"""The watchdog around an Isaac job, driven with stand-ins for Isaac Sim's Python."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

from r2s2r.real2sim.qc import isaac_process

pytestmark = pytest.mark.fast

STAND_IN = """#!{python}
import json, sys, time
from pathlib import Path
job = Path(sys.argv[-1])
count = job.with_name("starts.txt")
count.write_text(count.read_text() + "x" if count.exists() else "x")
behaviour = json.loads(job.read_text())["arguments"]["behaviour"]
if behaviour == "hangs before it is up":
    time.sleep(60)
print("{ready}", flush=True)
if behaviour == "hangs while running":
    time.sleep(60)
if behaviour == "fails":
    print("Traceback: something broke\\n{failed}", flush=True)
    sys.exit(0)  # Isaac Sim's exit code says nothing: only the markers and the result do
job.with_name(job.stem + ".result.json").write_text(json.dumps({{"did": behaviour}}))
print("{done}", flush=True)
"""


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """A program that plays Isaac Sim's Python, and a way to write jobs for it."""
    monkeypatch.setattr(isaac_process, "gpu_compute_processes", lambda: 0)
    program = tmp_path / "isaac-python"
    markers = {
        "ready": isaac_process.READY,
        "done": isaac_process.DONE,
        "failed": isaac_process.FAILED,
    }
    program.write_text(STAND_IN.format(python=sys.executable, **markers))
    program.chmod(program.stat().st_mode | stat.S_IXUSR)

    def job(behaviour: str):
        path = tmp_path / "work/job.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"task": "probe", "arguments": {"behaviour": behaviour}}))
        return path

    return program, job


def test_a_job_that_finishes_returns_its_result(stand_in):
    program, job = stand_in
    outcome = isaac_process.run(job("works"), program, start_timeout=20, timeout=30)
    assert outcome["result"] == {"did": "works"} and outcome["attempts"] == 1
    assert isaac_process.DONE in Path(outcome["log"]).read_text()


def test_a_job_that_fails_is_reported_with_the_end_of_its_log(stand_in):
    program, job = stand_in
    with pytest.raises(isaac_process.IsaacJobError, match="something broke"):
        isaac_process.run(job("fails"), program, start_timeout=20, timeout=30)


@pytest.mark.parametrize("behaviour", ["hangs before it is up", "hangs while running"])
def test_a_job_that_hangs_is_stopped_and_tried_once_more(stand_in, behaviour, monkeypatch):
    program, job = stand_in
    path = job(behaviour)
    limits = (
        {"start_timeout": 1.5, "timeout": 30}
        if "before" in behaviour
        else {"start_timeout": 20, "timeout": 2.5}
    )
    # Count the launches here: a stand-in on a busy machine may be stopped before it has
    # counted itself.
    launches, launch = [], isaac_process.subprocess.Popen
    monkeypatch.setattr(
        isaac_process.subprocess, "Popen", lambda *a, **k: launches.append(a) or launch(*a, **k)
    )
    with pytest.raises(isaac_process.IsaacJobError, match="timed out twice"):
        isaac_process.run(path, program, **limits)
    assert len(launches) == 2  # started twice, never a third time


def test_nothing_starts_next_to_another_gpu_job(stand_in, monkeypatch):
    program, job = stand_in
    path = job("works")
    monkeypatch.setattr(isaac_process, "gpu_compute_processes", lambda: 1)
    with pytest.raises(isaac_process.IsaacJobError, match="compute on the GPU"):
        isaac_process.run(path, program)
    assert not path.with_name("starts.txt").exists()
    assert isaac_process.run(path, program, allow_busy_gpu=True)["result"] == {"did": "works"}
    monkeypatch.setattr(isaac_process, "gpu_compute_processes", lambda: None)  # no way to tell
    assert isaac_process.run(path, program)["attempts"] == 1


def test_jobs_name_a_known_task_and_keep_their_arguments(tmp_path):
    path = isaac_process.write_job(
        tmp_path / "a/job.json", "compose", {"station": "s.json", "task": "t.json"}
    )
    assert json.loads(path.read_text()) == {
        "task": "compose",
        "arguments": {"station": "s.json", "task": "t.json"},
    }
    assert isaac_process.result_path(path).name == "job.result.json"
    with pytest.raises(ValueError, match="unknown Isaac task"):
        isaac_process.write_job(tmp_path / "job.json", "rm -rf", {})


def test_the_worker_reports_a_missing_isaac_sim_as_a_failed_job(tmp_path, capsys, monkeypatch):
    """Outside Isaac Sim's Python the worker cannot start the app: it says so and fails."""
    monkeypatch.chdir(tmp_path)  # the worker moves to its job's folder: put the test back after
    path = isaac_process.write_job(tmp_path / "job.json", "probe", {})
    assert isaac_process.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert isaac_process.FAILED in out and "isaacsim" in out and isaac_process.READY not in out
