"""`r2s2r.collect.acceptance.runtime.run_acceptance` without Isaac Sim: a stand-in interpreter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from r2s2r.collect.acceptance import runtime

pytestmark = pytest.mark.fast


class Task:
    task_name = "demo"


def fake_python(tmp_path: Path, status: str) -> Path:
    """An executable that writes the receipt the worker would write and records its argv/env."""
    script = tmp_path / "python"
    script.write_text(
        "#!/bin/sh\n"
        f'mkdir -p "$4"; echo \'{{"status": "{status}"}}\' > "$4/probe.json"\n'
        'echo "$@" "$R2S2R_ASSET_ROOT" "$PYTHONPATH"\n'
    )
    script.chmod(0o755)
    return script


def test_runs_the_worker_with_the_task_entry_and_asset_root(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "gpu_compute_processes", lambda: 0)
    source, run, out = tmp_path / "source", tmp_path / "run", tmp_path / "out" / "probe"
    source.mkdir()
    receipt = runtime.run_acceptance(fake_python(tmp_path, "PASS"), source, run, out, Task)
    assert receipt == {"status": "PASS"}
    log = out.with_suffix(".log").read_text()
    assert f"-m r2s2r.collect.acceptance.runtime {run.resolve()} {out.resolve()}" in log
    assert f"{__name__}:Task" in log and str(source.resolve()) in log
    assert str(runtime.SRC) in log
    with pytest.raises(FileExistsError):
        runtime.run_acceptance(fake_python(tmp_path, "PASS"), source, run, out, Task)


def test_refuses_a_busy_or_unknown_gpu_and_reports_a_failed_probe(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    for busy in (1, None):
        monkeypatch.setattr(runtime, "gpu_compute_processes", lambda busy=busy: busy)
        with pytest.raises(RuntimeError, match="idle GPU"):
            runtime.run_acceptance(Path(sys.executable), source, tmp_path, tmp_path / "x", Task)
    monkeypatch.setattr(runtime, "gpu_compute_processes", lambda: 0)
    with pytest.raises(ValueError, match="failed"):
        runtime.run_acceptance(
            fake_python(tmp_path, "FAIL"), source, tmp_path, tmp_path / "o", Task
        )
    assert json.loads((tmp_path / "o" / "probe.json").read_text())["status"] == "FAIL"


def test_task_entry():
    assert runtime.task_entry(Task) == f"{__name__}:Task"
    assert runtime.task_entry("pkg.mod:Cls") == "pkg.mod:Cls"


def test_starts_the_python_of_a_virtual_environment_through_its_link(tmp_path, monkeypatch):
    """The python of a virtual environment is a link to the base interpreter. Started by the
    link's target, the interpreter runs without the environment, so without Isaac Lab."""
    monkeypatch.setattr(runtime, "gpu_compute_processes", lambda: 0)
    base = tmp_path / "base" / "python3.12"
    base.parent.mkdir()
    base.write_text(
        "#!/bin/sh\n"
        'mkdir -p "$4"; echo \'{"status": "PASS"}\' > "$4/probe.json"\n'
        'echo "started as $0"\n'
    )
    base.chmod(0o755)
    link = tmp_path / "venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.symlink_to(base)
    source, out = tmp_path / "source", tmp_path / "probe"
    source.mkdir()
    monkeypatch.chdir(tmp_path)  # a relative path still works from the worker's folder (source)

    runtime.run_acceptance(Path("venv/bin/python"), source, tmp_path / "run", out, Task)

    started = out.with_suffix(".log").read_text().strip().removeprefix("started as ")
    assert Path(started).is_absolute()
    assert Path(started).parts[-3:] == ("venv", "bin", "python")
