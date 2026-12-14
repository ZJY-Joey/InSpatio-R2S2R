"""`r2s2r eval launch` without GPUs: the GPU list, and stopping shards and servers."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from r2s2r.eval import launch as launch_module

pytestmark = pytest.mark.fast


def _model(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "name": "stand_in",
                "r2s2r_config": "deploy/runtime/configs/piper/models/pi05_basket_20hz.py",
                "server": {"command": ["serve", "--port", "{port}"]},
            }
        ),
        encoding="utf-8",
    )
    return path


def test_a_gpu_named_twice_is_refused_before_anything_starts(tmp_path):
    model = _model(tmp_path / "m.json")
    with pytest.raises(ValueError, match="more than once"):
        launch_module.launch(model, tmp_path / "layouts", None, [0, 0], 1, 18000, 10)


def test_every_server_is_stopped_even_when_stopping_one_fails(tmp_path, monkeypatch):
    stopped = []

    class Server:
        """Stand-in server: the one on GPU 2 never becomes ready, and every stop raises."""

        def __init__(self, model, gpu, port, log):
            self.gpu = gpu

        def start(self):
            pass

        def wait_ready(self):
            if self.gpu == 2:
                raise RuntimeError("the server on GPU 2 did not start")

        def stop(self):
            stopped.append(self.gpu)
            raise RuntimeError(f"stopping the server on GPU {self.gpu} failed")

    layouts = tmp_path / "layouts"
    layouts.mkdir()
    (layouts / "plan.json").write_text(json.dumps({"task": "t", "control_hz": 20}))
    monkeypatch.setattr(launch_module, "PolicyServer", Server)
    monkeypatch.setattr(launch_module, "precheck_rates", lambda *args: {})
    monkeypatch.setattr(signal, "signal", lambda *args: None)  # keep pytest's SIGTERM handler
    model = _model(tmp_path / "m.json")
    with pytest.raises(RuntimeError, match="failed"):
        launch_module.launch(model, layouts, tmp_path / "out", [0, 1, 2], 1, 18000, 10)
    assert sorted(stopped) == [0, 1, 2]


def test_a_shard_that_ends_before_the_kill_is_stopped_without_error(monkeypatch):
    script = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ready', flush=True); time.sleep(120)"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script], stdout=subprocess.PIPE, start_new_session=True
    )
    assert process.stdout.readline().strip() == b"ready"  # SIGTERM is ignored from now on
    killpg = os.killpg

    def kill_then_vanish(pgid, sign):
        killpg(pgid, sign)
        if sign == signal.SIGKILL:  # as if the shard had ended between the grace period and here
            raise ProcessLookupError

    monkeypatch.setattr(launch_module, "SHARD_STOP_GRACE_S", 0.2)
    monkeypatch.setattr(os, "killpg", kill_then_vanish)
    launch_module._stop_shard(process)
    process.stdout.close()
    assert process.returncode == -signal.SIGKILL
