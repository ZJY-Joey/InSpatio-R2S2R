"""Policy servers started by `r2s2r eval launch`, with stand-in server processes (no GPU)."""

from __future__ import annotations

import os
import signal
import sys
import time

import pytest

from r2s2r.deploy.runtime.policy_client.base import PolicyConnectionError
from r2s2r.eval import server as server_module
from r2s2r.eval.model_cfg import ModelCfg, ServerCfg
from r2s2r.eval.server import PolicyServer, tail

pytestmark = pytest.mark.fast


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch):
    monkeypatch.setattr(server_module, "gpu_uuid", lambda index: f"GPU-test-{index}")
    monkeypatch.setattr(server_module, "POLL_S", 0.05)


def _model(script: str, timeout_s: float = 600.0) -> ModelCfg:
    command = (sys.executable, "-c", script, "{port}")
    return ModelCfg(
        name="stand_in",
        policy="r2s2r",
        client={},
        server=ServerCfg(command=command, startup_timeout_s=timeout_s),
    )


def _never_ready(host, port, label):
    raise PolicyConnectionError(f"{label} {host}:{port} refused")


def test_a_server_that_exits_while_starting_fails_at_once(tmp_path):
    """Report the exit code and local log name promptly, keeping subprocess output private."""
    script = "import sys; print('loading weights'); print('weights file missing'); sys.exit(3)"
    log = tmp_path / "logs" / "server_gpu0.log"
    server = PolicyServer(_model(script, timeout_s=600), 0, 18000, log, connect=_never_ready)
    server.start()
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="exited with code 3") as error:
        server.wait_ready()
    assert time.monotonic() - started < 10
    assert "weights file missing" in tail(log)
    assert "weights file missing" not in str(error.value)
    assert log.name in str(error.value) and str(tmp_path) not in str(error.value)


def test_a_server_is_ready_when_it_sends_its_handshake(tmp_path):
    script = "import sys, time; print('port', sys.argv[1], flush=True); time.sleep(120)"
    attempts = []

    def connect(host, port, label):
        attempts.append((host, port, label))
        if len(attempts) < 3:
            raise PolicyConnectionError("still loading")
        return {"control_hz": 20}

    log = tmp_path / "server.log"
    server = PolicyServer(_model(script), 1, 18001, log, connect=connect)
    server.start()
    try:
        assert server.wait_ready() == {"control_hz": 20}
        assert attempts[-1] == ("127.0.0.1", 18001, "stand_in")
    finally:
        started = time.monotonic()
        server.stop()
    assert server.process.poll() is not None and time.monotonic() - started < 10
    server.stop()  # a second stop does nothing
    assert "port 18001" in tail(log)


def test_a_server_that_never_answers_times_out(tmp_path):
    script = "import time; time.sleep(120)"
    server = PolicyServer(_model(script, timeout_s=0.3), 0, 18002, tmp_path / "s.log", _never_ready)
    server.start()
    try:
        with pytest.raises(TimeoutError, match=r"no handshake within 0\.3 s"):
            server.wait_ready()
    finally:
        server.stop()


def test_a_server_that_ends_before_the_kill_is_stopped_without_error(tmp_path, monkeypatch):
    script = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ready', flush=True); time.sleep(120)"
    )
    log = tmp_path / "s.log"
    server = PolicyServer(_model(script), 0, 18004, log, connect=_never_ready)
    server.start()
    deadline = time.monotonic() + 30
    while "ready" not in tail(log) and time.monotonic() < deadline:  # SIGTERM is ignored from here
        time.sleep(0.05)
    killpg = os.killpg

    def kill_then_vanish(pgid, sign):
        killpg(pgid, sign)
        if sign == signal.SIGKILL:  # as if the server had ended between the grace period and here
            raise ProcessLookupError

    monkeypatch.setattr(server_module, "STOP_GRACE_S", 0.2)
    monkeypatch.setattr(os, "killpg", kill_then_vanish)
    server.stop()
    assert server.process.returncode == -signal.SIGKILL


def test_the_server_gets_its_gpu_and_environment(tmp_path):
    script = (
        "import os, sys; print(os.environ['CUDA_VISIBLE_DEVICES'], os.environ['EXTRA'], "
        "sys.argv[1])"
    )
    model = _model(script)
    model = ModelCfg(
        name=model.name,
        policy=model.policy,
        client={},
        server=ServerCfg(command=model.server.command, env={"EXTRA": "on"}),
    )
    log = tmp_path / "s.log"
    server = PolicyServer(model, 2, 18003, log, connect=_never_ready)
    server.start()
    server.process.wait(timeout=30)
    assert tail(log) == "GPU-test-2 on 18003"


def test_a_model_without_server_settings_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no server settings"):
        PolicyServer(ModelCfg(name="m", policy="r2s2r", client={}), 0, 1, tmp_path / "s.log")
