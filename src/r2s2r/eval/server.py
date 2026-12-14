"""Start and stop a policy server from a model config (`r2s2r eval launch`): one server per GPU,
listening on 127.0.0.1 only, stopped when the evaluation ends.

- GPU: CUDA_VISIBLE_DEVICES is the GPU's UUID, so the server sees exactly that GPU as cuda:0.
  An index would depend on CUDA_DEVICE_ORDER and may not match the nvidia-smi index.
- Environment: the launcher's environment plus the model config's server.env.
- Ready: the server accepts a connection and sends its handshake frame (an open port is not
  enough: some servers open the port before they load the weights). The check uses the station
  client's connection code. A server that exits while starting fails at once. Its log stays local.
- Log: everything the server prints goes to one file.
- Stop: SIGTERM to the server's process group, then SIGKILL if it has not exited after a grace
  period.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from r2s2r.eval.model_cfg import ModelCfg

HOST = "127.0.0.1"
POLL_S = 1.0  # between two handshake attempts while the server starts
STOP_GRACE_S = 30.0
TAIL_LINES = 40

logger = logging.getLogger(__name__)


def gpu_uuid(index: int) -> str:
    """nvidia-smi index -> the GPU's UUID."""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True, timeout=15
    )
    for row in rows.splitlines():
        number, _, uuid = row.partition(",")
        if number.strip() == str(index):
            return uuid.strip()
    raise ValueError(f"nvidia-smi lists no GPU {index}")


def tail(path: Path, lines: int = TAIL_LINES) -> str:
    """The last `lines` lines of a log file ('' when it does not exist)."""
    if not Path(path).is_file():
        return ""
    return "\n".join(Path(path).read_text(errors="replace").splitlines()[-lines:])


def _handshake(host: str, port: int, label: str) -> dict:
    """One connection attempt; returns the handshake metadata or raises PolicyConnectionError."""
    import websockets.exceptions

    from r2s2r.deploy.runtime.policy_client._ws import connect_ws

    connection, metadata = connect_ws(
        host,
        port,
        retry_until_connected=False,
        max_retries=0,
        server_label=label,
        retry_errors=(ConnectionRefusedError, OSError, websockets.exceptions.InvalidMessage),
    )
    connection.close()
    return metadata


class PolicyServer:
    """One policy server process. start(), then wait_ready() until it sends its handshake; stop()
    ends it together with the processes it started."""

    def __init__(
        self,
        model: ModelCfg,
        gpu: int,
        port: int,
        log: Path,
        connect: Callable[[str, int, str], dict] | None = None,
    ):
        if model.server is None:
            raise ValueError(f"model {model.name} has no server settings")
        self.model, self.gpu, self.port, self.log = model, gpu, port, Path(log)
        self.process: subprocess.Popen | None = None
        self._connect = connect or _handshake

    def start(self) -> None:
        cfg = self.model.server
        env = dict(os.environ, **cfg.env, CUDA_VISIBLE_DEVICES=gpu_uuid(self.gpu))
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("ab") as out:
            self.process = subprocess.Popen(
                cfg.argv(self.port),
                cwd=cfg.cwd,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        logger.info(
            "[serve] %s: GPU %s, port %s, pid %s, log %s",
            self.model.name,
            self.gpu,
            self.port,
            self.process.pid,
            self.log.name,
        )

    def wait_ready(self) -> dict:
        """Wait until the server sends its handshake; returns the handshake metadata.

        Raises RuntimeError as soon as the process exits, and
        TimeoutError after server.startup_timeout_s.
        """
        from r2s2r.deploy.runtime.policy_client.base import PolicyConnectionError

        if self.process is None:
            raise RuntimeError("start() the server before waiting for it")
        deadline = time.monotonic() + self.model.server.startup_timeout_s
        while True:
            code = self.process.poll()
            if code is not None:
                raise RuntimeError(
                    f"policy server {self.model.name} (GPU {self.gpu}, port {self.port}) exited "
                    f"with code {code} before it was ready. Check the local log {self.log.name}"
                )
            try:
                metadata = self._connect(HOST, self.port, self.model.name)
            except PolicyConnectionError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"policy server {self.model.name} (GPU {self.gpu}, port {self.port}) sent "
                        f"no handshake within {self.model.server.startup_timeout_s:g} s. "
                        f"Check the local log {self.log.name}"
                    ) from None
                time.sleep(POLL_S)
                continue
            logger.info("[serve] GPU %s port %s ready", self.gpu, self.port)
            return metadata

    def stop(self) -> None:
        """SIGTERM to the process group, SIGKILL after STOP_GRACE_S; safe to call twice."""
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            logger.warning("[serve] port %s did not stop after SIGTERM; killing it", self.port)
            with contextlib.suppress(ProcessLookupError):  # it may end before the kill
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        except ProcessLookupError:
            process.wait()
