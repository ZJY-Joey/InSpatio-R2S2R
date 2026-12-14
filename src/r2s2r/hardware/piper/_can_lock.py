"""The one lock file that every program driving the PiPER CAN interfaces holds.

The ROS 2 station node (``ros2/io.py``) and the direct drivers (``direct/js_arm.py``) take the
same exclusive, non-blocking ``flock`` on ``DEFAULT_LOCK_PATH`` before they open a CAN
interface, so two programs never drive the arms at the same time. The kernel drops the lock when
its holder exits, also after a crash.

Inside one process the lock is shared: a program that opens several arms (one ``PiperJsArm``
per arm) takes it once, and it is released when the last holder lets go.
"""

from __future__ import annotations

import fcntl
import threading
from pathlib import Path
from typing import IO

DEFAULT_LOCK_PATH = "~/.cache/piper/master_slave.lock"

_guard = threading.Lock()
_held: dict[str, list] = {}  # resolved path -> [open lock file, holders in this process]


class CanBusyError(BlockingIOError):
    """Another program holds the PiPER CAN lock."""


class CanLock:
    """One holder of the shared lock. ``acquire`` raises ``CanBusyError`` at once when another
    process holds it; nothing waits."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path if path is not None else DEFAULT_LOCK_PATH).expanduser()
        self.held = False

    def _key(self) -> str:
        return str(self.path.resolve())

    def acquire(self) -> CanLock:
        with _guard:
            if self.held:
                return self
            self.path.parent.mkdir(parents=True, exist_ok=True)
            key = self._key()
            entry = _held.get(key)
            if entry is None:
                handle: IO = self.path.open("a+")
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    handle.close()
                    raise CanBusyError(
                        f"another program drives the PiPER CAN interfaces ({self.path} is locked)"
                    ) from exc
                except BaseException:
                    handle.close()
                    raise
                entry = _held[key] = [handle, 0]
            entry[1] += 1
            self.held = True
        return self

    def release(self) -> None:
        with _guard:
            if not self.held:
                return
            key = self._key()
            entry = _held.get(key)
            if entry is not None:
                entry[1] -= 1
                if entry[1] <= 0:
                    del _held[key]
                    entry[0].close()  # closing the file drops the flock
            self.held = False

    def __enter__(self) -> CanLock:
        return self.acquire()

    def __exit__(self, *_exc) -> None:
        self.release()
