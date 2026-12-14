"""The PiPER CAN lock: the ROS 2 node and the direct drivers exclude each other."""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from r2s2r.hardware.piper import _can_lock
from r2s2r.hardware.piper._can_lock import DEFAULT_LOCK_PATH, CanBusyError, CanLock
from r2s2r.hardware.piper.direct.js_arm import PiperJsArm
from r2s2r.hardware.piper.ros2.config import Settings

pytestmark = pytest.mark.fast

ADAPTERS = {"left_leader": "a", "left_follower": "b", "right_leader": "c", "right_follower": "d"}
HOLDER = """
import fcntl, sys
f = open(sys.argv[1], "a+")
fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
print("locked", flush=True)
sys.stdin.readline()
"""


def _free(path: Path) -> bool:
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def test_node_and_direct_drivers_use_the_same_lock_file() -> None:
    settings = Settings(adapters=ADAPTERS)
    assert settings.lock_path == DEFAULT_LOCK_PATH
    assert PiperJsArm("can0")._lock.path == CanLock(settings.lock_path).path
    assert CanLock().path == Path(DEFAULT_LOCK_PATH).expanduser()


def test_another_process_holding_the_lock_excludes_this_one(tmp_path: Path) -> None:
    path = tmp_path / "piper.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(CanBusyError, match="another program drives"):
            CanLock(path).acquire()
    finally:
        holder.communicate("\n", timeout=10)
    with CanLock(path) as lock:  # free again once the holder exited
        assert lock.held
    assert _free(path)


def test_this_process_holding_the_lock_excludes_another(tmp_path: Path) -> None:
    path = tmp_path / "piper.lock"
    with CanLock(path):
        result = subprocess.run(
            [sys.executable, "-c", HOLDER, str(path)],
            input="\n",
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode != 0 and "BlockingIOError" in result.stderr
    assert _free(path)


def test_holders_in_one_process_share_the_lock_until_the_last_release(tmp_path: Path) -> None:
    path = tmp_path / "piper.lock"
    left, right = CanLock(path).acquire(), CanLock(path).acquire()  # two arms, one program
    left.release()
    assert not _free(path)
    right.release()
    right.release()  # a second release is harmless
    assert _free(path)


def test_concurrent_acquire_and_release_of_one_holder(monkeypatch, tmp_path):
    path = tmp_path / "piper.lock"
    lock = CanLock(path)
    other = CanLock(path).acquire()
    guard = _can_lock._guard
    together = threading.Barrier(2, timeout=5)

    class SynchronizedEntry:
        def __enter__(self):
            together.wait()
            guard.acquire()

        def __exit__(self, *_):
            guard.release()

    with monkeypatch.context() as patch:
        patch.setattr(_can_lock, "_guard", SynchronizedEntry())
        with ThreadPoolExecutor(max_workers=2) as threads:
            for operation in (lock.acquire, lock.release):
                futures = [threads.submit(operation) for _ in range(2)]
                for future in futures:
                    future.result()
                if lock.held:
                    assert _can_lock._held[str(path)][1] == 2
        assert not lock.held
    assert not _free(path)
    other.release()
    assert _free(path)


NODE_IO = """
import sys
from r2s2r.hardware.piper._can_lock import CanBusyError
from r2s2r.hardware.piper.ros2.config import Settings
from r2s2r.hardware.piper.ros2.io import SocketCanIO
adapters = dict(left_leader="a", left_follower="b", right_leader="c", right_follower="d")
try:
    SocketCanIO(Settings(adapters=adapters, lock_path=sys.argv[1])).connect()
except CanBusyError:
    print("busy")
"""


def test_station_node_io_is_refused_while_a_direct_driver_holds_the_lock(
    monkeypatch, tmp_path: Path
) -> None:
    pytest.importorskip("can")
    path = tmp_path / "piper.lock"
    monkeypatch.setattr(_can_lock, "DEFAULT_LOCK_PATH", str(path))
    direct = PiperJsArm("can0")
    direct._lock.acquire()  # what connect() takes before it opens the arm
    try:
        # The node's CAN owner runs in its own process; it must stop before any device lookup.
        result = subprocess.run(
            [sys.executable, "-c", NODE_IO, str(path)],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        )
        assert result.stdout.strip() == "busy", result.stderr
    finally:
        direct.close()
    assert _free(path)


def test_direct_driver_is_refused_while_the_station_node_holds_the_lock(
    monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / "piper.lock"
    monkeypatch.setattr(_can_lock, "DEFAULT_LOCK_PATH", str(path))
    monkeypatch.setitem(sys.modules, "pyAgxArm", None)  # must fail before touching the SDK
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "locked"
        arm = PiperJsArm("can0")
        with pytest.raises(CanBusyError):
            arm.connect()
        assert not arm._lock.held
    finally:
        holder.communicate("\n", timeout=10)
