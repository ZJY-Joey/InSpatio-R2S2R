# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Spawned CAN owner; only bounded latest-state snapshots cross the process boundary."""

from __future__ import annotations

import multiprocessing as mp
import queue
import time

from .config import Settings
from .controller import FollowController, FollowError
from .io import PollError, SimulatedIO, SocketCanIO


def _run(settings: Settings, backend: str, connection, snapshots, heartbeat, targets) -> None:
    io = SimulatedIO(settings) if backend == "sim" else SocketCanIO(settings)
    control = FollowController(
        settings,
        io.send,
        hardware=backend == "socketcan",
        send_hold=io.send_hold,
        send_leader_home=io.send_leader_home if isinstance(io, SocketCanIO) else None,
    )
    last_snapshot = 0
    try:
        while True:
            if connection.poll():
                try:
                    command = connection.recv()
                except EOFError:
                    break
                try:
                    home_check = None
                    if command == "connect":
                        io.connect()
                        control.connected()
                    elif command == "prepare":
                        control.prepare(time.monotonic_ns())
                    elif command == "home_all":
                        control.home_all(time.monotonic_ns())
                        if isinstance(io, SimulatedIO):
                            io.home_leaders()
                    elif command == "check_home":
                        home_check = control.check_home(time.monotonic_ns())
                    elif command == "start":
                        control.start(time.monotonic_ns())
                    elif command == "start_command":
                        control.start(time.monotonic_ns(), source="command")
                    elif command == "stop":
                        control.stop()
                    elif command == "stop_motion":
                        control.stop_motion()
                    elif command == "hold":
                        control.hold(time.monotonic_ns())
                    elif command == "disconnect":
                        control.disconnect()
                        io.close()
                    else:
                        raise FollowError(f"unknown command: {command}")
                    result = control.snapshot(time.monotonic_ns())
                    result.update(backend=backend, ports=dict(io.ports), wall_ns=time.time_ns())
                    if home_check is not None:
                        result["home_check"] = home_check
                    connection.send((True, result))
                except Exception as exc:
                    # A rejected start/prepare is not authorization to change device state.
                    connection.send((False, str(exc)))
                if command == "disconnect":
                    break
            while True:  # Streamed policy targets; no reply, newest wins inside the controller.
                try:
                    side, qpos, received_ns = targets.get_nowait()
                except queue.Empty:
                    break
                control.command(side, qpos, received_ns, time.monotonic_ns())
            now = time.monotonic_ns()
            parent_age = time.monotonic() - heartbeat.value
            if parent_age > settings.parent_timeout_s:
                if control.phase not in ("fault", "disconnected"):
                    control.fault("ROS parent heartbeat lost; follow authorization revoked")
                if parent_age > settings.parent_timeout_s * 4:
                    break
            if control.phase != "disconnected":
                try:
                    try:
                        events = io.poll()
                    except PollError as exc:
                        # Keep feedback from the healthy ports so their hold can be verified.
                        for role, event in exc.events:
                            control.observe(role, event, time.monotonic_ns())
                        control.fault(f"CAN receive failure: {exc}")
                        events = []
                    for role, event in events:
                        control.observe(role, event, time.monotonic_ns())
                    control.tick(time.monotonic_ns())
                    if isinstance(io, SimulatedIO) and control.phase == "following":
                        io.leaders_at_home = False
                except Exception as exc:
                    control.fault(f"I/O failure: {type(exc).__name__}: {exc}")
            if now - last_snapshot >= int(1e9 / settings.publish_hz):
                snapshot = control.snapshot(time.monotonic_ns())
                snapshot.update(backend=backend, ports=dict(io.ports), wall_ns=time.time_ns())
                try:
                    snapshots.put_nowait(snapshot)
                except queue.Full:
                    try:
                        snapshots.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        snapshots.put_nowait(snapshot)
                    except queue.Full:
                        pass
                last_snapshot = now
            time.sleep(0.001)
    finally:
        control.disconnect()
        try:
            io.close()
        finally:
            connection.close()
            snapshots.cancel_join_thread()


class WorkerClient:
    """No child and no devices until explicit connect(). Use from one ROS executor."""

    def __init__(self, settings: Settings, backend: str = "sim") -> None:
        if backend not in ("sim", "socketcan"):
            raise ValueError("backend must be sim or socketcan")
        self.settings, self.backend = settings, backend
        self.process = None
        self.connection = None
        self.snapshots = None
        self.heartbeat = None
        self.targets = None
        self.latest: dict = dict(
            phase="disconnected",
            reason="",
            states={},
            targets={},
            monotonic_ns=0,
            hold=dict(state="inactive", followers={}, started_ns=0),
        )

    def _launch(self) -> None:
        ctx = mp.get_context("spawn")  # Never fork a ROS/JAX/image-processing process.
        parent, child = ctx.Pipe()
        self.snapshots = ctx.Queue(maxsize=1)
        self.heartbeat = ctx.Value("d", time.monotonic())
        self.targets = ctx.Queue(maxsize=8)
        self.connection = parent
        self.process = ctx.Process(
            target=_run,
            args=(
                self.settings,
                self.backend,
                child,
                self.snapshots,
                self.heartbeat,
                self.targets,
            ),
            daemon=True,
        )
        self.process.start()
        child.close()

    def request(self, command: str, timeout: float = 8.0) -> dict:
        if command == "connect" and self.process is not None and not self.process.is_alive():
            self.close(graceful=False)  # Reap an owner that exited so CONNECT can start a new one.
        if command == "connect" and self.process is None:
            self._launch()
        if self.process is None or not self.process.is_alive():
            raise FollowError("CAN owner is not running; connect explicitly")
        assert self.connection is not None and self.heartbeat is not None
        self.heartbeat.value = time.monotonic()
        try:
            self.connection.send(command)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                self.heartbeat.value = time.monotonic()
                if self.connection.poll(0.02):
                    success, result = self.connection.recv()
                    if not success:
                        raise FollowError(result)
                    if command != "check_home":
                        self.latest = result
                    return result
                if not self.process.is_alive():
                    raise RuntimeError("CAN owner exited before acknowledging command")
            raise TimeoutError(f"CAN owner command timed out: {command}")
        except FollowError:
            raise
        except Exception:
            self.close(graceful=False)
            raise

    def command(self, side: str, qpos: list[float], received_ns: int) -> None:
        """Stream one policy target to the owner. ``received_ns`` is its monotonic origin.

        If the owner is behind, the oldest queued target is dropped: only the newest
        one can still be fresh enough to move an arm.
        """
        if self.targets is None:
            return
        item = (side, qpos, received_ns)
        try:
            self.targets.put_nowait(item)
        except queue.Full:
            try:
                self.targets.get_nowait()
            except queue.Empty:
                pass
            try:
                self.targets.put_nowait(item)
            except queue.Full:
                pass

    def snapshot(self) -> dict:
        if self.heartbeat is not None:
            self.heartbeat.value = time.monotonic()
        if self.snapshots is not None:
            while True:
                try:
                    item = self.snapshots.get_nowait()
                except queue.Empty:
                    break
                if item["monotonic_ns"] > self.latest["monotonic_ns"]:
                    self.latest = item
        if self.process is None:
            return self.latest
        if not self.process.is_alive():
            cause = f"CAN owner exited (exit code {self.process.exitcode}); DISCONNECT then CONNECT"
        elif time.monotonic_ns() - self.latest["monotonic_ns"] > 1_000_000_000:
            cause = "CAN owner is running but its status is stale"
        else:
            return self.latest
        # Never present old measurements as current, but keep what the owner last said.
        last = self.latest
        if last.get("reason"):
            cause += f"; last report: {last.get('phase')}: {last['reason']}"
        return dict(
            phase="fault",
            reason=cause,
            states={},
            targets={},
            monotonic_ns=time.monotonic_ns(),
            hold=dict(state="unavailable", reason=cause, last=last.get("hold")),
            home=last.get("home"),
            last_follow_fault=last.get("last_follow_fault"),
        )

    def close(self, *, graceful: bool = True) -> None:
        if self.process is not None:
            if graceful and self.process.is_alive():
                try:
                    self.request("disconnect", timeout=2)
                except Exception:
                    pass
            if self.process is None:
                return  # request timeout already reaped and cleared the process.
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=2)
            self.process.close()
        if self.connection is not None:
            self.connection.close()
        for channel in (self.snapshots, self.targets):
            if channel is not None:
                channel.close()
                channel.cancel_join_thread()
        self.process = self.connection = self.snapshots = self.heartbeat = self.targets = None
        self.latest = dict(
            phase="disconnected",
            reason="",
            states={},
            targets={},
            monotonic_ns=0,
            hold=dict(state="inactive", followers={}, started_ns=0),
        )
