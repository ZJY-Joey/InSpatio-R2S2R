"""One PiPER arm over CAN through pyAgxArm (imported lazily): the reference ``StreamingArm``.

Implements `r2s2r.hardware.arm.StreamingArm` with PiPER's JS (high-follow) mode as the
stream and MOVE J as the hold. Hardware I/O only: the runtime (`r2s2r.real2sim.capture.js_motion`)
decides what is safe. This driver sends motion modes, JS joint targets and MOVE J holds. It has no
emergency stop, reset, enable or disable call, so none can be sent through it.

pyAgxArm specifics handled here:

- The firmware profile is resolved from the arm's own firmware report before the driver used
  for control is created.
- Automatic motion-mode switching before each ``move_*`` call is turned off: modes are set
  explicitly (``set_motion_mode``), once per entry or leave.
- The SDK returns silently when a send fails for lack of buffer space (ENOBUFS) or a downed
  network; such a failure is kept by its communication object as the last error. It is read
  after every command, and the interface's transmit drop and error counters are watched too.
- Its receiving socket gets a deep queue (``RECEIVE_BUFFER_BYTES``; the kernel caps it at
  ``net.core.rmem_max``), so a busy host does not lose feedback frames.
- Feedback timestamps are converted to wall-clock seconds, the runtime's clock.
"""

from __future__ import annotations

import socket
import time
from pathlib import Path

from r2s2r.hardware.arm import JointSample
from r2s2r.hardware.piper._can_lock import CanLock

DOF = 6  # PiPER joints 1-6; the gripper is not driven here
CAN_CONTROL = 1  # arm status ctrl_mode: CAN instruction control
MOVE_J = 1  # arm status mode_feedback: MOVE J; the arm reports it in JS too
RECEIVE_BUFFER_BYTES = 4 * 1024 * 1024
FIRMWARE_QUERIES = 3
TX_COUNTERS = ("tx_dropped", "tx_errors")


def sysfs_net(channel: str, name: str) -> int | None:
    path = Path("/sys/class/net") / channel / name
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


class PiperJsArm:
    def __init__(self, channel: str, *, interface: str = "socketcan", lock_path: str | None = None):
        self.channel, self.interface = channel, interface
        # The lock the ROS 2 station node takes too (_can_lock.py): never both at once.
        self._lock = CanLock(lock_path)
        self.robot = None
        self.info: dict = {}
        self._limits: list[tuple[float, float]] = []
        self._tx_base: dict[str, int | None] = {}
        self._clock_offset = 0.0
        self._problem: str | None = None

    # -- connection -------------------------------------------------------------------------
    def connect(self) -> dict:
        """Open the arm, read its firmware and set the SDK up; sends no motion command.

        Takes the shared PiPER CAN lock first; raises ``CanBusyError`` while the ROS 2 station node
        (or another program) holds it."""
        self._lock.acquire()
        try:
            return self._connect()
        except BaseException:
            self.close()
            raise

    def _connect(self) -> dict:
        from pyAgxArm import (
            AgxArmFactory,
            ArmModel,
            create_agx_arm_config,
            resolve_firmware_profile,
        )

        def open_arm(profile: str):
            cfg = create_agx_arm_config(
                robot=ArmModel.PIPER,
                firmeware_version=profile,
                channel=self.channel,
                interface=self.interface,
                # Loop sent frames back to other sockets of this PC, so that the independent CAN
                # log (can_log.py) records the commands too; the SDK's own socket still does not
                # receive its own frames.
                local_loopback=True,
            )
            robot = AgxArmFactory.create_arm(cfg)
            robot.connect()
            return robot, cfg

        robot, cfg = open_arm("default")
        firmware = None
        for _ in range(FIRMWARE_QUERIES):  # a query frame each; the reply can be missed
            firmware = robot.get_firmware(timeout=1.0, min_interval=0.0)
            if firmware and firmware.get("software_version"):
                break
        profile = None  # unknown: readable, but not fit for motion (``motion_ready``)
        if firmware and firmware.get("software_version"):
            profile = resolve_firmware_profile(ArmModel.PIPER, firmware["software_version"])
        if profile not in (None, "default"):
            robot.disconnect()
            robot, cfg = open_arm(profile)
        robot.set_auto_set_motion_mode_enabled(False)  # SDK setting only; nothing is sent
        robot.set_joint_limits_enabled(True)  # the SDK clamps commands to the limits as well
        self.robot = robot
        self._limits = [tuple(cfg["joint_limits"][f"joint{j}"]) for j in range(1, DOF + 1)]
        self.info = {
            "channel": self.channel,
            "firmware": firmware,
            "profile": profile,
            "limits_rad": self._limits,
            "receive_buffer_bytes": self._deepen_receive_buffer(),
            "tx_queue_len": sysfs_net(self.channel, "tx_queue_len"),
        }
        self._tx_base = {k: sysfs_net(self.channel, f"statistics/{k}") for k in TX_COUNTERS}
        self._clock_offset = self._find_clock_offset()
        self.info["timestamp_clock"] = "wall" if self._clock_offset == 0.0 else "monotonic"
        return self.info

    def _deepen_receive_buffer(self) -> int | None:
        """Deepen the SDK's receive queue; returns the size the kernel granted (None: no access)."""
        try:
            bus = self.robot._ctx.get_comm().recv_bus
            sock = bus.socket
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, RECEIVE_BUFFER_BYTES)
            return int(sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF))
        except Exception:  # an SDK without this layout: the default queue stays
            return None

    def _find_clock_offset(self, wait_s: float = 1.0) -> float:
        """0 if feedback timestamps are wall-clock seconds; the monotonic-to-wall offset if not."""
        end = time.monotonic() + wait_s
        msg = None
        while msg is None and time.monotonic() < end:
            msg = self.robot.get_joint_angles()
            time.sleep(0.01)
        if msg is None:
            raise RuntimeError(f"No joint feedback on {self.channel}")
        if abs(msg.timestamp - time.time()) < 5.0:
            return 0.0
        if abs(msg.timestamp - time.monotonic()) < 5.0:
            return time.time() - time.monotonic()
        raise RuntimeError("Joint feedback timestamps are neither wall-clock nor monotonic")

    def close(self) -> None:
        robot, self.robot = self.robot, None
        try:
            if robot is not None:
                robot.disconnect()
        finally:
            self._lock.release()

    # -- reading ----------------------------------------------------------------------------
    def read(self) -> JointSample | None:
        joints, status = self.robot.get_joint_angles(), self.robot.get_arm_status()
        if joints is None or status is None:
            return None
        m = status.msg
        err = getattr(m, "err_code", None)
        if err is None:
            err = getattr(getattr(m, "err_status", None), "err_code", 0)
        raw = {
            "ctrl_mode": int(m.ctrl_mode),
            "mode": int(m.mode_feedback),
            "arm_status": int(m.arm_status),
            "err_code": int(err or 0),
        }
        fault = None
        if raw["arm_status"] != 0 or raw["err_code"] != 0:
            fault = f"arm status {raw['arm_status']}, error code {raw['err_code']}"
        return JointSample(
            t=min(joints.timestamp, status.timestamp) + self._clock_offset,
            q=tuple(float(x) for x in joints.msg),
            # CAN instruction control in MOVE J, which the arm also reports while in JS
            controlled=raw["ctrl_mode"] == CAN_CONTROL and raw["mode"] == MOVE_J,
            fault=fault,
            status=raw,
        )

    def limits(self) -> list[tuple[float, float]]:
        return list(self._limits)

    def drives(self, wait_s: float = 2.0) -> list[dict | None]:
        """Each joint drive's low-speed state: enabled, and its fault flags (those set); None for
        a joint whose state has not arrived within ``wait_s``."""
        end = time.monotonic() + wait_s
        while True:
            states = [self.robot.get_driver_states(j) for j in range(1, DOF + 1)]
            if all(s is not None for s in states) or time.monotonic() > end:
                break
            time.sleep(0.05)
        out: list[dict | None] = []
        for s in states:
            if s is None:
                out.append(None)
                continue
            status = s.msg.foc_status
            flags = {k: v for k, v in vars(status).items() if isinstance(v, bool)}
            enabled = bool(flags.pop("driver_enable_status", False))
            out.append({"enabled": enabled, "faults": sorted(k for k, v in flags.items() if v)})
        return out

    def motion_ready(self, drives: list[dict | None] | None = None) -> list[str]:
        """Why this arm must not be moved (empty when it may): unknown firmware, or a joint drive
        not reporting, not enabled or reporting a fault. Nothing is sent to change it."""
        reasons = []
        if self.info.get("profile") is None:
            reasons.append(f"{self.channel}: firmware unknown (no reply to the query)")
        for j, d in enumerate(self.drives() if drives is None else drives, 1):
            if d is None:
                reasons.append(f"{self.channel} J{j}: no drive state")
            elif not d["enabled"]:
                reasons.append(f"{self.channel} J{j}: drive not enabled")
            elif d["faults"]:
                reasons.append(f"{self.channel} J{j}: drive faults {d['faults']}")
        return reasons

    # -- commands ---------------------------------------------------------------------------
    def _sent(self, what: str) -> None:
        error = self.robot.get_comm_error() if hasattr(self.robot, "get_comm_error") else None
        if error is not None and self._problem is None:
            self._problem = f"CAN send failed ({what}): {error!r}"

    def take_control(self, hold_speed_percent: int) -> None:
        """MOVE J at the current target (nothing moves): the arm enters CAN instruction control."""
        self.robot.set_speed_percent(int(hold_speed_percent))
        self._sent("speed")
        self.robot.set_motion_mode("j")
        self._sent("mode j")

    def enter_stream(self, q) -> None:
        self.robot.set_motion_mode("js")
        self._sent("mode js")
        self.robot.move_js([float(x) for x in q])
        self._sent("js target")

    def send_stream(self, q) -> None:
        self.robot.move_js([float(x) for x in q])
        self._sent("js target")

    def leave_stream(self, q) -> None:
        self.robot.set_motion_mode("j")
        self._sent("mode j")
        self.robot.move_j([float(x) for x in q])
        self._sent("hold target")

    def hold(self, q) -> None:
        self.robot.set_motion_mode("j")
        self._sent("mode j")
        self.robot.move_j([float(x) for x in q])
        self._sent("hold target")

    def comm_problem(self) -> str | None:
        if self._problem is not None:
            return self._problem
        for name, base in self._tx_base.items():
            now = sysfs_net(self.channel, f"statistics/{name}")
            if base is not None and now is not None and now > base:
                self._problem = f"{self.channel} {name} rose by {now - base}"
                return self._problem
        return None
