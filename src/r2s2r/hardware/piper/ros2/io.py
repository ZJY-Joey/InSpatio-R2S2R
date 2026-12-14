# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Device I/O and a wire-level simulator. Construction never opens any device."""

from __future__ import annotations

import math
import struct
import subprocess
import time

from r2s2r.hardware.piper._can_lock import CanLock

from .config import SIDES, Settings, discover_adapters, resolve_adapters
from .position import PositionBatchExpired, position_mode
from .protocol import (
    CONTROL,
    FEEDBACK,
    GRIP_STATE,
    GRIP_TARGET,
    JOINT_STATES,
    JOINT_TARGETS,
    MODE,
    MOTORS,
    STATUS,
    Event,
    SdkV2Decoder,
    reference_decode,
)

RX_IDS = frozenset((*CONTROL, *FEEDBACK))


class PollError(RuntimeError):
    """One or more ports failed during a poll; ``events`` holds what the others delivered."""

    def __init__(self, message: str, events: list) -> None:
        super().__init__(message)
        self.events = events


class SocketCanIO:
    """Existing UP/1 Mbps interfaces only; writes are restricted by operation and arm role."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.buses: dict = {}
        self.decoders: dict = {}
        self.ports: dict[str, str] = {}
        self.lock_file = None

    def connect(self) -> None:
        import json

        import can

        if self.buses:
            raise RuntimeError("already connected")
        # The lock the direct drivers take too (_can_lock.py); raises CanBusyError when held.
        self.lock_file = CanLock(self.settings.lock_path).acquire()
        try:
            self.ports = resolve_adapters(self.settings, discover_adapters())
            for role, port in self.ports.items():
                result = subprocess.run(
                    ["ip", "-details", "-json", "link", "show", port],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=True,
                )
                info = json.loads(result.stdout)[0]
                data = info.get("linkinfo", {}).get("info_data", {})
                if (
                    "UP" not in info.get("flags", [])
                    or data.get("bittiming", {}).get("bitrate") != 1_000_000
                    or data.get("state") != "ERROR-ACTIVE"
                ):
                    raise RuntimeError(f"{role}/{port}: require UP, 1 Mbps, ERROR-ACTIVE")
                self.decoders[role] = SdkV2Decoder()
                filters = [{"can_id": i, "can_mask": 0x7FF, "extended": False} for i in RX_IDS]
                self.buses[role] = can.Bus(
                    interface="socketcan",
                    channel=port,
                    can_filters=filters,
                    receive_own_messages=False,
                )
        except BaseException:
            self.close()
            raise

    def poll(self) -> list[tuple[str, Event]]:
        """Drain every port once. One failing port does not hide the other arms.

        Raises PollError naming each failed role; its ``events`` still carry the
        frames read from the healthy ports.
        """
        events: list[tuple[str, Event]] = []
        errors = []
        for role, bus in self.buses.items():
            try:
                self._drain(role, bus, events)
            except Exception as exc:
                errors.append(f"{role}/{self.ports.get(role, '?')}: {type(exc).__name__}: {exc}")
        # Process kernel receipt order across ports; packets queued in the future
        # cannot satisfy the health gate for an older target.
        events.sort(key=lambda item: item[1].received_ns)
        if errors:
            raise PollError("; ".join(errors), events)
        return events

    def _drain(self, role: str, bus, events: list[tuple[str, Event]]) -> None:
        # Bounded per-port drain; do not starve service commands or the other arm.
        for _ in range(16):
            msg = bus.recv(timeout=0)
            if msg is None:
                break
            if msg.is_error_frame:
                raise RuntimeError("CAN error frame")
            if not msg.is_rx or msg.is_extended_id or msg.is_remote_frame or msg.is_fd:
                continue  # Local CAN echoes are not device feedback.
            # A frame may have queued before the kernel RX filter was installed.
            if msg.arbitration_id not in RX_IDS:
                continue
            if not math.isfinite(msg.timestamp) or msg.timestamp <= 0:
                raise RuntimeError("invalid kernel RX timestamp")
            age = time.time_ns() - round(msg.timestamp * 1e9)
            if age < -5_000_000:
                raise RuntimeError("invalid kernel RX timestamp/wall clock jump")
            stamp = time.monotonic_ns() - max(0, age)
            try:
                event = self.decoders[role].decode(msg, stamp)
            except ValueError as exc:
                raise ValueError(
                    f"RX 0x{msg.arbitration_id:03x} DLC={msg.dlc} bytes={len(msg.data)}: {exc}"
                ) from exc
            events.append((role, event))

    def close(self) -> None:
        errors = []
        for bus in self.buses.values():
            try:
                bus.shutdown()
            except Exception as exc:
                errors.append(str(exc))
        self.buses.clear()
        self.decoders.clear()
        if self.lock_file is not None:
            self.lock_file.release()
            self.lock_file = None
        if errors:
            raise RuntimeError("CAN close failed: " + "; ".join(errors))

    def send(self, role: str, event: Event) -> int:
        """Write only the position controller's ordinary follower targets."""
        if not (self.settings.hardware_follow_enabled and self.settings.hardware_hold_enabled):
            raise RuntimeError("hardware follow requires both follow and hold enabled")
        if role not in ("left_follower", "right_follower"):
            raise RuntimeError("position targets can only be sent to followers")
        if event.can_id in JOINT_TARGETS:
            self._validate_joint_target(event)
            index = JOINT_TARGETS.index(event.can_id) * 2
            for value, (lo, hi) in zip(
                event.values, self.settings.joint_limits_mdeg[index : index + 2], strict=True
            ):
                if not lo <= value <= hi:
                    raise RuntimeError("joint target is outside configured limits")
        elif event.can_id == MODE and event in (
            position_mode(event.received_ns),
            position_mode(
                event.received_ns,
                self.settings.follow_motor_speed_pct,
                high_follow=self.settings.follow_high_follow,
            ),
        ):
            pass
        elif event.can_id == GRIP_TARGET and len(event.data) == 8:
            width, effort, enable, zero = struct.unpack(">iHBB", event.data)
            if (
                event.values != (width, enable, zero)
                or not 0 <= width <= self.settings.gripper_max_m * 1e6
                or (effort, enable, zero) != (500, 1, 0)
            ):
                raise RuntimeError("invalid position controller gripper target")
        else:
            raise RuntimeError("frame is not a supported follower position command")
        return self._send_fresh(role, event)

    def send_leader_home(self, role: str, *, restore: bool) -> int:
        """Piper SDK ReqMasterArmMoveToHome modes 1 and 0; never the combined mode."""
        if not self.settings.hardware_home_enabled or role not in ("left_leader", "right_leader"):
            raise RuntimeError("leader homing is not authorized for this role")
        mode = 0 if restore else 1
        payload = bytes((1, mode, mode, 0, 0, 0, 0, 0))
        return self._send_fresh(role, Event(0x191, payload, (), time.monotonic_ns()))

    def send_hold(self, role: str, event: Event) -> int:
        if not self.settings.hardware_hold_enabled:
            raise RuntimeError("hardware hold disabled")
        if role not in ("left_follower", "right_follower") or event.can_id not in JOINT_TARGETS:
            raise RuntimeError("hold only accepts follower joint targets")
        self._validate_joint_target(event)
        return self._send_fresh(role, event)

    @staticmethod
    def _validate_joint_target(event: Event) -> None:
        if len(event.data) != 8 or struct.unpack(">ii", event.data) != event.values:
            raise RuntimeError("invalid joint target frame")

    def _send_fresh(self, role: str, event: Event) -> int:
        import can

        now_ns = time.monotonic_ns()
        deadline_ns = event.received_ns + round(self.settings.source_max_age_s * 1e9)
        if event.tx_deadline_ns is not None:
            deadline_ns = min(deadline_ns, event.tx_deadline_ns)
        if not event.received_ns <= now_ns < deadline_ns:
            raise PositionBatchExpired(
                "source feedback is stale or from the future; no CAN send attempted"
            )
        timeout = min(self.settings.send_timeout_s, (deadline_ns - now_ns) / 1e9)
        self.buses[role].send(
            can.Message(arbitration_id=event.can_id, data=event.data, is_extended_id=False),
            timeout=timeout,
        )
        return time.monotonic_ns()


class SimulatedIO:
    """Synthetic leader inputs and a lag-free position follower, without CAN/SDK imports."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ports = {role: f"sim:{role}" for role in settings.roles}
        self.active = False
        self.last_tick = 0
        self.targets = {side: {} for side in SIDES}
        self.started = 0
        self.leaders_at_home = False
        self.leader_opening_um = 20_000

    def connect(self) -> None:
        self.active = True
        self.started = time.monotonic_ns()

    def home_leaders(self) -> None:
        self.leaders_at_home = True
        self.leader_opening_um = self.settings.command_open_max_um

    def poll(self) -> list[tuple[str, Event]]:
        now = time.monotonic_ns()
        if not self.active or now - self.last_tick < 10_000_000:
            return []
        self.last_tick = now
        events = []
        angle = 0
        if not self.leaders_at_home:
            angle = round(1000 * math.degrees(0.025 * math.sin((now - self.started) / 1e9)))
        joints = (angle, abs(angle), -abs(angle), 0, angle, -angle)
        for side, (closed, opened) in zip(SIDES, self.settings.handle_endpoints_um, strict=True):
            follower = f"{side}_follower"
            leader = f"{side}_leader"
            frames = [(follower, STATUS, bytes([1, 0, 1, 0, 0, 0, 0, 0]))]
            frames += [(follower, i, bytes([0, 0, 0, 0, 0, 0x40, 0, 0])) for i in MOTORS]
            for index, can_id in enumerate(JOINT_STATES):
                payload = self.targets[side].get(JOINT_TARGETS[index], struct.pack(">ii", 0, 0))
                frames.append((follower, can_id, payload))
            grip = self.targets[side].get(GRIP_TARGET, struct.pack(">iHBB", 20000, 0, 1, 0))
            frames.append((follower, GRIP_STATE, grip[:6] + bytes([0x40, 0])))
            frames.append((leader, MODE, bytes([1, 1, 30, 0xAD, 0, 0, 0, 0])))
            frames += [
                (leader, i, struct.pack(">ii", *joints[n * 2 : n * 2 + 2]))
                for n, i in enumerate(JOINT_TARGETS)
            ]
            # The simulator has a measured pose for the leader. A real leader may expose only
            # control targets; the read-only home check cannot treat them as measured feedback.
            frames += [
                (leader, i, struct.pack(">ii", *joints[n * 2 : n * 2 + 2]))
                for n, i in enumerate(JOINT_STATES)
            ]
            frames.append(
                (leader, GRIP_STATE, struct.pack(">iHBB", self.leader_opening_um, 0, 0x40, 0))
            )
            max_open_um = self.settings.command_open_max_um
            raw_grip = round(closed + (opened - closed) * self.leader_opening_um / max_open_um)
            frames.append((leader, GRIP_TARGET, struct.pack(">iHBB", raw_grip, 1000, 1, 0)))
            events.extend(
                (role, reference_decode(i, data, now))
                for role, i, data in frames
                if role in self.ports  # a followers-only station has no leaders
            )
        return events

    def send(self, role: str, event: Event) -> int:
        self.targets[role.split("_")[0]][event.can_id] = event.data
        return time.monotonic_ns()

    def close(self) -> None:
        self.active = False

    def send_hold(self, role: str, event: Event) -> int:
        if role not in ("left_follower", "right_follower") or event.can_id not in JOINT_TARGETS:
            raise RuntimeError("hold only accepts follower joint targets")
        return self.send(role, event)
