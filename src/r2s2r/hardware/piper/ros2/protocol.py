# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Canonical V2 events; real decoding uses the official SDK without opening an interface."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

MODE = 0x151
JOINT_TARGETS = (0x155, 0x156, 0x157)
GRIP_TARGET = 0x159
STATUS = 0x2A1
JOINT_STATES = (0x2A5, 0x2A6, 0x2A7)
GRIP_STATE = 0x2A8
MOTORS = tuple(range(0x261, 0x267))
TARGETS = (*JOINT_TARGETS, GRIP_TARGET)
FEEDBACK = (STATUS, *JOINT_STATES, GRIP_STATE, *MOTORS)
CONTROL = (MODE, *TARGETS)  # Never 0x150: it includes teaching/reset commands.
CONTROL_MODE_NAMES = {0: "STANDBY", 1: "CAN_CTRL", 2: "TEACHING_MODE"}
TEACH_STATUS_NAMES = {0: "DISABLED", 1: "START_RECORDING", 2: "STOP_RECORDING"}


@dataclass(frozen=True)
class Event:
    can_id: int
    data: bytes
    values: tuple[int, ...]
    received_ns: int
    tx_deadline_ns: int | None = None


def status_detail(event: Event) -> str:
    ctrl, arm, move, teach, error = event.values
    return (
        f"ctrl_mode={CONTROL_MODE_NAMES.get(ctrl, 'UNKNOWN')} (0x{ctrl:02x}), "
        f"move_mode={int(move)}, "
        f"teach_status={TEACH_STATUS_NAMES.get(teach, 'OTHER')} (0x{teach:02x}), "
        f"arm_status=0x{arm:02x}, error=0x{error:04x}"
    )


def reference_decode(can_id: int, data: bytes, received_ns: int) -> Event:
    """Wire fixtures for the simulator and SDK parity tests, not the real RX decoder."""
    if len(data) != 8 or can_id not in (*CONTROL, *FEEDBACK):
        raise ValueError("unsupported or malformed standard V2 frame")
    if can_id in (*JOINT_TARGETS, *JOINT_STATES):
        values = struct.unpack(">ii", data)
    elif can_id in (GRIP_TARGET, GRIP_STATE):
        values = (struct.unpack(">i", data[:4])[0], data[6], data[7])
    elif can_id == STATUS:
        values = (*data[:4], int.from_bytes(data[6:], "big"))
    elif can_id in MOTORS:
        values = (data[5],)
    else:
        values = tuple(data)
    return Event(can_id, bytes(data), values, received_ns)


class SdkV2Decoder:
    def __init__(self) -> None:
        from piper_sdk.piper_msgs.msg_v2 import PiperMessage
        from piper_sdk.protocol.protocol_v2 import C_PiperParserV2

        self.parser = C_PiperParserV2()
        self.message = PiperMessage()

    def decode(self, message, received_ns: int) -> Event:
        can_id, data = message.arbitration_id, bytes(message.data)
        if len(data) != 8 or can_id not in (*CONTROL, *FEEDBACK):
            raise ValueError("unsupported or malformed standard V2 frame")
        if not self.parser.DecodeMessage(message, self.message):
            raise ValueError(f"official SDK V2 rejected 0x{can_id:03x}")
        decoded = self.message
        if can_id in (*JOINT_STATES, *JOINT_TARGETS):
            ids = JOINT_STATES if can_id in JOINT_STATES else JOINT_TARGETS
            first = ids.index(can_id) * 2 + 1
            obj = decoded.arm_joint_feedback if can_id in JOINT_STATES else decoded.arm_joint_ctrl
            values = tuple(getattr(obj, f"joint_{j}") for j in (first, first + 1))
        elif can_id == GRIP_STATE:
            obj = decoded.gripper_feedback
            values = (obj.grippers_angle, obj.status_code, data[7])
        elif can_id == GRIP_TARGET:
            obj = decoded.arm_gripper_ctrl
            values = (obj.grippers_angle, obj.status_code, obj.set_zero)
        elif can_id == STATUS:
            obj = decoded.arm_status_msgs
            values = (obj.ctrl_mode, obj.arm_status, obj.mode_feed, obj.teach_status, obj.err_code)
        elif can_id in MOTORS:
            values = (getattr(decoded, f"arm_low_spd_feedback_{can_id - 0x260}").foc_status_code,)
        else:
            values = tuple(data)
        return Event(can_id, data, values, received_ns)


def qpos(events: dict[int, Event], ids: tuple[int, ...]) -> list[float] | None:
    if not all(can_id in events for can_id in ids):
        return None
    joints = [math.radians(v / 1000) for can_id in ids[:3] for v in events[can_id].values]
    return [*joints, events[ids[3]].values[0] * 1e-6]


def valid_mode(event: Event) -> bool:
    data = event.data
    return data[0] == 1 and data[1] == 1 and data[2] <= 100 and data[3] == 0xAD
