"""Hardware-free tests of authorization, timestamp provenance, failure and ownership."""

from __future__ import annotations

import dataclasses
import errno
import fcntl
import json
import math
import struct
import time
import types
from pathlib import Path

import pytest

from r2s2r.deploy.runtime.config import load_config
from r2s2r.hardware.piper.ros2 import io as device_io
from r2s2r.hardware.piper.ros2.config import Settings, load_settings, resolve_adapters
from r2s2r.hardware.piper.ros2.controller import FollowController, FollowError
from r2s2r.hardware.piper.ros2.io import SocketCanIO
from r2s2r.hardware.piper.ros2.position import (
    CommandInput,
    LeaderInput,
    Pose,
    PositionBatchExpired,
    position_frames,
    position_mode,
)
from r2s2r.hardware.piper.ros2.protocol import (
    CONTROL,
    GRIP_STATE,
    GRIP_TARGET,
    JOINT_STATES,
    JOINT_TARGETS,
    MODE,
    MOTORS,
    STATUS,
    SdkV2Decoder,
    reference_decode,
)
from r2s2r.hardware.piper.ros2.worker import WorkerClient

ROOT = Path(__file__).resolve().parents[4]
SETTINGS = ROOT / "src/r2s2r/hardware/piper/ros2/four_arm.yaml"


class Rig:
    def __init__(self, *, hardware=False, send_leader_home=None, **overrides):
        self.settings = dataclasses.replace(load_settings(SETTINGS), **overrides)
        self.now = 1_000_000_000
        self.writes = []
        self.fail_role = None

        def send(role, event):
            if role == self.fail_role:
                raise OSError(errno.ENOBUFS, "buffer full")
            self.writes.append((role, event))
            return self.now + 100

        self.control = FollowController(
            self.settings,
            send,
            clock_ns=lambda: self.now,
            hardware=hardware,
            send_hold=send if hardware else None,
            send_leader_home=send_leader_home,
        )

    def emit(self, role, can_id, data, *, received_ns=None):
        stamp = self.now if received_ns is None else received_ns
        self.control.observe(role, reference_decode(can_id, data, stamp), self.now)

    def populate(
        self,
        *,
        joint_mdeg=0,
        grip=20000,
        omit=None,
        leaders=("left", "right"),
        statuses=None,
        follower_grip=20000,
        follower_j2=None,
        follower_j3=0,
        leader_feedback=False,
        leader_j2=0,
    ):
        for side in ("left", "right"):
            follower, leader = f"{side}_follower", f"{side}_leader"
            self.emit(follower, STATUS, (statuses or {}).get(side, b"\x01\x00\x01" + bytes(5)))
            for can_id in MOTORS:
                self.emit(follower, can_id, bytes([0, 0, 0, 0, 0, 0x40, 0, 0]))
            for can_id in JOINT_STATES:
                pair = (0, 0)
                if can_id == JOINT_STATES[0]:
                    pair = (0, (follower_j2 or {}).get(side, 0))
                elif can_id == JOINT_STATES[1]:
                    pair = (follower_j3, 0)
                self.emit(follower, can_id, struct.pack(">ii", *pair))
            self.emit(follower, GRIP_STATE, struct.pack(">iHBB", follower_grip, 0, 0x40, 0))
            if side not in leaders:
                continue
            if leader_feedback:
                for can_id in JOINT_STATES:
                    self.emit(leader, can_id, bytes(8))
                self.emit(leader, GRIP_STATE, struct.pack(">iHBB", 70_000, 0, 0x40, 0))
            if omit != MODE:
                self.emit(leader, MODE, bytes([1, 1, 30, 0xAD, 0, 0, 0, 0]))
            for index, can_id in enumerate(JOINT_TARGETS):
                if can_id != omit:
                    self.emit(
                        leader,
                        can_id,
                        struct.pack(">ii", *((joint_mdeg, leader_j2) if index == 0 else (0, 0))),
                    )
            if omit != GRIP_TARGET:
                self.emit(leader, GRIP_TARGET, struct.pack(">iHBB", grip, 0, 1, 0))
        self.control.tick(self.now)

    def step(self, **kwargs):
        self.now += 20_000_000
        self.populate(**kwargs)

    def ready(self):
        self.control.connected()
        self.control.prepare(self.now)
        self.now += 1_000_000
        self.populate()
        assert self.control.phase == "ready"


def test_construction_does_not_open_devices_or_spawn(monkeypatch):
    def forbidden(*_a, **_kw):
        raise AssertionError("implicit device/process creation")

    monkeypatch.setattr(SocketCanIO, "connect", forbidden)
    monkeypatch.setattr(WorkerClient, "_launch", forbidden)
    settings = load_settings(SETTINGS)
    assert SocketCanIO(settings).buses == {}
    assert WorkerClient(settings, "socketcan").process is None
    assert FollowController(settings, forbidden).phase == "disconnected"


@pytest.mark.parametrize(
    "field,value",
    [
        ("feedback_timeout_s", 0),
        ("publish_hz", math.nan),
        ("send_timeout_s", 0.02),
        ("source_max_age_s", 0.1),
        ("follow_target_max_age_s", 0.16),
        ("follow_command_hz", 201),
        ("follow_command_hz", math.nan),
        ("follow_joint_speed_rad_s", 1.51),
        ("command_joint_speed_rad_s", 1.51),
        ("follow_motor_speed_pct", 100),
        ("follow_gripper_direct", "yes"),
        ("follow_high_follow", 1),
        ("initial_pose_threshold_deg", 6),
        ("hardware_follow_enabled", "false"),
        ("namespace", "/bad/"),
    ],
)
def test_invalid_settings_rejected(field, value):
    with pytest.raises(ValueError):
        dataclasses.replace(load_settings(SETTINGS), **{field: value})


def test_serial_identity_survives_enumeration_and_never_falls_back():
    settings = load_settings(SETTINGS)
    found = {f"can{9 - i}": serial for i, serial in enumerate(settings.adapters.values())}
    resolved = resolve_adapters(settings, found)
    assert resolved["left_leader"] == "can9"
    del found["can9"]
    with pytest.raises(ValueError, match="no canX fallback"):
        resolve_adapters(settings, found)
    found["can7"] = found["can6"]
    with pytest.raises(ValueError):
        resolve_adapters(settings, found)
    with pytest.raises(ValueError, match="distinct"):
        Settings(adapters=dict.fromkeys(settings.adapters, "duplicate"))


def test_no_send_during_connect_prepare_and_held_target_is_never_zero_filled():
    rig = Rig()
    rig.control.connected()
    rig.control.prepare(rig.now)
    rig.now += 1
    rig.populate(omit=GRIP_TARGET)
    assert rig.control.phase == "ready"
    rig.control.start(rig.now)
    rig.step(omit=GRIP_TARGET)
    assert rig.control.snapshot(rig.now)["targets"] == {"left": None, "right": None}
    assert rig.writes == []


def test_initial_joint_mismatch_prevents_join_without_transmitting():
    rig = Rig()
    rig.ready()
    rig.control.start(rig.now)
    rig.step(joint_mdeg=6000)
    assert rig.control.phase == "following"
    assert "joint mismatch" in rig.control.reason
    assert rig.writes == []


def test_state_and_kernel_accepted_action_have_different_provenance_and_units():
    rig = Rig()
    rig.ready()
    rig.control.start(rig.now)
    rig.step(joint_mdeg=1000, grip=80000)
    assert len(rig.writes) == 10  # Stage measured position before selecting ordinary MOVE_J.
    for start in (0, 5):
        assert [e.can_id for _, e in rig.writes[start : start + 5]] == [
            *JOINT_TARGETS,
            GRIP_TARGET,
            MODE,
        ]
        assert rig.writes[start + 4][1].data == bytes([1, 1, 10, 0xAD, 0, 0, 0, 0])
    assert all(v is None for v in rig.control.snapshot(rig.now)["targets"].values())
    rig.step(joint_mdeg=1000, grip=80000, omit=GRIP_TARGET)
    snap = rig.control.snapshot(rig.now + 100)
    assert snap["states"]["left_follower"]["qpos"] == [0.0] * 6 + [0.02]
    action = snap["targets"]["left"]
    assert action["qpos"][0] == pytest.approx(math.radians(0.229))
    assert action["qpos"][6] == pytest.approx(0.0204)
    assert action["source_ns"] == rig.now + 100
    assert action["source_component_ns"] == [rig.now] * 3 + [rig.now - 20_000_000]
    assert action["session"]
    assert action["semantics"] == "accepted_position_batch"


def test_direct_gripper_follow_and_stop_use_command_then_measured_opening():
    rig = Rig(
        hardware=True,
        hardware_follow_enabled=True,
        hardware_hold_enabled=True,
        follow_gripper_direct=True,
    )
    rig.ready()
    rig.control.start(rig.now)
    rig.step(grip=90_000, follower_grip=80_000)
    assert not any(event.can_id == GRIP_TARGET for _, event in rig.writes)
    for opening, endpoints in (
        (0.1, (100_700, 103_800)),
        (0.0, (-4700, -1000)),
    ):
        rig.now += 10_000_000
        for side, raw in zip(("left", "right"), endpoints, strict=True):
            rig.emit(f"{side}_leader", GRIP_TARGET, struct.pack(">iHBB", raw, 1000, 1, 0))
        rig.populate(omit=GRIP_TARGET, joint_mdeg=2000, follower_grip=80_000)
        for side, target in rig.control.snapshot(rig.now + 100)["targets"].items():
            assert target["qpos"][6] == pytest.approx(opening)
            assert target["qpos"][0] < math.radians(1)
            event = next(e for role, e in reversed(rig.writes) if role == f"{side}_follower")
            assert event.can_id == GRIP_TARGET
            assert struct.unpack(">iHBB", event.data) == (round(opening * 1e6), 500, 1, 0)

    count = len(rig.writes)
    rig.control.stop_motion()
    expected_writes = [
        (f"{side}_follower", cid)
        for side in ("left", "right")
        for cid in (*JOINT_TARGETS, GRIP_TARGET)
    ]
    assert [(role, event.can_id) for role, event in rig.writes[count:]] == expected_writes
    assert [e.values for _, e in rig.writes[count:] if e.can_id == GRIP_TARGET] == [
        (80_000, 1, 0),
        (80_000, 1, 0),
    ]
    for _ in range(30):
        rig.step(leaders=(), follower_grip=80_000)
    snapshot = rig.control.snapshot(rig.now)
    assert snapshot["hold"]["state"] == "feedback_stable"
    assert not any(snapshot["targets"].values())
    assert len(rig.writes) == count + 8


def test_direct_gripper_hold_does_not_send_grip_to_a_side_that_never_joined():
    rig = Rig(follow_gripper_direct=True)
    rig.control.connected()
    rig.control.prepare(rig.now)
    rig.step(leaders=())
    rig.control.start(rig.now)
    rig.step(leaders=("left",))
    rig.step(leaders=("left",))
    count = len(rig.writes)
    rig.control.stop_motion()
    frames = [(role, e.can_id) for role, e in rig.writes[count:]]
    assert ("left_follower", GRIP_TARGET) in frames
    assert ("right_follower", GRIP_TARGET) not in frames
    assert ("right_follower", JOINT_TARGETS[-1]) in frames


@pytest.mark.parametrize(
    "speed,hz,period_ns,step_mdeg",
    [(0.6, 100, 10_000_000, 343), (0.6, 200, 5_000_000, 171), (1.5, 100, 10_000_000, 859)],
)
def test_station_follow_caps_batch_rate_and_respects_the_configured_joint_limit(
    speed,
    hz,
    period_ns,
    step_mdeg,
):
    rig = Rig(follow_joint_speed_rad_s=speed, follow_motor_speed_pct=30, follow_command_hz=hz)
    rig.ready()
    rig.control.start(rig.now)
    rig.now += period_ns
    rig.populate(joint_mdeg=3000)
    assert [event.data for _, event in rig.writes if event.can_id == MODE] == [
        bytes((1, 1, 30, 0xAD, 0, 0, 0, 0)),
    ] * 2
    assert not any(rig.control.snapshot(rig.now)["targets"].values())
    for batch in range(1, 4):
        count = len(rig.writes)
        rig.now += period_ns - 1
        rig.populate(leaders=())
        assert len(rig.writes) == count
        rig.now += 1
        rig.populate(joint_mdeg=3000, leaders=())
        for target in rig.control.snapshot(rig.now + 100)["targets"].values():
            assert target["qpos"][0] == pytest.approx(math.radians(batch * step_mdeg / 1000))
    assert rig.control.accepted_sequence == {"left": 3, "right": 3}
    count = len(rig.writes)
    rig.now += 50_000_000
    rig.populate(leaders=())
    assert len(rig.writes) == count  # No move from a stale leader, even at the faster setting.


def test_send_rejection_latches_both_arms_and_never_retries():
    rig = Rig()
    rig.ready()
    rig.control.start(rig.now)
    rig.step()
    rig.fail_role = "right_follower"
    rig.step()
    assert len(rig.writes) == 17  # Staging, left action, and separate healthy-side hold.
    assert [event.can_id for _, event in rig.writes[-3:]] == list(JOINT_TARGETS)
    assert rig.control.phase == "fault"
    assert rig.control.snapshot(rig.now)["targets"] == {"left": None, "right": None}
    assert rig.control.accepted_sequence == {"left": 1, "right": 0}
    rig.populate()
    assert len(rig.writes) == 17
    assert rig.control.phase == "fault"


@pytest.mark.parametrize(
    "can_id,data",
    [
        (STATUS, bytes([1, 0, 1, 0, 0, 0, 0, 1])),
        (STATUS, bytes([2, 0, 1, 0, 0, 0, 0, 0])),
        (MOTORS[0], bytes(8)),
        (MOTORS[0], bytes([0, 0, 0, 0, 0, 0x41, 0, 0])),
        (GRIP_STATE, struct.pack(">iHBB", 20000, 0, 1, 0)),
    ],
)
def test_one_follower_fault_stops_both_before_more_targets(can_id, data):
    rig = Rig()
    rig.ready()
    rig.control.start(rig.now)
    rig.step()
    count = len(rig.writes)
    rig.now += 1_000_000
    rig.emit("right_follower", can_id, data)
    rig.control.tick(rig.now)
    assert rig.control.phase == "fault"
    holds = rig.writes[count:]
    assert len(holds) == (6 if can_id == GRIP_STATE else 3)
    assert all(event.can_id in JOINT_TARGETS and event.values == (0, 0) for _, event in holds)
    if can_id != GRIP_STATE:
        assert all(role == "left_follower" for role, _ in holds)


def test_source_age_gate_rejects_queued_targets_and_feedback_timeout_latches():
    rig = Rig()
    rig.ready()
    rig.control.start(rig.now)
    rig.step()
    rig.step()
    count = len(rig.writes)
    old = rig.now
    rig.now += 70_000_000
    rig.emit("left_leader", JOINT_TARGETS[0], struct.pack(">ii", 0, 0), received_ns=old)
    rig.control.tick(rig.now)
    assert rig.control.phase == "following"
    assert not any(rig.control.snapshot(rig.now)["targets"].values())
    assert len(rig.writes) == count
    rig2 = Rig()
    rig2.ready()
    rig2.control.start(rig2.now)
    rig2.now += 160_000_000
    rig2.control.tick(rig2.now)
    assert rig2.control.phase == "fault"


def test_invalid_mode_or_gripper_zeroing_is_not_forwarded():
    for can_id, data in [(MODE, bytes(8)), (GRIP_TARGET, struct.pack(">iHBB", 20000, 0, 1, 1))]:
        rig = Rig()
        rig.ready()
        rig.control.start(rig.now)
        rig.step()
        count = len(rig.writes)
        rig.emit("left_leader", can_id, data)
        assert rig.control.phase == "fault"
        assert len(rig.writes) == count + 6
        assert all(e.can_id in JOINT_TARGETS and e.values == (0, 0) for _, e in rig.writes[count:])


def test_initial_batch_rechecks_time_between_writes():
    rig = Rig()
    rig.ready()
    original_send = rig.control.send

    def slow_send(role, event):
        stamp = original_send(role, event)
        rig.now += 30_000_000
        return stamp

    rig.control.send = slow_send
    rig.control.start(rig.now)
    rig.step()
    assert len(rig.writes) == 2  # Only two pairs before expiration; mode was never sent.
    assert all(e.can_id in JOINT_TARGETS for _, e in rig.writes)
    assert rig.control.phase == "fault"


@pytest.mark.parametrize("accepted_frames", [0, 1])
def test_follow_batch_deadline_preserves_other_side_only_before_any_write(accepted_frames):
    rig = Rig()
    rig.ready()
    rig.control.start(rig.now)
    rig.step()  # Both sides stage measured poses.
    count = len(rig.writes)
    send = rig.control.send
    assert send is not None
    left_writes = 0

    def expire_left(role, event):
        nonlocal left_writes
        if role == "left_follower":
            if left_writes == accepted_frames:
                raise PositionBatchExpired("deadline passed before CAN send")
            left_writes += 1
        return send(role, event)

    rig.control.send = expire_left
    rig.step(joint_mdeg=500)
    snapshot = rig.control.snapshot(rig.now + 100)
    assert snapshot["targets"]["left"] is None
    assert left_writes == accepted_frames
    if accepted_frames == 0:
        assert snapshot["phase"] == "following"
        assert snapshot["targets"]["right"] is not None
        assert all(role == "right_follower" for role, _ in rig.writes[count:])
        rig.control.send = send
        rig.step(joint_mdeg=600)
        assert all(rig.control.snapshot(rig.now + 100)["targets"].values())
    else:
        assert snapshot["phase"] == "fault"
        assert not any(snapshot["targets"].values())
        fault = snapshot["last_follow_fault"]
        assert "left: position batch expired after 1/4 frames" in fault["reason"]
        hold_frames = rig.writes[count + accepted_frames :]
        assert len(hold_frames) == 6
        assert all(event.can_id in JOINT_TARGETS for _, event in hold_frames)
        for _ in range(30):
            rig.step(leaders=())
        rig.control.prepare(rig.now)
        assert rig.control.snapshot(rig.now)["last_follow_fault"] == fault


def test_follow_continuity_uses_complete_source_with_original_timestamp_until_deadline():
    rig = Rig(follow_target_max_age_s=0.12)
    rig.ready()
    rig.control.start(rig.now)
    rig.step()
    rig.step(joint_mdeg=4200)
    source_ns = rig.now
    for _ in range(5):  # The previous 50 ms rule would have stopped between joint cycles.
        rig.step(joint_mdeg=4200, leaders=("right",))
    snapshot = rig.control.snapshot(rig.now + 100)
    assert snapshot["targets"]["left"]["source_component_ns"] == [source_ns] * 4
    assert snapshot["targets"]["left"]["source_ns"] == rig.now + 100
    assert snapshot["targets"]["left"]["qpos"][0] > 0
    count = len(rig.writes)
    rig.step(leaders=("right",))
    assert rig.control.snapshot(rig.now + 100)["targets"]["left"] is None
    assert all(role == "right_follower" for role, _ in rig.writes[count:])


def test_socketcan_rejects_expired_target_even_with_fresh_write_authorization(monkeypatch):
    pytest.importorskip("can")
    backend = SocketCanIO(load_settings(SETTINGS))
    now = 1_000_000_000
    monkeypatch.setattr(device_io.time, "monotonic_ns", lambda: now)
    frame = reference_decode(JOINT_TARGETS[0], bytes(8), now - 100)
    frame = dataclasses.replace(frame, tx_deadline_ns=now)
    with pytest.raises(PositionBatchExpired):
        backend._send_fresh("left_follower", frame)


def test_incomplete_leader_pauses_only_its_side_and_can_rejoin_without_mode_switch():
    rig = Rig()
    rig.ready()
    rig.control.start(rig.now)
    rig.step()
    rig.step()
    for _ in range(27):
        rig.now += 20_000_000
        for cid in JOINT_TARGETS[1:]:
            rig.emit("right_leader", cid, bytes(8))
        rig.populate(leaders=("left",))
    snap = rig.control.snapshot(rig.now)
    assert snap["phase"] == "following" and snap["active_sides"] == ["left"]
    assert snap["targets"]["left"] and snap["targets"]["right"] is None
    count = len(rig.writes)
    rig.step(joint_mdeg=6000)
    rig.step(joint_mdeg=6000)
    assert rig.control.snapshot(rig.now)["active_sides"] == ["left", "right"]
    rejoin = [e for role, e in rig.writes[count:] if role == "right_follower"]
    assert [e.can_id for e in rejoin] == [*JOINT_TARGETS, *JOINT_TARGETS, GRIP_TARGET]


def test_stop_revokes_session_and_reprepare_rejects_old_leader_packets():
    rig = Rig()
    rig.ready()
    rig.control.start(rig.now)
    rig.step()
    old_session = rig.control.session
    old_time = rig.now
    count = len(rig.writes)
    rig.control.stop()
    rig.populate()
    assert len(rig.writes) == count + 6
    assert all(e.can_id in JOINT_TARGETS for _, e in rig.writes[count:])
    assert not rig.control.session
    assert rig.control.snapshot(rig.now)["targets"]["left"] is None
    with pytest.raises(FollowError, match="stable hold feedback"):
        rig.control.prepare(rig.now)
    for _ in range(30):
        rig.step()
    assert rig.control.snapshot(rig.now)["hold"]["state"] == "feedback_stable"
    rig.now += 1_000_000
    rig.control.prepare(rig.now)
    for cid in JOINT_TARGETS:
        rig.emit("left_leader", cid, bytes(8), received_ns=old_time)
    rig.populate(leaders=())
    rig.control.start(rig.now)
    assert rig.control.session != old_session
    rig.step(leaders=())
    assert len(rig.writes) == count + 6


def test_hardware_tx_is_separately_disabled_even_when_ready():
    rig = Rig()
    rig.ready()
    rig.control.hardware = True
    with pytest.raises(FollowError, match="hardware TX disabled"):
        rig.control.start(rig.now)
    assert rig.writes == []


def test_socketcan_partial_open_failure_closes_buses_and_releases_shared_lock(
    monkeypatch, tmp_path
):
    can = pytest.importorskip("can")
    settings = dataclasses.replace(load_settings(SETTINGS), lock_path=str(tmp_path / "owner.lock"))
    monkeypatch.setattr(
        device_io,
        "discover_adapters",
        lambda: {f"can{i}": serial for i, serial in enumerate(settings.adapters.values())},
    )
    info = [
        {
            "flags": ["UP"],
            "linkinfo": {
                "info_data": {"bittiming": {"bitrate": 1_000_000}, "state": "ERROR-ACTIVE"}
            },
        }
    ]
    monkeypatch.setattr(
        device_io.subprocess, "run", lambda *a, **kw: types.SimpleNamespace(stdout=json.dumps(info))
    )
    monkeypatch.setattr(device_io, "SdkV2Decoder", object)
    opened = []

    class FakeBus:
        def __init__(self, **kwargs):
            if opened:
                raise OSError("second interface disconnected")
            self.closed = False
            opened.append(self)

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr(can, "Bus", FakeBus)
    backend = SocketCanIO(settings)
    with pytest.raises(OSError, match="disconnected"):
        backend.connect()
    assert opened[0].closed
    assert not backend.buses and backend.lock_file is None
    with Path(settings.lock_path).open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_socketcan_shared_lock_excludes_old_control_process(monkeypatch, tmp_path):
    pytest.importorskip("can")
    settings = dataclasses.replace(load_settings(SETTINGS), lock_path=str(tmp_path / "owner.lock"))

    def forbidden():
        raise AssertionError("must not inspect/open devices when another owner holds the lock")

    monkeypatch.setattr(device_io, "discover_adapters", forbidden)
    with Path(settings.lock_path).open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        backend = SocketCanIO(settings)
        with pytest.raises(BlockingIOError):
            backend.connect()
        assert backend.lock_file is None


def test_socketcan_rejects_local_echoes_and_frames_outside_rx_filters():
    can = pytest.importorskip("can")
    backend = SocketCanIO(load_settings(SETTINGS))
    role = "left_follower"
    now = time.time()
    frames = iter(
        (
            can.Message(arbitration_id=0x251, data=bytes(8), timestamp=now, is_extended_id=False),
            can.Message(
                arbitration_id=JOINT_TARGETS[0],
                data=bytes(8),
                timestamp=now,
                is_extended_id=False,
                is_rx=False,
            ),
            can.Message(arbitration_id=STATUS, data=bytes(8), timestamp=now, is_extended_id=False),
        )
    )
    backend.buses[role] = types.SimpleNamespace(recv=lambda timeout: next(frames, None))
    backend.decoders[role] = types.SimpleNamespace(
        decode=lambda frame, stamp: reference_decode(frame.arbitration_id, frame.data, stamp)
    )
    assert [(name, event.can_id) for name, event in backend.poll()] == [(role, STATUS)]


def test_socketcan_position_writer_limits_scope_and_preserves_handle_provenance(monkeypatch):
    settings = load_settings(SETTINGS)
    now = time.monotonic_ns()
    joint = reference_decode(JOINT_TARGETS[0], bytes(8), now)
    for follow, hold in ((False, False), (True, False), (False, True)):
        backend = SocketCanIO(
            dataclasses.replace(
                settings, hardware_follow_enabled=follow, hardware_hold_enabled=hold
            )
        )
        with pytest.raises(RuntimeError, match="requires both"):
            backend.send("left_follower", joint)

    rig = Rig(hardware_follow_enabled=True, hardware_hold_enabled=True, follow_motor_speed_pct=30)
    backend = SocketCanIO(rig.settings)

    def record(role, event):
        assert 0 <= rig.now - event.received_ns <= 50_000_000
        rig.writes.append((role, event))
        return rig.now + len(rig.writes)

    monkeypatch.setattr(backend, "_send_fresh", record)
    rig.control = FollowController(
        rig.settings,
        backend.send,
        hardware=True,
        send_hold=backend.send_hold,
        clock_ns=lambda: rig.now,
    )
    with pytest.raises(RuntimeError, match="only be sent to followers"):
        backend.send("left_leader", joint)
    with pytest.raises(RuntimeError, match="outside configured limits"):
        backend.send(
            "left_follower", reference_decode(JOINT_TARGETS[0], struct.pack(">ii", 150001, 0), now)
        )
    with pytest.raises(RuntimeError, match="not a supported"):
        backend.send("right_follower", reference_decode(STATUS, bytes(8), now))
    with pytest.raises(RuntimeError, match="not a supported"):
        backend.send("right_follower", position_mode(now, 100))
    with pytest.raises(RuntimeError, match="invalid.*gripper target"):
        backend.send(
            "right_follower",
            reference_decode(GRIP_TARGET, struct.pack(">iHBB", 20000, 500, 0, 0), now),
        )
    assert not rig.writes

    rig.ready()
    rig.control.start(rig.now)
    grip_time = rig.now
    for _ in range(5):
        rig.step(omit=GRIP_TARGET)
    targets = rig.control.snapshot(rig.now)["targets"]
    assert all(sample["source_component_ns"][3] == grip_time for sample in targets.values())
    for role in ("left_follower", "right_follower"):
        assert [event.can_id for destination, event in rig.writes if destination == role][:4] == [
            *JOINT_TARGETS,
            MODE,
        ]

    rig.writes.clear()
    rig.control.stop_motion()
    snapshot = rig.control.snapshot(rig.now)
    assert not snapshot["session"] and not any(snapshot["targets"].values())
    assert {(role, event.can_id) for role, event in rig.writes} == {
        (role, cid) for role in ("left_follower", "right_follower") for cid in JOINT_TARGETS
    }
    assert len(rig.writes) == 6
    assert snapshot["hold"]["state"] == "requested"
    for _ in range(30):
        rig.step()
    assert len(rig.writes) == 6
    assert rig.control.snapshot(rig.now)["hold"]["state"] == "feedback_stable"


def test_future_timestamp_and_prepare_timeout_do_not_authorize_following():
    rig = Rig()
    rig.ready()
    rig.emit("left_leader", MODE, bytes([1, 1, 30, 0xAD, 0, 0, 0, 0]), received_ns=rig.now + 1)
    assert rig.control.phase == "fault" and rig.writes == []
    rig.control.prepare(rig.now)
    rig.now += 4_000_000_000
    rig.control.tick(rig.now)
    assert rig.control.phase == "fault" and rig.writes == []


def test_healthy_standby_times_out_without_fault_and_requires_fresh_prepare():
    rig = Rig()
    rig.control.connected()
    rig.control.prepare(rig.now)
    standby = bytes([0, 0, 1, 2, 0, 0, 0, 0])
    rig.step(statuses={"left": standby})
    assert rig.control.phase == "preparing"
    rig.now += 4_000_000_000
    rig.populate(statuses={"left": standby})
    assert rig.control.phase == "not_ready"
    assert "left: ctrl_mode=STANDBY (0x00)" in rig.control.reason
    assert "right:" not in rig.control.reason

    rig.step()  # A different process changing the mode cannot authorize a session.
    with pytest.raises(FollowError, match="not_ready.*left: ctrl_mode=STANDBY"):
        rig.control.start(rig.now)
    assert rig.control.session == "" and rig.writes == []

    rig.control.prepare(rig.now)
    rig.control.tick(rig.now)
    assert rig.control.phase == "preparing"
    rig.step()
    assert rig.control.phase == "ready" and rig.writes == []


def test_standby_on_one_side_does_not_mask_other_follower_error():
    rig = Rig()
    rig.control.connected()
    rig.control.prepare(rig.now)
    rig.now += 4_000_000_000
    rig.populate(
        statuses={
            "left": bytes([0, 0, 1, 2, 0, 0, 0, 0]),
            "right": bytes([1, 0, 1, 2, 0, 0, 0, 1]),
        }
    )
    assert rig.control.phase == "fault"
    assert "right:" in rig.control.reason and "0x0001" in rig.control.reason
    assert rig.writes == []


def test_start_rechecks_mode_after_readiness_without_transmitting():
    rig = Rig()
    rig.ready()
    rig.emit("left_follower", STATUS, bytes([0, 0, 1, 2, 0, 0, 0, 0]))
    with pytest.raises(FollowError, match="left: ctrl_mode=STANDBY"):
        rig.control.start(rig.now)
    rig.control.tick(rig.now)
    assert rig.control.phase == "not_ready" and rig.writes == []


def test_teaching_mode_and_pose_outside_configured_limits_are_both_reported():
    rig = Rig()
    rig.ready()
    rig.emit("left_follower", STATUS, bytes([2, 0, 1, 2, 0, 0, 0, 0]))
    rig.emit("left_follower", JOINT_STATES[0], struct.pack(">ii", 0, -36))
    rig.control.tick(rig.now)
    assert rig.control.phase == "not_ready"
    assert (
        "left: ctrl_mode=TEACHING_MODE (0x02), move_mode=1, teach_status=STOP_RECORDING (0x02)"
        in rig.control.reason
    )
    assert "joint 2 outside configured limits: -36 not in [0, 180000] mdeg" in rig.control.reason
    assert rig.writes == []


def test_home_all_requires_new_measured_arrival_and_does_not_start_following():
    rig = Rig(follow_gripper_direct=True, gripper_open_max_m=0.07)
    rig.control.connected()
    rig.control.home_all(rig.now)
    job = rig.control.snapshot(rig.now)["home"]
    assert job == {"id": rig.now, "state": "homing"}
    rig.control.tick(rig.now)
    assert rig.control.phase == "homing" and rig.writes == []
    for _ in range(16):
        rig.step(follower_grip=65_000)
    assert rig.control.phase == "homing"
    assert "follower: gripper_outside_home_tolerance" in rig.control.reason
    assert rig.control.session == ""
    assert rig.control.snapshot(rig.now)["targets"] == {"left": None, "right": None}
    for side in ("left", "right"):
        grip_targets = [
            e.values[0]
            for role, e in rig.writes
            if role == f"{side}_follower" and e.can_id == GRIP_TARGET
        ]
        assert grip_targets[-1] == 70_000
        assert all(
            0 < b - a <= 400 for a, b in zip(grip_targets[:-1], grip_targets[1:], strict=True)
        )
    count = len(rig.writes)
    assert rig.control.check_home(rig.now) == {
        "left_leader": "no_fresh_position_feedback",
        "right_leader": "no_fresh_position_feedback",
        "left_follower": "gripper_outside_home_tolerance",
        "right_follower": "gripper_outside_home_tolerance",
    }
    rig.step(follower_grip=70_000)
    assert rig.control.check_home(rig.now)["left_follower"] == "at_home"
    assert rig.control.phase == "homing" and "leader: no_fresh" in rig.control.reason
    for _ in range(30):
        rig.step(follower_grip=70_000, leader_feedback=True)
    assert rig.control.phase == "connected"
    assert "home confirmed for all four simulated arms" in rig.control.reason
    assert rig.control.snapshot(rig.now)["home"] == dict(
        job, state="confirmed", reason=rig.control.reason
    )
    assert rig.control.session == ""
    assert len(rig.writes) == count


def test_stuck_gripper_does_not_complete_home_and_is_reported_at_timeout():
    rig = Rig()
    rig.control.connected()
    rig.control.home_all(rig.now)
    for _ in range(16):
        rig.step(follower_grip=65_000, leader_feedback=True)
    rig.now += 40_000_000_000
    rig.populate(follower_grip=65_000, leader_feedback=True)
    assert rig.control.phase == "fault"
    assert "home timed out" in rig.control.reason
    assert rig.control.snapshot(rig.now)["home"]["state"] == "failed"
    assert "left_follower: gripper_outside_home_tolerance" in rig.control.reason
    assert "right_follower: gripper_outside_home_tolerance" in rig.control.reason


def test_stop_cancels_home_and_does_not_resume_on_fresh_traffic():
    rig = Rig()
    rig.control.connected()
    rig.control.home_all(rig.now)
    rig.step()
    assert rig.control.phase == "homing"
    count = len(rig.writes)
    rig.control.stop()
    assert rig.control.phase == "connected"
    assert rig.control.snapshot(rig.now)["home"]["state"] == "stopped"
    with pytest.raises(FollowError, match="hold is not confirmed"):
        rig.control.home_all(rig.now)
    holds = rig.writes[count:]
    assert len(holds) == 6 and all(e.can_id in JOINT_TARGETS for _, e in holds)
    count = len(rig.writes)
    rig.step()
    assert len(rig.writes) == count and rig.control.session == ""


@pytest.mark.parametrize(
    "outcome",
    [
        "completed",
        "still_teaching",
        "one_mode_stuck",
        "hold_target_stuck",
        "stopped",
    ],
)
def test_home_all_detects_ended_teaching_and_switches_both_before_moving(outcome):
    leader_writes = []

    def leader_home(role, *, restore):
        leader_writes.append((role, restore))
        return rig.now + 100

    rig = Rig(
        hardware=True,
        send_leader_home=leader_home,
        hardware_follow_enabled=True,
        hardware_hold_enabled=True,
        hardware_home_enabled=True,
    )
    rig.control.connected()
    rig.control.home_all(rig.now)
    ended = bytes((2, 0, 0, 2, 0, 0, 0, 0))
    active = bytes((2, 0, 1, 1, 0, 0, 0, 0))
    ready = bytes((1, 0, 1, 2, 0, 0, 0, 0))
    statuses = {"left": ended, "right": active if outcome == "still_teaching" else ended}
    j2 = {"left": -440, "right": -750}  # Both past the zero limit: staged at zero.
    for _ in range(15):
        rig.step(
            follower_j2=j2, follower_j3=-600, follower_grip=100_000, statuses=statuses, leaders=()
        )
    assert not leader_writes
    if outcome == "still_teaching":
        assert not rig.writes
        assert rig.control.home["state"] == "failed"
        assert "START_RECORDING" in rig.control.reason
        return
    assert [(role, event.can_id) for role, event in rig.writes] == [
        *((f"{side}_follower", can_id) for side in ("left", "right") for can_id in JOINT_TARGETS),
        ("left_follower", MODE),
        ("right_follower", MODE),
    ]
    for offset in (0, 3):
        assert rig.writes[offset][1].values == (0, 0)
        assert rig.writes[offset + 1][1].values == (-600, 0)
    device = rig.control.snapshot(rig.now)["devices"]["left_follower"]
    assert (device["mode"], device["teach_status"]) == ("TEACHING_MODE", "STOP_RECORDING")
    statuses = {"left": ready, "right": ended if outcome == "one_mode_stuck" else ready}
    # Reproduce a drive that ignores staged targets until it is in CAN/MOVE_J.
    # It reports its initial position until the post-switch batch reaches it.
    rig.step(follower_grip=100_000, follower_j2=j2, follower_j3=-600, statuses=statuses, leaders=())
    takeover = rig.control.home["takeover"]
    assert not leader_writes
    if outcome == "one_mode_stuck":
        assert len(rig.writes) == 8
    else:
        staged = [(role, event.can_id, event.data) for role, event in rig.writes[:6]]
        assert [(role, event.can_id, event.data) for role, event in rig.writes[8:]] == staged
        assert takeover["hold_batches"] == 1
        assert takeover["followers"]["left"]["waiting_for"] == [
            "post_hold_feedback",
            "joint_target",
        ]
    count = len(rig.writes)
    if outcome == "stopped":
        rig.control.stop_motion()
        assert rig.control.home["state"] == "stopped" and takeover["state"] == "stopped"
        assert [event.can_id for _, event in rig.writes[count:]] == list(JOINT_TARGETS) * 2
        stop_count = len(rig.writes)
        rig.step(follower_grip=100_000, follower_j3=-600, statuses=statuses, leaders=())
        assert len(rig.writes) == stop_count and not leader_writes
        assert rig.control.motion_stopped
        return
    if outcome in ("one_mode_stuck", "hold_target_stuck"):
        for _ in range(110):
            rig.step(
                follower_grip=100_000,
                follower_j3=-600,
                follower_j2=j2 if outcome == "one_mode_stuck" else {"left": j2["left"]},
                statuses=statuses,
                leaders=(),
            )
        assert rig.control.home["state"] == "failed"
        assert "did not stabilize after takeover" in rig.control.reason
        assert takeover["state"] == "failed" and not leader_writes
        if outcome == "one_mode_stuck":
            assert "CAN/MOVE_J" in takeover["followers"]["right"]["waiting_for"]
            assert "hold_batches" not in takeover
        else:
            assert takeover["followers"]["left"]["waiting_for"] == ["joint_target"]
            assert takeover["followers"]["left"]["joint_error_mdeg"][1] == j2["left"]
            assert takeover["followers"]["right"]["waiting_for"] == []
        return
    for _ in range(500):
        # The fixture follows the bounded return target after mode confirmation.
        rig.step(
            follower_grip=100_000,
            statuses=statuses,
            leaders=(),
            follower_j3=0 if leader_writes else -600,
            follower_j2=None if leader_writes else {"left": -180},
        )
        if rig.control.home["state"] != "homing":
            break
    assert rig.control.home["state"] == "completed"
    assert leader_writes == [
        ("left_leader", False),
        ("right_leader", False),
        ("left_leader", True),
        ("right_leader", True),
    ]


def test_hardware_home_after_faster_follow_selects_slow_mode_with_measured_targets():
    rig = Rig(
        hardware=True,
        send_leader_home=lambda role, restore: rig.now + 100,
        hardware_follow_enabled=True,
        hardware_hold_enabled=True,
        hardware_home_enabled=True,
        follow_joint_speed_rad_s=0.6,
        follow_motor_speed_pct=30,
    )
    rig.control.connected()
    rig.control.home_all(rig.now)
    rig.step(follower_j3=-30_000, follower_grip=100_000, leaders=())
    for role in ("left_follower", "right_follower"):
        frames = [event for dest, event in rig.writes if dest == role]
        assert [event.can_id for event in frames] == [*JOINT_TARGETS, GRIP_TARGET, MODE]
        assert frames[1].values == (-30_000, 0)
        assert frames[-1] == position_mode(rig.now)
    rig.writes.clear()
    rig.step(follower_j3=-30_000, follower_grip=100_000, leaders=())
    next_j3 = [event.values[0] for _, event in rig.writes if event.can_id == JOINT_TARGETS[1]]
    assert next_j3 == [-29_829, -29_829]  # Still limited to the 0.15 rad/s home ramp.


def test_hardware_home_is_rejected_even_when_motion_is_requested():
    rig = Rig(hardware_follow_enabled=True, hardware_hold_enabled=True)
    rig.control.hardware = True
    rig.control.connected()
    with pytest.raises(FollowError, match="not enabled for this station"):
        rig.control.home_all(rig.now)
    assert rig.control.phase == "connected" and rig.writes == []


@pytest.mark.parametrize(
    "result", ["completed", "confirmed", "stopped", "timeout", "restore_failed", "leader_off_home"]
)
def test_hardware_home_verifies_followers_and_reads_available_leader_feedback(result):
    commands = []

    def leader_home(role, *, restore):
        commands.append((role, restore))
        if result == "restore_failed" and role == "left_leader" and restore:
            raise OSError("write failed")
        return rig.now + 100

    rig = Rig(
        hardware=True,
        send_leader_home=leader_home,
        hardware_follow_enabled=True,
        hardware_hold_enabled=True,
        hardware_home_enabled=True,
    )
    rig.control.connected()
    rig.control.home_all(rig.now)
    assert commands == []
    # Input published before the restore boundary cannot verify the leader.
    rig.step(follower_j3=20, follower_grip=100_000, leader_feedback=True)
    assert commands == [("left_leader", False), ("right_leader", False)]
    assert all(event.values[0] == 0 for _, event in rig.writes if event.can_id == JOINT_TARGETS[1])
    assert rig.control.feedback["right_follower"][JOINT_STATES[1]].values[0] == 20
    for _ in range(399):
        rig.step(follower_j3=20, follower_grip=100_000, leaders=())
    assert rig.control.phase == "homing"
    assert len(commands) == 2
    if result == "stopped":
        count = len(rig.writes)
        rig.control.stop_motion()
        assert rig.control.home["state"] == "stopped"
        assert [event.can_id for _, event in rig.writes[count:]] == [
            *JOINT_TARGETS,
            GRIP_TARGET,
            *JOINT_TARGETS,
            GRIP_TARGET,
        ]
        for _ in range(30):
            rig.step(follower_j3=20, follower_grip=100_000, leaders=())
        assert rig.control.snapshot(rig.now)["hold"]["state"] == "feedback_stable"
    elif result == "timeout":
        for _ in range(30):
            rig.step(follower_grip=99_000, leaders=())
        assert rig.control.phase == "homing"
        rig.now += 40_000_000_000
        rig.populate(follower_grip=99_000, leaders=())
        assert rig.control.home["state"] == "failed"
        assert "gripper_outside_home_tolerance" in rig.control.reason
    else:
        rig.step(follower_grip=100_000, leaders=())
        rig.step(follower_grip=100_000, leaders=())
        assert len(commands) == 4
        if result != "restore_failed":
            assert rig.control.phase == "homing"
            leaders = {
                "confirmed": ("left", "right"),
                "leader_off_home": ("right",),
            }.get(result, ())
            # A real teaching cycle, independent of gripper feedback, can
            # confirm home or report displacement without an operator request.
            rig.step(
                follower_grip=100_000,
                leaders=leaders,
                omit=GRIP_TARGET,
                joint_mdeg=2000 if result == "leader_off_home" else 0,
            )
            for _ in range(30):
                rig.step(follower_grip=100_000, leaders=())
        if result in ("completed", "confirmed"):
            assert rig.control.home["state"] == result
            reading = "at_home" if result == "confirmed" else "no_fresh_position_feedback"
            assert rig.control.home["leader_feedback"] == dict(
                left_leader=reading, right_leader=reading
            )
            assert rig.control.phase == "connected"
            assert rig.control.snapshot(rig.now)["targets"] == dict(left=None, right=None)
        else:
            assert rig.control.home["state"] == "failed"
            error = {
                "restore_failed": "teaching mode restore not confirmed",
                "leader_off_home": "leader joints outside home tolerance: right_leader",
            }[result]
            assert error in rig.control.reason
    assert commands == [
        ("left_leader", False),
        ("right_leader", False),
        ("left_leader", True),
        ("right_leader", True),
    ]
    assert rig.control.session == ""

    if result == "completed":
        n_writes = len(rig.writes)
        rig.control.prepare(rig.now)
        rig.step(follower_grip=100_000, leaders=())
        rig.control.start(rig.now)
        rig.step(follower_grip=100_000, joint_mdeg=6_000)
        assert "initial joint mismatch" in rig.control.reason
        assert rig.control.snapshot(rig.now)["active_sides"] == []
        assert len(rig.writes) == n_writes


@pytest.mark.parametrize(
    "can_id,data",
    [
        (JOINT_TARGETS[0], struct.pack(">ii", -1234, 2345)),
        (JOINT_STATES[2], struct.pack(">ii", 123456, -234567)),
        (GRIP_TARGET, struct.pack(">iHBB", 30000, 1000, 1, 0)),
        (GRIP_STATE, struct.pack(">iHBB", 25000, 200, 0, 0)),
        (STATUS, bytes([1, 0, 1, 2, 0, 0, 0x12, 0x34])),
        (MOTORS[2], bytes([0, 0, 0, 0, 0, 0x40, 0, 0])),
        (MODE, bytes([1, 1, 50, 0xAD, 0, 0, 0, 0])),
    ],
)
def test_official_sdk_v2_decoder_matches_known_wire_units(can_id, data):
    can = pytest.importorskip("can")
    pytest.importorskip("piper_sdk")
    message = can.Message(arbitration_id=can_id, data=data, is_extended_id=False)
    assert SdkV2Decoder().decode(message, 10) == reference_decode(can_id, data, 10)


def test_leader_rejects_mixed_or_over_skew_joint_frames_and_never_invents_a_grip():
    leader = LeaderInput((-4700, 100700), 90_000)

    def joint(index, at):
        leader.observe(reference_decode(JOINT_TARGETS[index], struct.pack(">ii", index, 0), at))

    for index in (0, 1, 2):
        joint(index, 1_000_000)
    assert leader.pose(1_000_000) is None
    leader = LeaderInput((-4700, 100700), 90_000)
    leader.observe(reference_decode(GRIP_TARGET, struct.pack(">iHBB", -4700, 1000, 1, 0), 1))
    for index, at in [(0, 2), (2, 3), (1, 4), (0, 5), (1, 6), (2, 11_000_000)]:
        joint(index, at)
    assert leader.pose(11_000_000) is None
    for index in (0, 1, 2):
        joint(index, 40_000_000 + index)
    pose = leader.pose(40_000_003)
    assert pose is not None and pose.values == (0, 0, 1, 0, 2, 0, 0) and pose.stamps[-1] == 1
    assert not pose.recent(100_000_000, 50_000_000)


def test_generated_position_batch_matches_official_sdk_v2_encoder():
    can = pytest.importorskip("can")
    messages = pytest.importorskip("piper_sdk.piper_msgs.msg_v2")
    parser = pytest.importorskip("piper_sdk.protocol.protocol_v2").C_PiperParserV2()
    values = (-1234, 500, -300, 47, -43, 120, 20_401)
    events = (*position_frames(Pose(values, (1, 2, 3, 4))), position_mode(5))
    fixtures = [
        (
            getattr(messages.ArmMsgType, f"PiperMsgJointCtrl_{pair}"),
            dict(arm_joint_ctrl=messages.ArmMsgJointCtrl(*values[:6])),
        )
        for pair in ("12", "34", "56")
    ] + [
        (
            messages.ArmMsgType.PiperMsgGripperCtrl,
            dict(arm_gripper_ctrl=messages.ArmMsgGripperCtrl(values[6], 500, 1, 0)),
        ),
        (
            messages.ArmMsgType.PiperMsgMotionCtrl_2,
            dict(arm_motion_ctrl_2=messages.ArmMsgMotionCtrl_2(1, 1, 10, 0)),
        ),
    ]
    for event, (kind, fields) in zip(events, fixtures, strict=True):
        frame = can.Message(is_extended_id=False)
        assert parser.EncodeMessage(messages.PiperMessage(type_=kind, **fields), frame)
        assert (frame.arbitration_id, bytes(frame.data)) == (event.can_id, event.data)


def test_no_teaching_reset_frame_is_in_ingress_allowlist():
    assert 0x150 not in CONTROL
    with pytest.raises(ValueError):
        reference_decode(0x150, bytes(8), 1)


def test_inspatio_config_uses_distinct_state_and_accepted_target_topics():
    cfg = load_config(ROOT / "src/r2s2r/deploy/runtime/configs/piper/station.py")
    assert cfg.transport.type == "ros2"
    assert cfg.collection.storage.fps == 20
    assert "ros1" not in cfg.collection.transport
    for side in ("left", "right"):
        topics = cfg.collection.transport.ros2.groups[f"{side}_arm"]
        assert topics.qpos_topic.endswith(f"/{side}_follower/state")
        assert topics.action_qpos_topic.endswith(f"/{side}_follower/collection_target")
        assert "eef_state_topic" not in cfg.transport.topics.group_topics[f"{side}_arm"]


def test_spawned_sim_owner_stops_and_does_not_restart_after_heartbeat_loss():
    worker = WorkerClient(load_settings(SETTINGS))
    try:
        worker.request("connect")
        worker.request("prepare")
        deadline = time.monotonic() + 5
        while worker.snapshot()["phase"] != "ready" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert worker.snapshot()["phase"] == "ready"
        worker.request("start")
        assert worker.snapshot()["phase"] == "following"
        time.sleep(0.7)  # Deliberately stop the parent heartbeat, with no hardware.
        deadline = time.monotonic() + 1
        while worker.snapshot()["phase"] != "fault" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert worker.snapshot()["phase"] == "fault"
        assert not any(worker.snapshot()["targets"].values())
    finally:
        worker.close()
    assert worker.process is None


def test_socketcan_poll_names_the_failed_port_and_keeps_the_other_arm():
    can = pytest.importorskip("can")
    backend = SocketCanIO(load_settings(SETTINGS))
    frames = iter(
        (
            can.Message(
                arbitration_id=STATUS, data=bytes(8), timestamp=time.time(), is_extended_id=False
            ),
        )
    )

    def broken(timeout):
        raise OSError("Network is down")

    backend.buses["left_follower"] = types.SimpleNamespace(recv=broken)
    backend.buses["right_follower"] = types.SimpleNamespace(recv=lambda timeout: next(frames, None))
    backend.ports = {"left_follower": "can3", "right_follower": "can1"}
    for role in backend.buses:
        backend.decoders[role] = types.SimpleNamespace(
            decode=lambda frame, stamp: reference_decode(frame.arbitration_id, frame.data, stamp)
        )
    with pytest.raises(device_io.PollError) as caught:
        backend.poll()
    assert [(name, event.can_id) for name, event in caught.value.events] == [
        ("right_follower", STATUS)
    ]
    assert "left_follower/can3: OSError: Network is down" in str(caught.value)


def test_failed_leader_restore_is_retried_by_operator_stop_and_never_by_a_fault():
    commands = []
    failing = [True]

    def leader_home(role, *, restore):
        commands.append((role, restore))
        if failing[0] and role == "left_leader" and restore:
            raise OSError("write failed")
        return rig.now + 100

    rig = Rig(
        hardware=True,
        send_leader_home=leader_home,
        hardware_follow_enabled=True,
        hardware_hold_enabled=True,
        hardware_home_enabled=True,
    )
    rig.control.connected()
    rig.control.home_all(rig.now)
    rig.step(follower_j3=20, follower_grip=100_000, leader_feedback=True)
    for _ in range(399):
        rig.step(follower_j3=20, follower_grip=100_000, leaders=())
    rig.step(follower_grip=100_000, leaders=())
    rig.step(follower_grip=100_000, leaders=())
    assert rig.control.leaders_unrestored == {"left_leader"}
    assert "press STOP to retry" in rig.control.reason
    with pytest.raises(FollowError, match="restore not confirmed"):
        rig.control.prepare(rig.now)

    rig.control.fault("unrelated fault")
    assert len(commands) == 4

    rig.control.stop()
    assert commands[4:] == [("left_leader", True)]
    assert rig.control.phase == "fault"
    assert rig.control.leaders_unrestored == {"left_leader"}

    failing[0] = False
    rig.control.stop()
    assert commands[5:] == [("left_leader", True)]
    assert rig.control.leaders_unrestored == set()
    assert rig.control.leader_restore_error == ""
    assert rig.control.phase == "connected"


def test_connect_replaces_an_owner_that_exited_and_status_says_why():
    worker = WorkerClient(load_settings(SETTINGS))
    try:
        worker.request("connect")
        worker.process.kill()
        worker.process.join(timeout=5)
        report = worker.snapshot()
        assert report["phase"] == "fault"
        assert "CAN owner exited (exit code" in report["reason"]
        assert worker.request("connect")["phase"] == "connected"
        assert worker.snapshot()["phase"] == "connected"
    finally:
        worker.close()


@pytest.mark.parametrize("high_follow", [False, True])
def test_follow_join_selects_the_configured_mode_and_writer_rejects_the_other(
    monkeypatch, high_follow
):
    rig = Rig(
        hardware=True,
        hardware_follow_enabled=True,
        hardware_hold_enabled=True,
        follow_high_follow=high_follow,
    )
    rig.control.connected()
    rig.control.prepare(rig.now)
    rig.step()
    rig.control.start(rig.now)
    rig.step()
    modes = [event for _, event in rig.writes if event.can_id == MODE]
    assert modes and all(
        event.data == bytes([1, 1, 10, 0xAD if high_follow else 0, 0, 0, 0, 0]) for event in modes
    )

    backend = SocketCanIO(rig.settings)
    monkeypatch.setattr(backend, "_send_fresh", lambda role, event: 1)
    backend.send("left_follower", modes[0])
    with pytest.raises(RuntimeError, match="not a supported"):
        backend.send("left_follower", position_mode(rig.now, 30, high_follow=not high_follow))


def test_station_settings_extend_the_checked_in_file_and_name_bad_keys(tmp_path):
    base = tmp_path / "four_arm.yaml"
    base.write_text(SETTINGS.read_text())
    site = tmp_path / "four_arm.local.yaml"
    site.write_text("extends: four_arm.yaml\nhardware_hold_enabled: true\npublish_hz: 100\n")
    settings = load_settings(site)
    assert settings.hardware_hold_enabled and settings.publish_hz == 100
    assert settings.follow_high_follow == load_settings(SETTINGS).follow_high_follow
    site.write_text("extends: four_arm.yaml\nfollow_highfollow: true\n")
    with pytest.raises(ValueError, match="four_arm.local.yaml.*follow_highfollow"):
        load_settings(site)


def test_command_input_interpolates_between_commands_and_projects_onto_travel():
    source = CommandInput(load_settings(SETTINGS))
    ms = 1_000_000
    assert source.pose(1000 * ms) is None
    source.command([0, 0, 0, 0, 0, 0, 0.02], 1000 * ms)
    assert source.pose(1010 * ms).values == (0, 0, 0, 0, 0, 0, 20_000)
    source.command([math.radians(3), 0, 0, 0, 0, 0, 0.04], 1030 * ms)
    assert source.pose(1030 * ms).values[0] == 0  # Starts from the previous command.
    assert source.pose(1045 * ms).values == (1500, 0, 0, 0, 0, 0, 30_000)
    assert source.pose(1090 * ms).values == (3000, 0, 0, 0, 0, 0, 40_000)
    assert source.pose(1045 * ms).stamps == (1030 * ms,) * 4
    source.command([9, 9, 9, 9, 9, 9, 9], 1020 * ms)  # Out of order: ignored.
    assert source.clipped == 0
    # After a pause (model inference) there is nothing to interpolate from.
    source.command([4.0, -1.0, 1.0, 0, 0, 0, 0.5], 1400 * ms)
    # One degree short of the 150 degree limit; the zero limits keep no margin.
    assert source.pose(1400 * ms).values == (149_000, 0, 0, 0, 0, 0, 100_000)
    assert source.clipped == 1
    with pytest.raises(ValueError, match="seven finite"):
        source.command([0, 0, 0, 0, 0, math.nan, 0], 1500 * ms)


def test_policy_session_follows_commands_ignores_leaders_and_waits_in_place_when_silent():
    rig = Rig(follow_joint_speed_rad_s=0.6)
    rig.ready()
    rig.step(leaders=())
    assert rig.control.phase == "ready"
    rig.control.start(rig.now, source="command")
    assert "policy command" in rig.control.reason

    def joint1():
        return [e.values[0] for _, e in rig.writes if e.can_id == JOINT_TARGETS[0]]

    for _ in range(5):  # Moving leaders do not steer a policy session.
        rig.step(joint_mdeg=3000)
    assert rig.control.snapshot(rig.now)["active_sides"] == [] and not rig.writes
    assert "waiting for fresh policy command" in rig.control.reason

    def command(degrees):
        for side in ("left", "right"):
            rig.control.command(
                side, [math.radians(degrees), 0, 0, 0, 0, 0, 0.02], rig.now, rig.now
            )

    for _ in range(8):
        command(2.0)
        rig.step(joint_mdeg=3000)
    snapshot = rig.control.snapshot(rig.now)
    assert snapshot["source"] == "command" and snapshot["active_sides"] == ["left", "right"]
    assert snapshot["command_clipped"] == {"left": 0, "right": 0}
    moved = joint1()
    assert moved[-1] == 2000 and 3000 not in moved
    # 0.6 rad/s over one 20 ms step is at most 687 millidegrees.
    assert max(b - a for a, b in zip(moved, moved[1:], strict=False)) <= 687
    assert all(snapshot["targets"].values())

    # A setpoint is sent once: the arm keeps tracking it while InSpatio waits for arrival.
    command(4.0)
    for _ in range(12):
        rig.step(joint_mdeg=3000)
    assert joint1()[-1] == 4000 and rig.control.phase == "following"
    assert all(rig.control.snapshot(rig.now)["targets"].values())
    # Longer silence: a hold at the measured pose, still the same session.
    for _ in range(30):
        rig.step(joint_mdeg=3000)
    assert rig.control.phase == "following"
    assert rig.control.snapshot(rig.now)["active_sides"] == []

    for _ in range(6):  # Fresh commands resume in the same session.
        command(1.0)
        rig.step(joint_mdeg=3000)
    assert rig.control.snapshot(rig.now)["active_sides"] == ["left", "right"]
    assert joint1()[-1] == 1000

    rig.control.command("left", [0, 0, 0], rig.now, rig.now)
    assert rig.control.phase == "fault" and "seven finite" in rig.control.reason
    rig.control.command("left", [0, 0, 0, 0, 0, 0, 0], rig.now, rig.now)  # Ignored after a fault.
    assert rig.control.source_kind == "leader"


def test_spawned_sim_owner_tracks_streamed_policy_commands():
    worker = WorkerClient(load_settings(SETTINGS))
    try:
        worker.request("connect")
        worker.request("prepare")
        deadline = time.monotonic() + 5
        while worker.snapshot()["phase"] != "ready" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert worker.request("start_command")["phase"] == "following"
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            for side in ("left", "right"):
                worker.command(side, [0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.03], time.monotonic_ns())
            worker.snapshot()  # The ROS node's publish timer keeps the heartbeat alive.
            time.sleep(1 / 30)
        snapshot = worker.snapshot()
        assert snapshot["phase"] == "following" and snapshot["source"] == "command"
        for role in ("left_follower", "right_follower"):
            qpos = snapshot["states"][role]["qpos"]
            assert qpos[0] == pytest.approx(0.02, abs=2e-4)
            assert qpos[6] == pytest.approx(0.03, abs=1e-4)
        assert worker.request("stop")["phase"] == "connected"
    finally:
        worker.close()


def test_feedback_past_any_joint_limit_is_used_at_the_limit():
    settings = load_settings(SETTINGS)
    from r2s2r.hardware.piper.ros2.position import follower_command_joints

    # Joint 2 sagging below zero, joint 5 overshooting +70 degrees by 0.021.
    assert follower_command_joints((0, -157, 0, 0, 70_021, 0), settings) == (0, 0, 0, 0, 70_000, 0)
    assert follower_command_joints((0, 0, 0, 0, -70_500, 0), settings)[4] == -70_000
    # However far: a leader can be pushed well past the follower's travel.
    assert follower_command_joints((0, -9000, 0, 0, 76_000, 163_000), settings) == (
        0,
        0,
        0,
        0,
        70_000,
        120_000,
    )


def test_single_arm_then_handover_keeps_independent_teaching_references():
    rig = Rig(follow_gripper_direct=True)
    rig.control.connected()
    rig.control.prepare(rig.now)
    rig.step(leaders=())
    rig.control.start(rig.now)
    rig.step(leaders=())
    holds = rig.control.teaching_holds
    assert {s: v["origin"] for s, v in holds.samples.items()} == dict.fromkeys(
        ("left", "right"), "initial_hold"
    )
    assert not rig.writes
    for _ in range(5):
        rig.step(leaders=("left",), grip=0)
    accepted_grip = rig.control.accepted["left"]["qpos"][-1]
    assert accepted_grip != 0.02  # Measured opening around the object.
    assert not rig.control.accepted["right"]
    assert holds.samples["right"]["qpos"][-1] == pytest.approx(0.02)
    seen = set()
    for _ in range(32):
        rig.step(leaders=("right",), follower_j2={"left": 2000})
        if label := holds.samples.get("left"):
            seen.add(label["origin"])
    assert {"retained_goal", "paused_hold"} <= seen
    assert holds.samples["left"]["qpos"][1] == pytest.approx(math.radians(2))
    assert holds.samples["left"]["qpos"][-1] == accepted_grip
    assert rig.control.accepted["right"] and not rig.control.accepted["left"]
    # Settling by half a degree is not drift; moving by a degree and a half is.
    rig.step(leaders=("right",), follower_j2={"left": 2500})
    assert holds.samples["left"]["origin"] == "paused_hold"
    rig.step(leaders=("right",), follower_j2={"left": 3500})
    assert holds.samples["left"]["origin"] == "unverified_drift"
    for _ in range(3):
        rig.step(leaders=("left",), follower_j2={"left": 3500})
    assert rig.control.accepted["left"] and "left" not in holds.samples
    rig.control.stop_motion()
    assert not rig.control.snapshot(rig.now)["teaching_holds"]


def test_staging_alone_does_not_establish_a_grip_goal():
    rig = Rig(hardware=True, hardware_follow_enabled=True, hardware_hold_enabled=True)
    rig.ready()
    rig.control.start(rig.now)
    rig.step(leaders=("right",))
    assert not rig.control.accepted["right"]
    assert not any(event.can_id == GRIP_TARGET for _, event in rig.writes)
    rig.now += 80_000_000  # Leader goes silent immediately after staging.
    for _ in range(32):
        rig.step(leaders=())
        assert rig.control.teaching_holds.samples["right"]["origin"] == "initial_hold"
    rig.step(leaders=(), follower_grip=24_000)
    assert rig.control.teaching_holds.samples["right"]["origin"] == "unverified_drift"


def test_leader_resting_just_past_a_zero_limit_follows_at_the_limit():
    rig = Rig(follow_joint_speed_rad_s=0.6)
    rig.ready()
    rig.step()
    rig.control.start(rig.now)
    # Joint 2 has a lower limit of zero; a leader at -0.3 degrees is followed at zero.
    for _ in range(5):
        rig.step(leader_j2=-300)
    assert rig.control.phase == "following", rig.control.reason
    assert rig.control.snapshot(rig.now)["active_sides"] == ["left", "right"]
    assert all(e.values[1] == 0 for _, e in rig.writes if e.can_id == JOINT_TARGETS[0])
    # Resting on the limit is ordinary following: the label is not marked.
    assert "origin" not in rig.control.snapshot(rig.now)["targets"]["left"]


def test_leader_pushed_past_a_limit_holds_the_follower_there_and_resumes_without_a_stop():
    rig = Rig(follow_joint_speed_rad_s=0.6)
    rig.ready()
    rig.step()
    rig.control.start(rig.now)
    for _ in range(5):
        rig.step(leader_j2=-9000)  # 9 degrees past joint 2's zero limit
    assert rig.control.phase == "following", rig.control.reason
    assert "leader joint 2 past the limit" in rig.control.reason
    targets = rig.control.snapshot(rig.now)["targets"]
    assert {side: target["origin"] for side, target in targets.items()} == {
        "left": "saturated_limit",
        "right": "saturated_limit",
    }
    assert all(e.values[1] == 0 for _, e in rig.writes if e.can_id == JOINT_TARGETS[0])
    # The leader comes back inside the travel: following continues, unmarked.
    for _ in range(3):
        rig.step(leader_j2=2000)
    assert rig.control.phase == "following"
    assert "origin" not in rig.control.snapshot(rig.now)["targets"]["left"]
    assert max(e.values[1] for _, e in rig.writes if e.can_id == JOINT_TARGETS[0]) > 0


def test_follower_measured_past_a_limit_keeps_following():
    rig = Rig(follow_joint_speed_rad_s=0.6)
    rig.ready()
    rig.step()
    rig.control.start(rig.now)
    # Commanded onto the limit, the real arm measured 0.7 degrees past it; here 3.
    for _ in range(5):
        rig.step(follower_j2={"left": -3000, "right": -3000})
    assert rig.control.phase == "following", rig.control.reason
    assert rig.control.snapshot(rig.now)["active_sides"] == ["left", "right"]


def test_follower_far_from_its_target_is_marked_while_teaching_and_stops_a_policy():
    rig = Rig(follow_joint_speed_rad_s=1.5)
    rig.ready()
    rig.step()
    rig.control.start(rig.now)
    for _ in range(3):  # Join at the shared pose first.
        rig.step()
    for _ in range(40):  # The leader moves away; the measured follower never does.
        rig.step(leader_j2=60_000)
    assert rig.control.phase == "following", rig.control.reason
    assert rig.control.snapshot(rig.now)["targets"]["left"]["origin"] == "saturated_tracking"
    assert "more than 10 degrees" in rig.control.reason

    rig = Rig(command_joint_speed_rad_s=0.6)
    rig.ready()
    rig.control.start(rig.now, source="command")
    for i in range(40):  # Join at the measured pose, then command a pose it never reaches.
        for side in ("left", "right"):
            rig.control.command(side, [0, 1.0 * (i > 3), 0, 0, 0, 0, 0.02], rig.now, rig.now)
        rig.step(leaders=())
        if rig.control.phase != "following":
            break
    assert rig.control.phase == "fault"
    assert "tracking error exceeds 10 degrees" in rig.control.reason


def test_policy_gripper_is_capped_at_the_teaching_range():
    # A station whose data starts at 90 mm sets that as the widest opening.
    settings = dataclasses.replace(load_settings(SETTINGS), gripper_open_max_m=0.09)
    source = CommandInput(settings)
    source.command([0, 0, 0, 0, 0, 0, 0.095], 1_000_000_000)
    assert source.pose(1_000_000_000).values[6] == 90_000
    assert source.clipped == 1


def test_full_command_queue_keeps_the_newest_target():
    import queue as stdlib_queue

    worker = WorkerClient(load_settings(SETTINGS))
    worker.targets = stdlib_queue.Queue(maxsize=2)
    for i in range(4):
        worker.command("left", [float(i)] * 7, i)
    assert [worker.targets.get_nowait()[2] for _ in range(2)] == [2, 3]


def test_the_widest_opening_defaults_to_the_full_gripper_travel():
    settings = load_settings(SETTINGS)
    assert settings.gripper_open_max_m == settings.gripper_max_m == 0.1


def test_one_setting_sets_the_widest_opening_for_home_teaching_and_policy():
    rig = Rig(hardware=True, send_leader_home=lambda *_a, **_k: 0, gripper_open_max_m=0.1)
    assert rig.control.home_goal[6] == 100_000
    assert rig.control.sources["left"].max_open_um == 100_000  # leader handle fully open
    source = CommandInput(rig.settings)
    source.command([0, 0, 0, 0, 0, 0, 0.1], 1_000_000_000)
    assert source.pose(1_000_000_000).values[6] == 100_000 and source.clipped == 0
    with pytest.raises(ValueError, match="gripper_open_max_m"):
        dataclasses.replace(rig.settings, gripper_open_max_m=0.11)
