"""No hardware: stop ordering, partial writes, feedback proof and no torque release."""

import dataclasses
import struct
import time
from pathlib import Path

import pytest

from r2s2r.hardware.piper.ros2.config import load_settings
from r2s2r.hardware.piper.ros2.controller import FollowController, FollowError
from r2s2r.hardware.piper.ros2.hold import FOLLOWERS, HoldError, JointHold
from r2s2r.hardware.piper.ros2.io import SocketCanIO
from r2s2r.hardware.piper.ros2.protocol import (
    GRIP_STATE,
    GRIP_TARGET,
    JOINT_STATES,
    JOINT_TARGETS,
    MODE,
    MOTORS,
    STATUS,
    reference_decode,
)
from r2s2r.hardware.piper.ros2.worker import WorkerClient

SETTINGS = Path(__file__).resolve().parents[4] / "src/r2s2r/hardware/piper/ros2/four_arm.yaml"
POSE = (1000, 10000, -10000, 0, 20000, 300)


class Rig:
    def __init__(self, *, hardware=False, **overrides):
        self.settings = dataclasses.replace(load_settings(SETTINGS), **overrides)
        self.now = 10_000_000_000
        self.feedback = {r: {} for r in FOLLOWERS}
        self.writes = []
        self.fail_on = None

        def send(role, event):
            if (role, event.can_id) == self.fail_on:
                raise OSError("injected CAN rejection")
            self.writes.append((role, event))
            return self.now + 1

        self.send = send
        self.hold = JointHold(self.settings, send, hardware=hardware, clock_ns=lambda: self.now)
        self.refresh()

    def refresh(self, pose=POSE):
        for role in FOLLOWERS:
            frames = [(STATUS, bytes([1, 0, 1, 0, 0, 0, 0, 0]))]
            frames += [(cid, bytes([0, 0, 0, 0, 0, 0x40, 0, 0])) for cid in MOTORS]
            frames += [
                (cid, struct.pack(">ii", *pose[n * 2 : n * 2 + 2]))
                for n, cid in enumerate(JOINT_STATES)
            ]
            for cid, data in frames:
                self.feedback[role][cid] = reference_decode(cid, data, self.now)

    def tick(self, seconds=0.1, pose=POSE):
        self.now += round(seconds * 1e9)
        self.refresh(pose)
        self.hold.tick(self.feedback, self.now)


def assert_only_joint_holds(writes):
    assert writes
    assert all(role in FOLLOWERS and event.can_id in JOINT_TARGETS for role, event in writes)
    # Neither a vendor stop/reset, enable/disable, mode change, gripper nor home.
    assert not {event.can_id for _, event in writes} & {0x150, 0x151, 0x159, 0x191, 0x470, 0x471}


def test_hardware_hold_is_independently_opt_in():
    r = Rig(hardware=True, hardware_follow_enabled=True)
    with pytest.raises(HoldError, match="TX disabled"):
        r.hold.request(r.feedback, r.now)
    assert not r.writes


def test_teach_recording_stopped_does_not_imply_can_control():
    r = Rig()
    for role, ctrl in (("left_follower", 2), ("right_follower", 1)):
        r.feedback[role][STATUS] = reference_decode(
            STATUS, bytes([ctrl, 0, 1, 2, 0, 0, 0, 0]), r.now
        )
    with pytest.raises(
        HoldError, match=r"ctrl_mode=TEACHING_MODE \(0x02\).*teach_status=STOP_RECORDING \(0x02\)"
    ):
        r.hold.validate_pose(r.feedback["left_follower"], r.now)
    assert r.hold.validate_pose(r.feedback["right_follower"], r.now) == list(POSE)
    assert not r.writes


@pytest.mark.parametrize("follower", FOLLOWERS)
def test_scoped_hold_writes_only_one_follower_and_confirms_fresh_feedback(follower):
    r = Rig(hardware=True, hardware_hold_enabled=True)
    other = next(role for role in FOLLOWERS if role != follower)
    del r.feedback[other][STATUS]
    r.hold.request(r.feedback, r.now, follower=follower)
    assert [(role, e.can_id) for role, e in r.writes] == [(follower, cid) for cid in JOINT_TARGETS]
    r.hold.tick(r.feedback, r.now)
    assert r.hold.report["state"] == "requested"
    with pytest.raises(HoldError, match="change an active hold scope"):
        r.hold.request(r.feedback, r.now, follower=other)
    for _ in range(7):
        r.tick()
    assert r.hold.report["state"] == "feedback_stable"
    assert len(r.writes) == 3
    assert_only_joint_holds(r.writes)


def test_scoped_hold_never_falls_through_to_other_arm():
    r = Rig(hardware=True, hardware_hold_enabled=True)
    del r.feedback["right_follower"][STATUS]
    with pytest.raises(HoldError, match="incomplete"):
        r.hold.request(r.feedback, r.now, follower="right_follower", best_effort=True)
    assert not r.writes


@pytest.mark.parametrize(
    "overrides",
    [
        {"hardware_hold_enabled": 1},
        {"hold_feedback_max_age_s": 0.2},
        {"hold_tolerance_deg": 2},
        {"hold_verify_timeout_s": 0.4},
        {"joint_limits_mdeg": [(0, 1)] * 5},
        {"joint_limits_mdeg": [(0, True)] * 6},
    ],
)
def test_invalid_hold_configuration_cannot_expand_safety_bounds(overrides):
    with pytest.raises(ValueError):
        Rig(**overrides)


def test_angle_gripper_feedback_is_not_published_as_width_in_meters():
    r = Rig()
    owner = FollowController(r.settings, r.send, clock_ns=lambda: r.now)
    owner.connected()
    owner.feedback.update(r.feedback)
    owner.feedback["left_follower"][GRIP_STATE] = reference_decode(
        GRIP_STATE, struct.pack(">iHBB", 90000, 0, 0x40, 1), r.now
    )
    assert owner.snapshot(r.now)["states"]["left_follower"] is None


def test_frozen_target_preserves_raw_position_and_source_time_without_false_confirmation():
    r = Rig()
    r.hold.request(r.feedback, r.now)
    assert len(r.writes) == 6
    assert_only_joint_holds(r.writes)
    for role in FOLLOWERS:
        frames = [e for dest, e in r.writes if dest == role]
        assert tuple(v for e in frames for v in e.values) == POSE
        assert all(e.received_ns == r.now for e in frames)
    r.hold.tick(r.feedback, r.now)
    assert r.hold.snapshot()["state"] == "requested"
    assert all(v["stable_since_ns"] is None for v in r.hold.report["followers"].values())
    for _ in range(7):
        r.tick()
    assert r.hold.snapshot()["state"] == "feedback_stable"
    assert len(r.writes) == 6  # No servo loop chasing the latest feedback.


def test_repeated_request_cannot_recapture_or_replay_targets():
    r = Rig()
    r.hold.request(r.feedback, r.now)
    original = r.hold.snapshot()
    r.now += 1_000_000
    r.refresh((1100, 10000, -10000, 0, 20000, 300))
    r.hold.request(r.feedback, r.now)
    assert r.hold.snapshot() == original
    assert len(r.writes) == 6


@pytest.mark.parametrize(
    ("bad_pose", "held"),
    [
        # The actual recovery incident's raw pose.
        ((0, -1822, 2903, 0, 23071, 316), (0, 0, 0, 0, 23071, 316)),
        ((0, 10000, -10000, 0, 70001, 0), (0, 10000, -10000, 0, 70000, 0)),
    ],
)
def test_follower_resting_past_a_limit_is_held_at_the_limit(bad_pose, held):
    r = Rig()
    r.refresh(bad_pose)
    r.hold.request(r.feedback, r.now)
    assert tuple(v for dest, e in r.writes if dest == "left_follower" for v in e.values) == held
    assert r.feedback["left_follower"][JOINT_STATES[0]].values == bad_pose[:2]


@pytest.mark.parametrize("kind", ["stale_pair", "missing_motor", "future_status", "skew"])
def test_preflight_requires_complete_fresh_coherent_feedback_on_both_sides(kind):
    r = Rig()
    data = r.feedback["right_follower"]
    if kind == "stale_pair":
        data[JOINT_STATES[1]] = dataclasses.replace(
            data[JOINT_STATES[1]], received_ns=r.now - 60_000_000
        )
    elif kind == "missing_motor":
        del data[MOTORS[2]]
    elif kind == "future_status":
        data[STATUS] = dataclasses.replace(data[STATUS], received_ns=r.now + 1)
    else:
        data[JOINT_STATES[0]] = dataclasses.replace(
            data[JOINT_STATES[0]], received_ns=r.now - 11_000_000
        )
    with pytest.raises(HoldError):
        r.hold.request(r.feedback, r.now)
    assert not r.writes


def test_one_bus_failure_still_attempts_other_arm_once_and_never_reports_full_success():
    r = Rig()
    r.fail_on = ("left_follower", JOINT_TARGETS[1])
    with pytest.raises(HoldError, match="incomplete"):
        r.hold.request(r.feedback, r.now)
    assert [(role, e.can_id) for role, e in r.writes] == [
        ("left_follower", JOINT_TARGETS[0]),
        *(("right_follower", cid) for cid in JOINT_TARGETS),
    ]
    for _ in range(7):
        r.tick()
    assert r.hold.report["state"] == "failed"
    assert r.hold.report["followers"]["right_follower"]["state"] == "feedback_stable"
    assert len(r.writes) == 4
    assert_only_joint_holds(r.writes)


def test_motor_disable_or_stale_feedback_after_send_never_triggers_enable_or_reset():
    for change in ("disable", "stale"):
        r = Rig()
        r.hold.request(r.feedback, r.now)
        r.now += 110_000_000
        if change == "disable":
            r.refresh()
            r.feedback["left_follower"][MOTORS[0]] = reference_decode(MOTORS[0], bytes(8), r.now)
        r.hold.tick(r.feedback, r.now)
        assert r.hold.report["state"] == "failed"
        assert len(r.writes) == 6
        assert_only_joint_holds(r.writes)


def test_unreached_or_later_drifting_target_cannot_report_stable_hold():
    r = Rig()
    r.hold.request(r.feedback, r.now)
    moved = (2000, *POSE[1:])
    for _ in range(22):
        r.tick(pose=moved)
    assert r.hold.report["state"] == "failed"
    r = Rig()
    r.hold.request(r.feedback, r.now)
    for _ in range(7):
        r.tick()
    assert r.hold.report["state"] == "feedback_stable"
    r.tick(pose=moved)
    assert r.hold.report["state"] == "failed"
    assert len(r.writes) == 6


def test_slow_batch_checks_feedback_age_between_writes_and_does_not_replay():
    r = Rig()

    def slow(role, event):
        stamp = r.send(role, event)
        r.now += 30_000_000
        return stamp

    r.hold.send = slow
    with pytest.raises(HoldError):
        r.hold.request(r.feedback, r.now)
    assert len(r.writes) == 2
    assert_only_joint_holds(r.writes)


def test_follow_stop_revokes_authorization_before_every_hold_write_and_suppresses_actions():
    r = Rig()
    owner = None

    def send(role, event):
        assert owner.phase != "following"
        assert not owner.session and not any(owner.accepted.values())
        return r.send(role, event)

    owner = FollowController(r.settings, r.send, send_hold=send, clock_ns=lambda: r.now)
    owner.connected()
    owner.feedback = r.feedback
    owner.phase, owner.session = "following", "old-session"
    owner.stop()
    assert len(r.writes) == 6
    assert owner.snapshot(r.now)["targets"] == {"left": None, "right": None}
    owner.stop()
    assert len(r.writes) == 6
    event = reference_decode(JOINT_TARGETS[0], struct.pack(">ii", 0, 0), r.now)
    owner.observe("left_leader", event, r.now)
    assert len(r.writes) == 6


def test_fault_holds_healthy_peer_without_trying_to_enable_the_faulted_arm():
    r = Rig()
    owner = FollowController(r.settings, r.send, send_hold=r.send, clock_ns=lambda: r.now)
    owner.connected()
    owner.feedback = r.feedback
    owner.phase = "following"
    r.feedback["right_follower"][MOTORS[0]] = reference_decode(MOTORS[0], bytes(8), r.now)
    owner.fault("right joint disabled")
    assert len(r.writes) == 3
    assert all(role == "left_follower" for role, _ in r.writes)
    assert owner.phase == "fault" and owner.reason == "right joint disabled"
    assert owner.joint_hold.report["state"] == "failed"
    assert_only_joint_holds(r.writes)


def test_disconnect_after_follow_preserves_enable_and_retains_unverified_hold_receipt():
    r = Rig()
    owner = FollowController(r.settings, r.send, send_hold=r.send, clock_ns=lambda: r.now)
    owner.connected()
    owner.feedback, owner.phase = r.feedback, "following"
    owner.disconnect()
    assert owner.phase == "disconnected"
    assert owner.snapshot(r.now)["hold"]["state"] == "requested"
    assert_only_joint_holds(r.writes)
    owner.disconnect()
    assert len(r.writes) == 6


def test_global_stop_revokes_homing_and_does_not_wait_for_a_faulted_peer():
    r = Rig()
    owner = FollowController(r.settings, r.send, send_hold=r.send, clock_ns=lambda: r.now)
    owner.connected()
    owner.feedback, owner.phase = r.feedback, "homing"
    owner.home_targets = {"left": (*POSE, 20_000)}
    owner.home = dict(state="homing")
    del owner.feedback["right_follower"][MOTORS[0]]
    with pytest.raises(FollowError):
        owner.stop_motion()
    assert owner.motion_stopped and not owner.home_targets
    assert owner.phase == "fault" and owner.home["state"] == "failed"
    assert_only_joint_holds(r.writes)
    assert [role for role, _ in r.writes] == ["left_follower"] * 3
    with pytest.raises(FollowError, match="global stop is latched"):
        owner.home_all(r.now)
    with pytest.raises(FollowError, match="global stop is latched"):
        owner.start(r.now)
    owner.prepare(r.now)
    assert not owner.motion_stopped and owner.phase == "preparing"


def test_socketcan_hold_allows_only_fresh_joint_frames_when_follow_tx_is_disabled():
    pytest.importorskip("can")
    settings = dataclasses.replace(load_settings(SETTINGS), hardware_hold_enabled=True)
    backend = SocketCanIO(settings)
    writes = []

    class Bus:
        def send(self, message, timeout):
            writes.append(message)

    backend.buses["left_follower"] = Bus()
    for cid in (MODE, GRIP_TARGET):
        with pytest.raises(RuntimeError, match="only accepts"):
            backend.send_hold("left_follower", reference_decode(cid, bytes(8), time.monotonic_ns()))
    with pytest.raises(RuntimeError, match="only accepts"):
        backend.send_hold(
            "left_leader", reference_decode(JOINT_TARGETS[0], bytes(8), time.monotonic_ns())
        )
    with pytest.raises(RuntimeError, match="stale"):
        backend.send_hold(
            "left_follower",
            reference_decode(JOINT_TARGETS[0], bytes(8), time.monotonic_ns() - 60_000_000),
        )
    backend.send_hold(
        "left_follower", reference_decode(JOINT_TARGETS[0], bytes(8), time.monotonic_ns())
    )
    assert len(writes) == 1 and not writes[0].is_extended_id


def test_spawned_simulator_confirms_hold_while_leaders_continue_to_change():
    worker = WorkerClient(load_settings(SETTINGS))
    try:
        worker.request("connect")
        worker.request("prepare")
        deadline = time.monotonic() + 5
        while worker.snapshot()["phase"] != "ready" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert worker.snapshot()["phase"] == "ready"
        worker.request("start")
        time.sleep(0.03)
        receipt = worker.request("stop")
        assert receipt["hold"]["state"] == "requested"
        assert not any(receipt["targets"].values())
        deadline = time.monotonic() + 3
        while (
            worker.snapshot()["hold"]["state"] != "feedback_stable" and time.monotonic() < deadline
        ):
            time.sleep(0.02)
        result = worker.snapshot()
        assert result["hold"]["state"] == "feedback_stable", result
        assert result["phase"] == "connected" and not result["session"]
        assert not any(result["targets"].values())
    finally:
        worker.close()


def test_enabled_standby_on_either_side_is_not_authorization_for_hold():
    # Observed 2026-11-19: status 00 00 01 02 00 00 00 00 with all motors 0x40.
    # A mode transition needs its own validated startup sequence, never a reset.
    for role in FOLLOWERS:
        r = Rig(hardware=True, hardware_hold_enabled=True)
        r.feedback[role][STATUS] = reference_decode(STATUS, bytes([0, 0, 1, 2, 0, 0, 0, 0]), r.now)
        with pytest.raises(HoldError, match="neither arm"):
            r.hold.request(r.feedback, r.now)
        assert not r.writes
        assert "CAN/MOVE_J" in r.hold.report["followers"][role]["reason"]


def test_cannot_authorize_hardware_follow_without_a_hold_writer():
    r = Rig(hardware=True, hardware_follow_enabled=True, hardware_hold_enabled=True)
    owner = FollowController(r.settings, r.send, hardware=True, clock_ns=lambda: r.now)
    owner.connected()
    owner.phase = "ready"
    with pytest.raises(FollowError, match="requires the follower stop-and-hold backend"):
        owner.start(r.now)
    assert not r.writes and owner.phase == "ready" and not owner.session
