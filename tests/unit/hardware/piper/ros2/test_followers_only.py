"""A station with the two follower arms only: connect, policy control and stop (no leaders)."""

from __future__ import annotations

import math
import struct
import time
from pathlib import Path

import pytest

from r2s2r.hardware.piper.ros2.config import (
    FOLLOWER_ROLES,
    ROLES,
    Settings,
    load_settings,
    resolve_adapters,
)
from r2s2r.hardware.piper.ros2.controller import FollowController, FollowError
from r2s2r.hardware.piper.ros2.io import SimulatedIO
from r2s2r.hardware.piper.ros2.protocol import (
    GRIP_STATE,
    JOINT_STATES,
    JOINT_TARGETS,
    MODE,
    MOTORS,
    STATUS,
    reference_decode,
)
from r2s2r.hardware.piper.ros2.worker import WorkerClient

pytestmark = pytest.mark.fast

FOUR = {"left_leader": "a", "left_follower": "b", "right_leader": "c", "right_follower": "d"}
TWO = {"left_follower": "b", "right_follower": "d"}


def followers_only(**overrides) -> Settings:
    return Settings(adapters=dict(TWO), followers_only=True, **overrides)


def test_default_stays_four_arms() -> None:
    settings = Settings(adapters=dict(FOUR))
    assert settings.followers_only is False and settings.roles == ROLES
    with pytest.raises(ValueError, match="adapters must contain exactly"):
        Settings(adapters=dict(TWO))


def test_followers_only_takes_exactly_the_two_followers() -> None:
    settings = followers_only()
    assert settings.roles == FOLLOWER_ROLES
    with pytest.raises(ValueError, match="adapters must contain exactly"):
        Settings(adapters=dict(FOUR), followers_only=True)
    with pytest.raises(ValueError, match="distinct"):
        Settings(adapters={"left_follower": "b", "right_follower": "b"}, followers_only=True)
    with pytest.raises(ValueError, match="boolean"):
        Settings(adapters=dict(TWO), followers_only="yes")
    with pytest.raises(ValueError, match="leader arms"):
        followers_only(
            hardware_follow_enabled=True, hardware_hold_enabled=True, hardware_home_enabled=True
        )


def test_station_file_switches_to_followers_only(tmp_path: Path) -> None:
    (tmp_path / "four_arm.yaml").write_text(
        "adapters:\n" + "".join(f'  {role}: "{serial}"\n' for role, serial in FOUR.items())
    )
    local = tmp_path / "four_arm.local.yaml"
    local.write_text(
        "extends: four_arm.yaml\nfollowers_only: true\n"
        'adapters:\n  left_follower: "S1"\n  right_follower: "S2"\n'
    )
    settings = load_settings(local)
    assert settings.roles == FOLLOWER_ROLES
    found = {"can0": "S2", "can1": "S1", "can2": "unrelated"}
    assert resolve_adapters(settings, found) == {"left_follower": "can1", "right_follower": "can0"}


class Rig:
    """The follow state machine of a followers-only station, without CAN or ROS."""

    def __init__(self, *, hardware: bool = False) -> None:
        flags = {"hardware_follow_enabled": True, "hardware_hold_enabled": True} if hardware else {}
        self.settings = followers_only(follow_joint_speed_rad_s=0.6, **flags)
        self.now = 1_000_000_000
        self.writes: list = []

        def send(role, event):
            self.writes.append((role, event))
            return self.now + 100

        self.control = FollowController(
            self.settings,
            send,
            clock_ns=lambda: self.now,
            hardware=hardware,
            send_hold=send if hardware else None,
        )

    def emit(self, role, can_id, data) -> None:
        self.control.observe(role, reference_decode(can_id, data, self.now), self.now)

    def step(self) -> None:
        self.now += 20_000_000
        for role in FOLLOWER_ROLES:
            self.emit(role, STATUS, b"\x01\x00\x01" + bytes(5))
            for can_id in MOTORS:
                self.emit(role, can_id, bytes([0, 0, 0, 0, 0, 0x40, 0, 0]))
            for can_id in JOINT_STATES:
                self.emit(role, can_id, struct.pack(">ii", 0, 0))
            self.emit(role, GRIP_STATE, struct.pack(">iHBB", 20000, 0, 0x40, 0))
        # A leader frame (wired by mistake) is not part of this station.
        self.emit("left_leader", MODE, bytes([1, 1, 30, 0xAD, 0, 0, 0, 0]))
        self.control.tick(self.now)

    def command(self, degrees: float) -> None:
        for side in ("left", "right"):
            target = [math.radians(degrees), 0, 0, 0, 0, 0, 0.02]
            self.control.command(side, target, self.now, self.now)


@pytest.mark.parametrize("hardware", [False, True])
def test_policy_control_and_stop_without_leaders(hardware: bool) -> None:
    rig = Rig(hardware=hardware)
    rig.control.connected()
    rig.control.prepare(rig.now)
    rig.step()
    assert rig.control.phase == "ready"
    snapshot = rig.control.snapshot(rig.now)
    assert set(snapshot["devices"]) == set(FOLLOWER_ROLES)
    assert set(snapshot["states"]) == set(FOLLOWER_ROLES)

    with pytest.raises(FollowError, match="followers-only"):
        rig.control.start(rig.now)  # leader teaching
    with pytest.raises(FollowError, match="HOME ALL needs the leader arms"):
        rig.control.home_all(rig.now)

    rig.control.start(rig.now, source="command")
    for _ in range(8):
        rig.command(2.0)
        rig.step()
    assert rig.control.phase == "following"
    assert rig.control.snapshot(rig.now)["active_sides"] == ["left", "right"]
    moved = [e.values[0] for _, e in rig.writes if e.can_id == JOINT_TARGETS[0]]
    assert moved and moved[-1] == 2000
    assert {role for role, _ in rig.writes} == set(FOLLOWER_ROLES)

    rig.control.stop_motion()  # STOP & HOLD
    assert rig.control.phase == "connected" and rig.control.motion_stopped
    with pytest.raises(FollowError, match="global stop is latched"):
        rig.control.start(rig.now, source="command")
    rig.control.disconnect()
    assert rig.control.phase == "disconnected"


def test_simulator_reports_only_the_followers() -> None:
    io = SimulatedIO(followers_only())
    assert set(io.ports) == set(FOLLOWER_ROLES)
    io.connect()
    io.last_tick = 0
    assert {role for role, _ in io.poll()} == set(FOLLOWER_ROLES)


def test_spawned_sim_owner_runs_policy_control_on_two_followers() -> None:
    worker = WorkerClient(followers_only())
    try:
        worker.request("connect")
        worker.request("prepare")
        deadline = time.monotonic() + 5
        while worker.snapshot()["phase"] != "ready" and time.monotonic() < deadline:
            time.sleep(0.02)
        with pytest.raises(FollowError, match="followers-only"):
            worker.request("start")
        assert worker.request("start_command")["phase"] == "following"
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            for side in ("left", "right"):
                worker.command(side, [0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.03], time.monotonic_ns())
            worker.snapshot()  # keeps the heartbeat alive, as the node's publish timer does
            time.sleep(1 / 30)
        snapshot = worker.snapshot()
        assert snapshot["phase"] == "following" and set(snapshot["states"]) == set(FOLLOWER_ROLES)
        assert snapshot["states"]["left_follower"]["qpos"][0] == pytest.approx(0.02, abs=2e-4)
        assert worker.request("stop_motion")["phase"] == "connected"
    finally:
        worker.close()


# --- Faults of a policy session without leaders: the four-arm cases of
# tests/unit/deploy/hardware/test_piper_ros2.py, on the two followers ---


def policy_session(hardware: bool = False) -> Rig:
    """A followers-only station in a policy session that has brought joint 1 to 2 degrees."""
    rig = Rig(hardware=hardware)
    rig.control.connected()
    rig.control.prepare(rig.now)
    rig.step()
    rig.control.start(rig.now, source="command")
    for _ in range(8):
        rig.command(2.0)
        rig.step()
    assert rig.control.phase == "following" and joint1_targets(rig)[-1] == 2000
    return rig


def joint1_targets(rig: Rig, start: int = 0) -> list[int]:
    """The joint 1 targets (millidegrees) written to the left follower from write ``start`` on."""
    return [
        event.values[0]
        for role, event in rig.writes[start:]
        if role == "left_follower" and event.can_id == JOINT_TARGETS[0]
    ]


@pytest.mark.parametrize("hardware", [False, True])
@pytest.mark.parametrize(
    ("can_id", "data"),
    [
        (STATUS, bytes([1, 0, 1, 0, 0, 0, 0, 1])),
        (STATUS, bytes([2, 0, 1, 0, 0, 0, 0, 0])),
        (MOTORS[0], bytes(8)),
        (MOTORS[0], bytes([0, 0, 0, 0, 0, 0x41, 0, 0])),
        (GRIP_STATE, struct.pack(">iHBB", 20000, 0, 1, 0)),
    ],
)
def test_one_follower_fault_stops_both_arms_of_a_policy_session(hardware, can_id, data) -> None:
    rig = policy_session(hardware)
    count = len(rig.writes)
    rig.now += 1_000_000
    rig.emit("right_follower", can_id, data)
    rig.control.tick(rig.now)

    assert rig.control.phase == "fault"
    holds = rig.writes[count:]
    assert len(holds) == (6 if can_id == GRIP_STATE else 3)
    # Held where they were measured (0 here), not sent on to the 2 degrees of the policy.
    assert all(event.can_id in JOINT_TARGETS and event.values == (0, 0) for _, event in holds)
    if can_id != GRIP_STATE:
        assert all(role == "left_follower" for role, _ in holds)
    # No later command moves an arm, and a new session does not clear the fault.
    rig.command(5.0)
    rig.step()
    assert len(rig.writes) == count + len(holds)
    with pytest.raises(FollowError, match="cannot start while fault"):
        rig.control.start(rig.now, source="command")


@pytest.mark.parametrize("hardware", [False, True])
def test_feedback_timeout_latches_a_policy_session(hardware: bool) -> None:
    rig = policy_session(hardware)

    rig.now += 160_000_000  # no frame from either follower
    rig.control.tick(rig.now)

    assert rig.control.phase == "fault"
    with pytest.raises(FollowError, match="cannot start while fault"):
        rig.control.start(rig.now, source="command")


@pytest.mark.parametrize(
    ("age_ms", "moves"),
    [(0, True), (70, False), (-5, False)],
    ids=["sent_now", "queued_70_ms", "from_the_future"],
)
def test_only_a_fresh_policy_command_moves_the_followers(age_ms: int, moves: bool) -> None:
    rig = policy_session()
    count = len(rig.writes)
    sent_ns = rig.now - age_ms * 1_000_000

    for side in ("left", "right"):
        rig.control.command(side, [math.radians(9.0), 0, 0, 0, 0, 0, 0.02], sent_ns, rig.now)
    for _ in range(3):
        rig.step()

    assert rig.control.phase == "following"
    written = joint1_targets(rig, count)
    if moves:  # the same command, sent now, does take the arm on from its 2 degrees
        assert written == sorted(written) and written[0] > 2000
    else:
        assert written == [2000, 2000, 2000]


def test_spawned_sim_owner_stops_a_policy_session_after_heartbeat_loss() -> None:
    worker = WorkerClient(followers_only())
    try:
        worker.request("connect")
        worker.request("prepare")
        deadline = time.monotonic() + 5
        while worker.snapshot()["phase"] != "ready" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert worker.request("start_command")["phase"] == "following"
        end = time.monotonic() + 0.9
        while time.monotonic() < end:  # no command at all, but the node is alive
            worker.snapshot()
            time.sleep(1 / 30)
        assert worker.snapshot()["phase"] == "following"  # a silent policy is not a fault
        time.sleep(0.7)  # the parent's heartbeat stops
        deadline = time.monotonic() + 1
        while worker.snapshot()["phase"] != "fault" and time.monotonic() < deadline:
            time.sleep(0.02)
        snapshot = worker.snapshot()
        assert snapshot["phase"] == "fault" and "heartbeat lost" in snapshot["reason"]
        assert not any(snapshot["targets"].values())
        with pytest.raises(FollowError, match="cannot start while fault"):
            worker.request("start_command")
    finally:
        worker.close()
    assert worker.process is None
