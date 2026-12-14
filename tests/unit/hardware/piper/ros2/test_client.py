"""The ROS 2 clients of the PiPER station node, without ROS: a stand-in for the node's interface."""

from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from r2s2r.hardware.arm import CommandDelay, StreamingArm
from r2s2r.hardware.piper.ros2 import client
from r2s2r.hardware.piper.ros2.client import (
    SIDES,
    UNPUBLISHED_DISTORTION,
    PiperRosArm,
    PiperRosCameras,
    RosLink,
    camera_intrinsics,
    command_limits_rad,
    image_array,
)

pytestmark = pytest.mark.fast

GRIPPER = 0.07


class FakeStation:
    """The station node as one client sees it: phases, one session, followers that move to the
    newest target at the node's command ramp, and the services this client calls."""

    def __init__(self, start=(0.0, 0.5, -0.5, 0.0, 0.3, 0.0), ramp_rad_s=0.3, hold_settle_s=0.0):
        self.namespace = "/test/piper"
        self.session = None
        self.control_lock = threading.Lock()
        self.errors: list[str] = []
        self.phase = "connected"
        self.node_session = ""
        self.source = "leader"
        self.clipped = {"left": 0, "right": 0}
        self.operations = [
            "connect",
            "disconnect",
            "check_home",
            "prepare",
            "start",
            "start_command",
            "stop",
        ]
        self.q = {side: list(start) for side in SIDES}
        self.targets: dict[str, list[float]] = {}
        self.commands: dict[str, list[list[float]]] = {side: [] for side in SIDES}
        self.calls: list[tuple] = []
        self.ramp = ramp_rad_s
        self.hold = "inactive"  # the node's verification of the hold that follows a revoke
        self.hold_settle_s = hold_settle_s
        self._hold_until = 0.0
        self.lock = threading.Lock()
        self._last = time.monotonic()

    def start(self) -> None:
        pass

    def _advance(self) -> None:
        now = time.monotonic()
        step, self._last = self.ramp * (now - self._last), now
        if self.phase != "following":
            return
        for side, target in self.targets.items():
            self.q[side] = [
                x + max(-step, min(step, t - x))
                for x, t in zip(self.q[side], target[:6], strict=True)
            ]

    def status(self):
        with self.lock:
            self._advance()
            if self.hold == "requested" and time.monotonic() >= self._hold_until:
                self.hold = "feedback_stable"
            device = {
                "feedback": "fresh",
                "mode": "CAN_CTRL",
                "fault_code": 0,
                "motors_enabled": [True] * 6,
            }
            return (
                {
                    "phase": self.phase,
                    "source": self.source,
                    "session": self.node_session,
                    "reason": "",
                    "operations": list(self.operations),
                    "motion_stopped": False,
                    "devices": {f"{s}_follower": dict(device) for s in SIDES},
                    "command_clipped": dict(self.clipped),
                    "active_sides": list(self.targets),
                    "backend": "sim",
                    "hold": {"state": self.hold},
                },
                0.01,
            )

    def state(self, side):
        with self.lock:
            self._advance()
            return time.time(), [*self.q[side], GRIPPER]

    def command(self, side, positions):
        with self.lock:
            self._advance()
            self.targets[side] = list(positions)
            self.commands[side].append(list(positions))

    def release(self, side):
        with self.lock:
            self.targets.pop(side, None)

    def targeted(self):
        with self.lock:
            return list(self.targets)

    def call(self, name, data=None):
        self.calls.append((name, data))
        if name == "prepare":
            if self.hold == "requested":
                return {
                    "success": False,
                    "message": "wait for stable hold feedback before preparing",
                }
            self.phase = "ready"
        elif name == "set_commanding" and data:
            self.phase, self.source, self.node_session = "following", "command", "s1"
        elif name == "set_commanding":
            self.phase, self.source, self.node_session = "connected", "leader", ""
            self.hold, self._hold_until = "requested", time.monotonic() + self.hold_settle_s
        return {"success": True, "message": ""}

    def send_delay(self, side):
        return 0.0


def test_limits_are_the_node_travel_less_its_margin_except_at_zero():
    limits = command_limits_rad()
    assert len(limits) == 6
    assert limits[0] == pytest.approx((math.radians(-149), math.radians(149)))
    assert limits[1] == pytest.approx((0.0, math.radians(179)))  # a zero limit keeps no margin
    assert limits[2] == pytest.approx((math.radians(-169), 0.0))


def test_the_arm_is_a_streaming_arm():
    assert isinstance(PiperRosArm(FakeStation(), "left"), StreamingArm)


def test_taking_control_prepares_authorizes_and_owns_the_session():
    station = FakeStation()
    arm = PiperRosArm(station, "left")
    arm.connect()
    assert arm.motion_ready() == []
    assert not arm.read().controlled
    arm.take_control(10)
    assert station.calls == [("prepare", None), ("set_commanding", True)]
    assert station.session == "s1"
    assert arm.read().controlled
    # The other arm joins the same session without asking again.
    other = PiperRosArm(station, "right")
    other.connect()
    other.take_control(10)
    assert station.calls == [("prepare", None), ("set_commanding", True)]
    assert other.read().controlled


def test_a_node_following_another_source_is_left_alone():
    station = FakeStation()
    station.phase, station.source, station.node_session = "following", "leader", "someone-else"
    arm = PiperRosArm(station, "left")
    arm.connect()
    assert any("following another source" in r for r in arm.motion_ready())
    with pytest.raises(RuntimeError, match="another source"):
        arm.take_control(10)
    assert station.calls == []


def test_a_node_without_policy_commands_is_not_ready():
    station = FakeStation()
    station.operations = ["connect", "disconnect", "check_home"]
    arm = PiperRosArm(station, "left")
    arm.connect()
    assert any("does not accept policy commands" in r for r in arm.motion_ready())


def test_targets_carry_the_gripper_opening_at_entry_and_close_revokes_once():
    station = FakeStation()
    arms = {side: PiperRosArm(station, side) for side in SIDES}
    for arm in arms.values():
        arm.connect()
    arms["left"].take_control(10)
    q = list(station.q["left"])
    arms["left"].enter_stream(q)
    arms["left"].send_stream([*q[:5], q[5] + 0.001])
    arms["left"].leave_stream(q)
    assert [len(c) for c in station.commands["left"]] == [7, 7, 7]
    assert {c[6] for c in station.commands["left"]} == {GRIPPER}
    arms["right"].close()  # never targeted: nothing to revoke yet
    assert ("set_commanding", False) not in station.calls
    arms["left"].close()
    assert station.calls[-1] == ("set_commanding", False)
    assert station.session is None


@pytest.mark.parametrize("entry", ["enter_stream", "hold"])
@pytest.mark.parametrize(
    ("reading", "configured", "expected"),
    [(-0.001, None, 0.0), (0.103, None, 0.1), (0.05, None, 0.05), (0.09, 0.08, 0.08)],
)
def test_entry_gripper_target_obeys_station_limits(
    monkeypatch, entry, reading, configured, expected
):
    station = FakeStation()
    q = station.q["left"]
    status, age = station.status()
    if configured is not None:
        status["command_open_max_m"] = configured
    monkeypatch.setattr(station, "status", lambda: (status, age))
    monkeypatch.setattr(station, "state", lambda side: (time.time(), [*q, reading]))
    arm = PiperRosArm(station, "left")
    getattr(arm, entry)(q)
    assert station.commands["left"] == [[*q, expected]]


def test_control_is_taken_again_once_the_node_has_verified_its_hold():
    """Back to back runs, as `home` and then at once `run`: the first run's revoke starts a hold
    that the node verifies before it prepares again."""
    station = FakeStation(hold_settle_s=0.3)
    first = PiperRosArm(station, "left")
    first.connect()
    first.take_control(10)
    first.enter_stream(list(station.q["left"]))
    first.close()
    assert station.hold == "requested"
    second = PiperRosArm(station, "left")
    second.connect()
    start = time.monotonic()
    second.take_control(10)
    assert time.monotonic() - start >= 0.25
    assert [c for c in station.calls if c[0] == "prepare"] == [("prepare", None)] * 2
    assert second.read().controlled


def test_clipped_targets_are_a_communication_problem(monkeypatch):
    station = FakeStation()
    arm = PiperRosArm(station, "left")
    arm.connect()
    arm.take_control(10)
    assert arm.comm_problem() is None
    monkeypatch.setattr(station, "send_delay", lambda side: 2 * client.SEND_LATE_S)
    assert isinstance(arm.comm_problem(), CommandDelay)
    station.clipped["left"] += 2
    problem = arm.comm_problem()
    assert "2 targets clipped" in problem and not isinstance(problem, CommandDelay)


def test_a_probe_tour_runs_through_the_station_node_interface(tmp_path):
    from r2s2r.real2sim.capture import js_motion

    station = FakeStation()
    arms = {side: PiperRosArm(station, side) for side in SIDES}
    for arm in arms.values():
        arm.connect()
    start = list(station.q["left"])
    log = js_motion.RunLog(tmp_path / "run")
    summary = js_motion.Executor(arms, js_motion.MotionConfig(), log).run(
        None, ["left"], routes={"left": (start, js_motion.probe_route(start))}
    )
    for arm in arms.values():
        arm.close()
    log.close(summary)
    assert summary["result"] == "completed", summary["reason"]
    assert station.calls[:2] == [("prepare", None), ("set_commanding", True)]
    assert station.calls[-1] == ("set_commanding", False)
    assert station.commands["right"] == []
    assert max(abs(a - b) for a, b in zip(station.q["left"], start, strict=True)) < math.radians(
        0.3
    )


class FakeJointState:
    def __init__(self):
        self.header = SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0))
        self.name: list[str] = []
        self.position: list[float] = []


class FakePublisher:
    def __init__(self):
        self.sent: list[tuple[int, list[float]]] = []

    def publish(self, msg):
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        self.sent.append((stamp, list(msg.position)))


class StuckOncePublisher(FakePublisher):
    """Its first publish takes ``stuck_s``, as a DDS write can while a reader is matched."""

    def __init__(self, stuck_s):
        super().__init__()
        self.stuck_s = stuck_s

    def publish(self, msg):
        if not self.sent:
            time.sleep(self.stuck_s)
        super().publish(msg)


def sending_link(publishers):
    link = RosLink("/test/piper")
    link._msgs = {"JointState": FakeJointState}
    link._pubs = publishers
    thread = threading.Thread(target=link._sender, daemon=True)
    thread.start()
    return link, thread


def stop_sending(link, thread):
    link._stop.set()
    link._wake.set()
    thread.join(timeout=2.0)


def test_the_link_resends_the_last_target_until_it_is_released():
    link, thread = sending_link({side: FakePublisher() for side in SIDES})
    target = [0.1] * 6 + [GRIPPER]
    link.command("left", target)
    time.sleep(0.3)
    link.release("left")
    sent = len(link._pubs["left"].sent)
    time.sleep(0.15)
    stop_sending(link, thread)
    assert sent >= 5  # the first send and a resend every KEEPALIVE_S
    assert len(link._pubs["left"].sent) == sent  # nothing after the release
    stamps = [s for s, _ in link._pubs["left"].sent]
    assert stamps == sorted(stamps) and len(set(stamps)) == len(stamps)
    assert all(p == target for _, p in link._pubs["left"].sent)
    assert link._pubs["right"].sent == []
    with pytest.raises(ValueError):
        link.command("left", [0.1] * 6)


def test_a_stuck_publish_holds_neither_the_loop_nor_the_feedback_and_is_reported():
    link, thread = sending_link({"left": StuckOncePublisher(0.3), "right": FakePublisher()})
    arm = PiperRosArm(link, "left")
    target = [0.1] * 6 + [GRIPPER]
    began = time.monotonic()
    link.command("left", target)  # the sender takes it and is stuck in the publish
    time.sleep(0.05)
    newer = [0.2] * 6 + [GRIPPER]
    link.command("left", newer)  # kept for the sender; never waits for the stuck publish
    link.status()
    link.state("left")
    assert time.monotonic() - began < 0.15
    time.sleep(0.15)
    assert link.send_delay("left") > client.SEND_LATE_S
    assert "targets not sent" in (arm.comm_problem() or "")
    time.sleep(0.3)  # the publish returns; the newest target goes out at once
    assert link.send_delay("left") < client.SEND_LATE_S and arm.comm_problem() is None
    stop_sending(link, thread)
    assert link._pubs["left"].sent[-1][1] == newer
    assert link.publish_s_max >= 0.3


def _info(model="plumb_bob", d=(0.0,) * 5):
    return SimpleNamespace(
        width=640,
        height=480,
        k=[600.0, 0, 320.0, 0, 601.0, 240.0, 0, 0, 1.0],
        d=list(d),
        distortion_model=model,
    )


def test_camera_info_becomes_the_capture_record():
    record = camera_intrinsics(_info())
    assert record["K"] == [[600.0, 0.0, 320.0], [0.0, 601.0, 240.0], [0.0, 0.0, 1.0]]
    assert record["D"] == [0.0] * 5 and record["distortion"] == "plumb_bob"
    unpublished = camera_intrinsics(_info(model="", d=()))
    assert unpublished["D"] == [0.0] * 5 and unpublished["distortion"] == UNPUBLISHED_DISTORTION


def _image(value: int, encoding="bgr8", pad=0, stamp=(1, 500_000_000)):
    w, h = 4, 3
    pixel = [value, value + 1, value + 2]
    rows = []
    for _ in range(h):
        rows += pixel * w + [0] * pad
    return SimpleNamespace(
        width=w,
        height=h,
        step=w * 3 + pad,
        encoding=encoding,
        data=bytes(rows),
        header=SimpleNamespace(stamp=SimpleNamespace(sec=stamp[0], nanosec=stamp[1])),
    )


def test_images_are_decoded_to_bgr_with_row_padding():
    bgr = image_array(_image(10, pad=2))
    assert bgr.shape == (3, 4, 3) and bgr[0, 0].tolist() == [10, 11, 12]
    rgb = image_array(_image(10, encoding="rgb8"))
    assert rgb[0, 0].tolist() == [12, 11, 10]
    with pytest.raises(ValueError):
        image_array(SimpleNamespace(encoding="16UC1"))


def test_a_capture_request_keeps_the_next_frames_of_every_camera(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.setattr(client, "CAPTURE_SKIP_S", 0.0)
    cameras = PiperRosCameras(RosLink("/test"))
    for role in cameras.roles:
        cameras._on_info(role, _info())
    cameras.request(tmp_path, "001-a", 2)
    for k in range(3):
        for role in cameras.roles:
            cameras._on_image(role, _image(10 * k))
    reply = None
    end = time.monotonic() + 5.0
    while reply is None and time.monotonic() < end:
        reply = cameras.poll()
        time.sleep(0.01)
    cameras.close()
    assert reply is not None and "frames" in reply, reply
    assert sorted({f["camera"] for f in reply["frames"]}) == ["front", "left", "right"]
    assert len(reply["frames"]) == 6 and all(f["t"] == 1.5 for f in reply["frames"])
    import cv2

    first = cv2.imread(str(tmp_path / "001-a" / "front-00-rgb.png"))
    assert np.array_equal(first[0, 0], [0, 1, 2])


def test_a_capture_without_frames_times_out(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "CAPTURE_TIMEOUT_S", 0.05)
    cameras = PiperRosCameras(RosLink("/test"))
    cameras.request(tmp_path, "002-b", 2)
    time.sleep(0.1)
    reply = cameras.poll()
    assert reply["label"] == "002-b" and "frames within" in reply["error"]
