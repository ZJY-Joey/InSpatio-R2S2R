"""The wiring of the PiPER safety guarantees, with stand-ins for rclpy and the ROS messages.

The code-policy bridge node must refuse every motion entry unless the station safety node alone
reads the command topics, and must stamp what it publishes with the monotonic clock; the station
safety node must drop a command that is stale on that clock before it reaches the worker. The
functions behind these checks have tests of their own (``code_policy/test_piper_transport.py``,
``tests/unit/hardware/piper/ros2/test_node_clock.py``). Here the two node classes themselves run,
so that a call left out of an entry point or of the command callback fails a test. No ROS is
needed; the file sits here and not in ``code_policy/`` because building the bridge node imports
OpenCV, which the desktop role that runs ``code_policy/`` does not install.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from r2s2r.deploy.robots.piper import code_policy_bridge as bridge
from r2s2r.hardware.piper.ros2 import node as station
from r2s2r.hardware.piper.ros2.config import Settings

pytestmark = pytest.mark.fast

NS = bridge.DEFAULT_NAMESPACE
SAFETY_NODE = (bridge.SAFETY_NODE_NAME, NS)
STATION_STATUS = {"backend": "socketcan", "operations": ["connect", "prepare", "start_command"]}
Q = [0.0, 0.1, -0.2, 0.3, 0.0, 0.1]
FOUR_ARMS = {"left_leader": "a", "left_follower": "b", "right_leader": "c", "right_follower": "d"}
TWO_ARMS = {"left_follower": "b", "right_follower": "d"}


class Message:
    """A ROS message as the nodes use one: a stamped header and free fields."""

    def __init__(self) -> None:
        self.header = SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0), frame_id="")
        self.name: list[str] = []
        self.position: list[float] = []
        self.data = ""


class Service:
    """``Trigger`` and ``SetBool``: only their request type is used."""

    class Request:
        data = None


class Node:
    """What the two nodes use of ``rclpy.node.Node``; it records what they do."""

    def __init__(self, name: str, namespace: str = "") -> None:
        self.name, self.namespace = name, namespace
        self.published: list[tuple[str, Message]] = []
        self.subscriptions: dict = {}
        self.services: dict = {}
        self.requests: list[tuple[str, object]] = []
        self.timers: list = []
        self.command_readers: dict[str, list[tuple[str, str]]] = {}

    def create_publisher(self, _type, topic, _qos):
        return SimpleNamespace(publish=lambda message: self.published.append((topic, message)))

    def create_subscription(self, _type, topic, callback, _qos) -> None:
        self.subscriptions[topic] = callback

    def create_service(self, _type, name, handler) -> None:
        self.services[name] = handler

    def create_timer(self, _period, callback) -> None:
        self.timers.append(callback)

    def create_client(self, _type, name):
        def call_async(request):
            self.requests.append((name, request))
            reply = SimpleNamespace(success=True, message="done")
            return SimpleNamespace(done=lambda: True, result=lambda: reply)

        return SimpleNamespace(
            wait_for_service=lambda timeout_sec=None: True, call_async=call_async
        )

    def get_logger(self):
        return SimpleNamespace(info=lambda *_: None)

    def get_subscriptions_info_by_topic(self, topic):
        readers = self.command_readers.get(topic, [])
        return [SimpleNamespace(node_name=name, node_namespace=ns) for name, ns in readers]

    def destroy_node(self) -> None:
        return None


@pytest.fixture
def ros(monkeypatch):
    """Stand-ins for the ROS modules that the two nodes import when they are built."""
    policy = SimpleNamespace(BEST_EFFORT=1, RELIABLE=2, VOLATILE=3, TRANSIENT_LOCAL=4, KEEP_LAST=5)
    stand_ins = {
        "rclpy.node": SimpleNamespace(Node=Node),
        "rclpy.qos": SimpleNamespace(
            QoSProfile=lambda **_: None,
            ReliabilityPolicy=policy,
            DurabilityPolicy=policy,
            HistoryPolicy=policy,
        ),
        "sensor_msgs.msg": SimpleNamespace(JointState=Message, Image=Message, CameraInfo=Message),
        "std_msgs.msg": SimpleNamespace(String=Message),
        "std_srvs.srv": SimpleNamespace(Trigger=Service, SetBool=Service),
    }
    for name, module in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, module)


# --- The code-policy bridge node ---------------------------------------------------------------


def bridge_node(*, status=STATION_STATUS, readers=(SAFETY_NODE,), allow_command: bool = True):
    """The bridge node next to a station whose status and command-topic readers are given."""
    node = bridge._create_ros2_bridge_node(
        namespace=NS, allow_command=allow_command, rs_mgr=object()
    )
    if status is not None:
        node._on_status(SimpleNamespace(data=json.dumps(status)))
    for side in bridge.FOLLOWER_SIDES:
        node.command_readers[f"{NS}/{side}/command"] = list(readers)
    return node


def trajectory(side: str) -> dict:
    return {"side": side, "waypoints": [Q], "dt_s": 0.005, "stream_hz": 200.0}


BIMANUAL = {"left_waypoints": [Q], "right_waypoints": [Q], "dt_s": 0.005, "stream_hz": 200.0}
COMMAND = {"left_follower": {"q": Q, "gripper_m": 0.05}, "right_follower": {"q": Q, "gripper_m": 9}}
# Every entry of the bridge that moves the arms or lets them be moved.
MOTION = {
    "execute_trajectory": lambda node: node.execute_trajectory(trajectory("left_follower")),
    "execute_bimanual_trajectory": lambda node: node.execute_bimanual_trajectory(dict(BIMANUAL)),
    "publish_command": lambda node: node.publish_command(dict(COMMAND)),
    "trigger_prepare": lambda node: node.trigger_prepare(),
    "trigger_home_all": lambda node: node.trigger_home_all(),
    "set_commanding": lambda node: node.set_commanding(True),
}
# What the HTTP bridge maps onto them.
MOTION_REQUESTS = {
    "/execute_trajectory": trajectory("left_follower"),
    "/execute_bimanual_trajectory": BIMANUAL,
    "/command": COMMAND,
    "/prepare": {},
    "/home_all": {},
    "/set_commanding": {"data": True},
}
UNPROTECTED = {
    "no_station_node": {"status": None},
    "status_of_another_program": {"status": {"phase": "connected"}},
    "second_reader": {"readers": (SAFETY_NODE, ("piper_ctrl_single_node", "/"))},
    "no_reader": {"readers": ()},
}


@pytest.mark.parametrize("entry", MOTION)
@pytest.mark.parametrize("station_state", UNPROTECTED)
def test_bridge_refuses_every_motion_entry_without_the_safety_node(ros, entry, station_state):
    node = bridge_node(**UNPROTECTED[station_state])

    with pytest.raises(bridge.UnprotectedHardwareError, match="SAFETY: refusing to command"):
        MOTION[entry](node)

    assert node.published == []  # no target left the bridge
    assert node.requests == []  # and no service of the station was called


@pytest.mark.parametrize(("namespace", "prefix"), [(NS.strip("/") + "/", NS), ("/", "")])
def test_bridge_namespace_resolves_to_the_safety_node(ros, namespace, prefix):
    node = bridge._create_ros2_bridge_node(namespace=namespace, rs_mgr=object())
    assert f"{prefix}/status" in node.subscriptions
    readers = {side: [(bridge.SAFETY_NODE_NAME, prefix or "/")] for side in bridge.FOLLOWER_SIDES}
    assert bridge.station_guard(namespace, STATION_STATUS, readers)["ok"]


def test_bridge_stops_and_disconnects_whatever_the_station_looks_like(ros):
    node = bridge_node(status=None, readers=())

    assert node.trigger_stop_motion()["ok"] and node.trigger_hold()["ok"]
    assert node.set_commanding(False)["ok"] and node.trigger_disconnect()["ok"]

    called = [name for name, _ in node.requests]
    assert called == [
        f"{NS}/{name}" for name in ("stop_motion", "hold", "set_commanding", "disconnect")
    ]
    assert node.requests[2][1].data is False


@pytest.mark.parametrize("entry", MOTION)
def test_a_read_only_bridge_moves_nothing_even_next_to_the_safety_node(ros, entry):
    node = bridge_node(allow_command=False)

    with pytest.raises(PermissionError, match="(?i)read-only mode"):
        MOTION[entry](node)

    assert node.published == [] and node.requests == []


def test_a_guarded_bridge_stamps_its_targets_with_the_monotonic_clock(ros):
    node = bridge_node()
    before = time.monotonic_ns()

    reply = node.publish_command(dict(COMMAND))

    after = time.monotonic_ns()
    assert reply == {"ok": True, "published": ["left_follower", "right_follower"]}
    (left_topic, left), (right_topic, right) = node.published
    assert (left_topic, right_topic) == tuple(f"{NS}/{s}/command" for s in bridge.FOLLOWER_SIDES)
    assert left.position == [*Q, 0.05]
    assert right.position == [*Q, bridge.DEFAULT_MAX_GRIPPER_M]  # the gripper target is clamped
    for message in (left, right):
        assert message.header.frame_id.startswith(bridge.MONOTONIC_FRAME)
        sent = int(message.header.frame_id.removeprefix(bridge.MONOTONIC_FRAME))
        assert before <= sent <= after
        assert message.header.stamp.sec > 0  # the wall-clock stamp is there too


def test_the_bridge_keeps_a_target_fresh_until_it_is_told_to_stop(ros):
    node = bridge_node()
    (keep_fresh,) = node.timers  # the 100 Hz timer of a commanding bridge
    node.publish_command({"left_follower": {"q": Q, "gripper_m": 0.05}})
    del node.published[:]

    keep_fresh()
    assert [topic for topic, _ in node.published] == [f"{NS}/left_follower/command"]
    assert node.published[0][1].header.frame_id.startswith(bridge.MONOTONIC_FRAME)

    node.trigger_stop_motion()
    del node.published[:]
    keep_fresh()
    assert node.published == []  # nothing is repeated after a stop


def test_a_guarded_trajectory_streams_stamped_targets_to_one_arm(ros):
    node = bridge_node()

    reply = node.execute_trajectory(trajectory("right_follower"))

    assert reply["ok"] and reply["completed"] and reply["steps_sent"] == len(node.published) >= 1
    assert {topic for topic, _ in node.published} == {f"{NS}/right_follower/command"}
    for _, message in node.published:
        assert message.header.frame_id.startswith(bridge.MONOTONIC_FRAME)
        assert len(message.position) == 7


def test_a_trajectory_that_follows_another_starts_from_the_last_target_sent(ros):
    """The arm trails its target. A chunk that restarted from the measured pose would step the
    target backwards at every chunk boundary."""
    node = bridge_node()
    side = "left_follower"
    node.joint_states[side] = {"q": [0.0] * 6, "gripper_m": 0.05}  # measured: behind the target
    first, second = [0.1] * 6, [0.2] * 6
    chunk = {"side": side, "gripper_m": 0.05, "dt_s": 0.02, "stream_hz": 100.0}

    node.execute_trajectory({**chunk, "waypoints": [first]})
    del node.published[:]
    node.execute_trajectory({**chunk, "waypoints": [second]})

    sent = [message.position[0] for _, message in node.published]
    assert sent == pytest.approx([0.15, 0.2])  # from 0.1 on, never back toward the measured 0.0


def test_a_trajectory_after_a_pause_starts_from_the_measured_pose(ros):
    node = bridge_node()
    side = "left_follower"
    node.joint_states[side] = {"q": [0.0] * 6, "gripper_m": 0.05}
    stale = time.monotonic() - 2 * bridge.CHUNK_JOIN_MAX_AGE_S
    node._last_cmd[side] = ([0.1] * 6 + [0.05], stale)

    node.execute_trajectory(
        {
            "side": side,
            "waypoints": [[0.2] * 6],
            "gripper_m": 0.05,
            "dt_s": 0.02,
            "stream_hz": 100.0,
        }
    )

    assert [m.position[0] for _, m in node.published] == pytest.approx([0.1, 0.2])  # from 0.0


def test_a_bimanual_trajectory_that_follows_another_starts_from_the_last_targets(ros):
    node = bridge_node()
    for side in bridge.FOLLOWER_SIDES:
        node.joint_states[side] = {"q": [0.0] * 6, "gripper_m": 0.05}
    chunk = {"left_gripper_m": 0.05, "right_gripper_m": 0.05, "dt_s": 0.02, "stream_hz": 100.0}

    node.execute_bimanual_trajectory(
        {**chunk, "left_waypoints": [[0.1] * 6], "right_waypoints": [[-0.1] * 6]}
    )
    del node.published[:]
    node.execute_bimanual_trajectory(
        {**chunk, "left_waypoints": [[0.2] * 6], "right_waypoints": [[-0.2] * 6]}
    )

    left = [m.position[0] for topic, m in node.published if "left_follower" in topic]
    right = [m.position[0] for topic, m in node.published if "right_follower" in topic]
    assert left == pytest.approx([0.15, 0.2]) and right == pytest.approx([-0.15, -0.2])


def post(port: int, path: str, body: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_the_http_bridge_answers_403_to_motion_without_the_safety_node(ros):
    node = bridge_node(status=None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), bridge.make_handler(node))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        for path, body in MOTION_REQUESTS.items():
            code, reply = post(port, path, body)
            assert code == 403, path
            assert "SAFETY: refusing to command the arms" in reply["error"], path
        assert post(port, "/stop_motion", {})[0] == 200  # stopping is never refused
    finally:
        server.shutdown()
        server.server_close()
    assert node.published == []
    assert [name for name, _ in node.requests] == [f"{NS}/stop_motion"]


def test_the_http_bridge_runs_one_trajectory_at_a_time(ros, monkeypatch):
    """Two trajectories at once would send the arms interleaved targets."""
    node = bridge_node()
    started, finish = threading.Event(), threading.Event()
    run = node.execute_trajectory

    def slow(body):
        started.set()
        assert finish.wait(5)
        return run(body)

    monkeypatch.setattr(node, "execute_trajectory", slow)
    server = ThreadingHTTPServer(("127.0.0.1", 0), bridge.make_handler(node))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    replies = []
    try:
        port = server.server_address[1]
        first = threading.Thread(
            target=lambda: replies.append(
                post(port, "/execute_trajectory", trajectory("left_follower"))
            )
        )
        first.start()
        assert started.wait(5)

        code, reply = post(port, "/execute_bimanual_trajectory", BIMANUAL)
        assert code == 409 and "already running" in reply["error"]
        assert post(port, "/stop_motion", {})[0] == 200  # a stop never waits for a trajectory
        assert node.published == []

        finish.set()
        first.join(5)
        assert replies[0][0] == 200
        # The slot is free by the time a client has its reply, so chunks can follow at once.
        for _ in range(20):
            assert post(port, "/execute_bimanual_trajectory", BIMANUAL)[0] == 200
        # A refused trajectory gives the slot back too.
        assert post(port, "/execute_trajectory", trajectory("elbow"))[0] == 400
        assert post(port, "/execute_trajectory", trajectory("left_follower"))[0] == 200
    finally:
        finish.set()
        server.shutdown()
        server.server_close()


# --- The station safety node -------------------------------------------------------------------

MS = 1_000_000


class Clock:
    """In place of the ``time`` module of a node: both clocks stand still until they are moved."""

    def __init__(self) -> None:
        self.wall_ns = 1_800_000_000 * 1_000_000_000
        self.mono_ns = 5_000 * 1_000_000_000

    def advance(self, ms: float, *, wall_step_ms: float = 0.0) -> None:
        """Let ``ms`` pass; ``wall_step_ms`` is how far the wall clock was set meanwhile."""
        self.mono_ns += round(ms * MS)
        self.wall_ns += round((ms + wall_step_ms) * MS)

    def time_ns(self) -> int:
        return self.wall_ns

    def monotonic_ns(self) -> int:
        return self.mono_ns

    def time(self) -> float:
        return self.wall_ns / 1e9

    def monotonic(self) -> float:
        return self.mono_ns / 1e9

    def sleep(self, seconds: float) -> None:
        self.advance(seconds * 1e3)


class Worker:
    """In place of the worker process: it records what the node hands it."""

    def __init__(self, settings, backend) -> None:
        self.commands: list[tuple[str, list[float], int]] = []
        self.requested: list[str] = []

    def command(self, side, position, origin_ns) -> None:
        self.commands.append((side, position, origin_ns))

    def request(self, command):
        self.requested.append(command)
        return {"phase": "ready"}

    def close(self) -> None:
        return None


@pytest.fixture
def clock(monkeypatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(station, "time", clock)
    return clock


def station_node(monkeypatch, settings: Settings | None = None, backend: str = "sim"):
    monkeypatch.setattr(station, "WorkerClient", Worker)
    return station.build_node(settings or Settings(adapters=dict(FOUR_ARMS)), backend)


def command(clock: Clock, *, monotonic: bool = True, stamped: bool = True, width: int = 7):
    """A policy command sent now: its sender's monotonic time in the frame, the wall clock in
    the stamp. ``monotonic=False`` is a publisher that only stamps; ``stamped=False`` neither."""
    message = Message()
    message.position = [0.01 * index for index in range(width)]
    if stamped:
        message.header.stamp.sec, message.header.stamp.nanosec = divmod(clock.wall_ns, 10**9)
    if monotonic:
        message.header.frame_id = f"{station.MONOTONIC_FRAME}{clock.mono_ns}"
    return message


def test_station_reports_the_configured_gripper_command_limit(ros, monkeypatch):
    node = station_node(monkeypatch, Settings(adapters=FOUR_ARMS, gripper_open_max_m=0.075))
    node.worker.snapshot = lambda: {"states": {}, "targets": {}, "phase": "ready"}
    node._publish()
    topic, report = node.published[-1]
    assert topic == "status"
    assert json.loads(report.data)["command_open_max_m"] == 0.075


def test_station_node_hands_a_fresh_command_to_the_worker_with_its_send_time(
    ros, clock, monkeypatch
):
    node = station_node(monkeypatch)
    sent = clock.mono_ns
    message = command(clock)

    clock.advance(2)
    node.subscriptions["left_follower/command"](message)
    clock.advance(48)  # 50 ms old: the oldest command that may still move an arm
    node.subscriptions["right_follower/command"](message)

    assert node.worker.commands == [
        ("left", message.position, sent),
        ("right", message.position, sent),
    ]


def test_station_node_drops_a_stale_command_before_it_reaches_the_worker(ros, clock, monkeypatch):
    node = station_node(monkeypatch)
    message = command(clock)

    clock.advance(51)
    node.subscriptions["left_follower/command"](message)

    assert node.worker.commands == []


@pytest.mark.parametrize(
    "kind",
    [
        "monotonic_from_the_future",
        "wall_only_stale",
        "wall_only_from_the_future",
        "unstamped",
        "six_values",
    ],
)
def test_station_node_drops_what_it_cannot_date_or_place(ros, clock, monkeypatch, kind):
    node = station_node(monkeypatch)
    deliver = node.subscriptions["left_follower/command"]

    if kind == "monotonic_from_the_future":
        clock.advance(1)
        message = command(clock)
        clock.advance(-1)
    elif kind == "wall_only_stale":
        message = command(clock, monotonic=False)
        clock.advance(51)
    elif kind == "wall_only_from_the_future":
        message = command(clock, monotonic=False)
        clock.advance(1, wall_step_ms=-2)  # the wall clock was set back past the stamp
    elif kind == "unstamped":
        message = command(clock, monotonic=False, stamped=False)
    else:
        message = command(clock, width=6)  # fresh, but not six joints and a gripper
    deliver(message)
    assert node.worker.commands == []

    deliver(command(clock))  # the same callback does let a fresh command through
    assert len(node.worker.commands) == 1


def test_station_node_falls_back_to_the_wall_clock_for_a_publisher_that_only_stamps(
    ros, clock, monkeypatch
):
    node = station_node(monkeypatch)
    message = command(clock, monotonic=False)
    clock.advance(10)

    node.subscriptions["left_follower/command"](message)

    ((_, _, origin_ns),) = node.worker.commands
    assert origin_ns == clock.mono_ns - 10 * MS  # its age on the wall clock, on the monotonic one


@pytest.mark.parametrize("wall_step_ms", [-3_600_000.0, -40.0, 40.0, 3_600_000.0])
def test_station_node_trusts_the_monotonic_clock_over_a_stepped_wall_clock(
    ros, clock, monkeypatch, wall_step_ms
):
    node = station_node(monkeypatch)
    deliver = node.subscriptions["left_follower/command"]

    fresh = command(clock)
    clock.advance(5, wall_step_ms=wall_step_ms)  # sent 5 ms ago; the wall clock was set since
    deliver(fresh)
    assert len(node.worker.commands) == 1

    queued = command(clock)
    clock.advance(2_000, wall_step_ms=-2_000)  # queued 2 s; the wall stamp still looks new
    deliver(queued)
    assert len(node.worker.commands) == 1


def test_what_the_bridge_publishes_passes_the_station_node_until_it_is_stale(
    ros, clock, monkeypatch
):
    """The two ends of the policy command path, joined: bridge target, station callback, worker."""
    monkeypatch.setattr(bridge, "time", clock)
    sender, receiver = bridge_node(), station_node(monkeypatch)
    sent = clock.mono_ns

    sender.publish_command({"left_follower": {"q": Q, "gripper_m": 0.05}})
    ((topic, message),) = sender.published
    deliver = receiver.subscriptions[topic.removeprefix(f"{NS}/")]
    clock.advance(10, wall_step_ms=-5_000)  # 10 ms on the way, and the wall clock was set back
    deliver(message)

    assert receiver.worker.commands == [("left", [*Q, 0.05], sent)]
    clock.advance(41)
    deliver(message)  # the same target 51 ms after it was sent
    assert len(receiver.worker.commands) == 1


def call(node, service: str, data=None) -> SimpleNamespace:
    reply = SimpleNamespace(success=None, message="")
    return node.services[service](SimpleNamespace(data=data), reply)


@pytest.mark.parametrize("backend", ["sim", "socketcan"])
def test_station_node_without_leaders_offers_policy_control_but_no_following_or_homing(
    ros, monkeypatch, backend
):
    """On hardware with follow and hold switched on, and in simulation, which needs no switch."""
    followers = Settings(
        adapters=dict(TWO_ARMS),
        followers_only=True,
        hardware_follow_enabled=backend == "socketcan",
        hardware_hold_enabled=backend == "socketcan",
    )
    node = station_node(monkeypatch, followers, backend=backend)

    following = call(node, "set_following", True)
    homing = call(node, "home_all")
    assert following.success is False and "no leader arms" in following.message
    assert homing.success is False and "homing is not enabled" in homing.message
    assert node.worker.requested == []  # neither reached the worker

    assert call(node, "set_commanding", True).success is True
    assert call(node, "stop_motion").success is True
    assert node.worker.requested == ["start_command", "stop_motion"]


def test_station_node_on_hardware_refuses_motion_until_follow_and_hold_are_enabled(
    ros, monkeypatch
):
    node = station_node(monkeypatch, Settings(adapters=dict(FOUR_ARMS)), backend="socketcan")

    for service, data in (("prepare", None), ("set_commanding", True), ("set_following", True)):
        reply = call(node, service, data)
        assert reply.success is False and "must both be enabled" in reply.message, service
    assert call(node, "stop_motion").success is False  # hold is off too: nothing to hold with
    assert node.worker.requested == []
    assert call(node, "connect").success is True  # connecting moves nothing
    assert node.worker.requested == ["connect"]
