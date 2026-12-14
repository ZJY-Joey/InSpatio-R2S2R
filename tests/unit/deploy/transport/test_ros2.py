"""Tests for ROS2 transport helpers."""

from __future__ import annotations

import functools
import json
import sys
import tempfile
import threading
import types
from collections import deque
from pathlib import Path

import numpy as np
import pytest

import r2s2r.deploy.robots.models  # noqa: F401  (registers r2s2r.deploy.robots.models)
import r2s2r.deploy.runtime.transport.ros2 as ros2
import r2s2r.deploy.runtime.transport.utils as transport_utils
from r2s2r.deploy.robots.registry import ROBOT_REGISTRY
from r2s2r.deploy.runtime.config import load_config
from r2s2r.deploy.runtime.types import CollectionRawImage, Observation

_CONFIGS_DIR = Path(__file__).resolve().parents[4] / "src/r2s2r/deploy/runtime/configs"
_PIPER_DEPLOY = _CONFIGS_DIR / "01_deploy" / "dual_agilex_piper" / "openpi_qpos.py"

# A ROS 2 collection setup for the dual-arm agilex_piper model whose grippers have their own
# state/command topics and whose action gripper comes from the operator. No shipped config has
# this layout, so the tests write it once to a temporary file.
_SPLIT_GRIPPER_COLLECTION_TEXT = """
_base_ = [{defaults!r}]

console = dict(initial_tab="collect")

robot = dict(type="agilex_piper", gripper_open=100.0)

transport = dict(
    type="ros2",
    resize_pad=False,
    image_layout="hwc",
    topics=dict(
        camera_topics=dict(
            front="/hdas/camera_head/right_raw/image_raw_color/compressed",
            left_wrist="/hdas/camera_wrist_left/color/image_raw/compressed",
            right_wrist="/hdas/camera_wrist_right/color/image_raw/compressed",
        ),
        group_topics=dict(
            left_arm=dict(
                state_topic="/hdas/feedback_arm_left",
                command_topic="/motion_target/target_joint_state_arm_left",
                eef_state_topic="/relaxed_ik/motion_control/pose_ee_arm_left",
                gripper_state_topic="/hdas/feedback_gripper_left",
                gripper_command_topic="/motion_target/target_position_gripper_left",
                hil_input_topic="/inspatio/hil/input_joint_state_arm_left",
            ),
            right_arm=dict(
                state_topic="/hdas/feedback_arm_right",
                command_topic="/motion_target/target_joint_state_arm_right",
                eef_state_topic="/relaxed_ik/motion_control/pose_ee_arm_right",
                gripper_state_topic="/hdas/feedback_gripper_right",
                gripper_command_topic="/motion_target/target_position_gripper_right",
                hil_input_topic="/inspatio/hil/input_joint_state_arm_right",
            ),
        ),
    ),
)

collection = dict(
    storage=dict(
        log_dir="work_dirs/collection/split_gripper",
        fps=15,
        save_queue_max=15,
        image_height=360,
        image_width=640,
    ),
    schema=dict(
        robot_type="agilex_piper",
        min_episode_frames=10,
        arms=dict(left_arm="left", right_arm="right"),
        cameras=dict(
            cam_high="observation.images.cam_high",
            cam_left_wrist="observation.images.cam_left_wrist",
            cam_right_wrist="observation.images.cam_right_wrist",
        ),
        columns=dict(
            qpos="observations.state.qpos",
            eef="observations.state.eef",
            action_qpos="action.qpos",
            action_eef="action.eef",
        ),
    ),
    transport=dict(
        ros2=dict(
            max_frame_skew_sec=0.3,
            groups=dict(
                left_arm=dict(
                    qpos_topic="/hdas/feedback_arm_left",
                    qpos_gripper_topic="/hdas/feedback_gripper_left",
                    eef_topic="/relaxed_ik/motion_control/pose_ee_arm_left",
                    action_qpos_topic="/motion_target/target_joint_state_arm_left",
                    action_qpos_gripper_source="operator",
                    action_qpos_gripper_topic=None,
                    action_qpos_gripper_binary=True,
                    action_eef_topic="/relaxed_ik/motion_control/pose_ee_arm_left",
                ),
                right_arm=dict(
                    qpos_topic="/hdas/feedback_arm_right",
                    qpos_gripper_topic="/hdas/feedback_gripper_right",
                    eef_topic="/relaxed_ik/motion_control/pose_ee_arm_right",
                    action_qpos_topic="/motion_target/target_joint_state_arm_right",
                    action_qpos_gripper_source="operator",
                    action_qpos_gripper_topic=None,
                    action_qpos_gripper_binary=True,
                    action_eef_topic="/relaxed_ik/motion_control/pose_ee_arm_right",
                ),
            ),
        ),
    ),
)

rollout = dict(
    storage=dict(
        enabled=True,
        log_dir="work_dirs/rollout/split_gripper",
        fps=15,
        save_queue_max=15,
        async_save=True,
        image_height=360,
        image_width=640,
    ),
    intervention=dict(control_mode="relative"),
)

operator_control = dict(enabled=True, action_topic="/inspatio/operator_action")
"""


@functools.cache
def _split_gripper_collection() -> Path:
    """The split-gripper collection config above, written once per test session."""
    path = Path(tempfile.mkdtemp(prefix="ros2_split_gripper_")) / "split_gripper_collection.py"
    defaults = str(_CONFIGS_DIR / "00_base" / "defaults.py")
    path.write_text(_SPLIT_GRIPPER_COLLECTION_TEXT.format(defaults=defaults), encoding="utf-8")
    return path


class _FakeQoSProfile:
    def __init__(self, depth, reliability, durability):
        self.depth = depth
        self.reliability = reliability
        self.durability = durability


class _FakeNode:
    def __init__(self):
        self.subscriptions = []
        self.publishers = []
        self.publishers_by_topic = {}
        self.clock_stamp = types.SimpleNamespace(sec=0, nanosec=0)

    def get_clock(self):
        return types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(
                to_msg=lambda: types.SimpleNamespace(
                    sec=self.clock_stamp.sec,
                    nanosec=self.clock_stamp.nanosec,
                )
            )
        )

    def create_subscription(self, msg_type, topic, callback, qos):
        self.subscriptions.append((msg_type, topic, callback, qos))

    def create_publisher(self, msg_type, topic, qos):
        publisher = _FakePublisher()
        self.publishers.append((msg_type, topic, qos))
        self.publishers_by_topic[topic] = publisher
        return publisher


class _FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)

    def destroy(self):
        pass


class _FakeJointState:
    def __init__(self):
        self.header = types.SimpleNamespace(stamp=None)
        self.name = []
        self.position = []


def _stamped_msg(sec: int, position=None, nanosec: int = 0):
    stamp = types.SimpleNamespace(sec=sec, nanosec=nanosec)
    if position is None:
        position = [0.0]
    return types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp), position=position)


def _compressed_msg(sec: int, data: bytes):
    msg = _stamped_msg(sec)
    msg.data = data
    return msg


def _image_msg(pixels: np.ndarray, encoding: str, pad: int = 0, data_type=bytes):
    """A sensor_msgs/Image as rclpy fills one: rows of ``pad`` extra bytes, ``data`` as bytes
    (or a list of byte values)."""
    rows = pixels.reshape(pixels.shape[0], -1).view(np.uint8)
    rows = np.pad(rows, ((0, 0), (0, pad)))
    return types.SimpleNamespace(
        encoding=encoding,
        height=pixels.shape[0],
        width=pixels.shape[1],
        step=rows.shape[1],
        is_bigendian=pixels.dtype.byteorder == ">",
        data=data_type(rows.tobytes()),
    )


def test_an_image_message_decodes_in_its_own_encoding_without_cv_bridge():
    colour = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    for encoding in ("bgr8", "rgb8"):  # passthrough: channels stay in the message's order
        # rows padded by 5 bytes, not a whole number of pixels
        image = ros2._image_from_msg(_image_msg(colour, encoding, pad=5))
        assert image.shape == (2, 3, 3) and image.flags.c_contiguous
        assert np.array_equal(image, colour)
    depth = np.array([[0, 6384], [65535, 7]], dtype=np.uint16)
    for encoding in ("16UC1", "16uc1", "mono16"):
        for order in ("<", ">"):
            image = ros2._image_from_msg(_image_msg(depth.astype(order + "u2"), encoding, pad=2))
            assert image.dtype == np.uint16 and image.dtype.isnative
            assert np.array_equal(image, depth)
    floats = np.array([[0.5, -1.25, 3.0]], dtype=np.float32)
    assert np.array_equal(ros2._image_from_msg(_image_msg(floats, "32FC1")), floats)
    mono = np.array([[1, 2, 3]], dtype=np.uint8)
    assert np.array_equal(ros2._image_from_msg(_image_msg(mono, "mono8", data_type=list)), mono)
    with pytest.raises(ValueError, match="unsupported image encoding"):
        ros2._image_from_msg(_image_msg(mono, "jpeg"))


@pytest.mark.parametrize(
    ("height", "width", "step", "error"),
    [(-1, 1, 3, "nonnegative"), (1, -1, 3, "nonnegative"), (1, 2, 5, "shorter than")],
)
def test_image_geometry_is_validated_before_decoding(height, width, step, error):
    msg = _image_msg(np.zeros((1, 2, 3), np.uint8), "rgb8")
    msg.height, msg.width, msg.step = height, width, step
    with pytest.raises(ValueError, match=error):
        ros2._image_from_msg(msg)


@pytest.mark.parametrize("data_type", [bytes, bytearray])
def test_native_unpadded_image_is_independently_writable(data_type):
    msg = _image_msg(np.array([[3, 4]], dtype=np.uint16), "mono16", data_type=data_type)
    original = bytes(msg.data)
    image = ros2._image_from_msg(msg)
    image[0, 0] = 9
    assert bytes(msg.data) == original
    assert image.flags.writeable


def _subscription_callback(node: _FakeNode, topic: str):
    for _msg_type, sub_topic, callback, _qos in node.subscriptions:
        if sub_topic == topic:
            return callback
    raise AssertionError(f"missing subscription for {topic}")


def _subscription_callbacks(node: _FakeNode, topic: str):
    return [
        callback
        for _msg_type, sub_topic, callback, _qos in node.subscriptions
        if sub_topic == topic
    ]


def _build_ros2_transport(
    monkeypatch,
    config_path: Path,
    *,
    joint_state_type=object,
    make_qos=None,
):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=joint_state_type,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(
        ros2,
        "_make_live_qos",
        make_qos or (lambda depth=10, *, reliable=False: (depth, reliable)),
    )
    config = load_config(config_path)
    robot = ROBOT_REGISTRY.build(config.robot.type)
    return node, config, robot, ros2.Ros2Transport(config, robot)


def _build_collection_camera_transport(monkeypatch):
    node, _config, robot, transport = _build_ros2_transport(
        monkeypatch,
        _split_gripper_collection(),
        joint_state_type=_FakeJointState,
    )
    camera = robot.observation_schema.cameras[0]
    callbacks = _subscription_callbacks(node, transport._camera_topics[camera.name])
    assert len(callbacks) == 2
    return node, transport, camera, callbacks


def test_ros2_live_qos_matches_best_effort_publishers(monkeypatch):
    fake_qos = types.ModuleType("rclpy.qos")
    fake_qos.QoSProfile = _FakeQoSProfile  # type: ignore[reportAttributeAccessIssue]
    fake_qos.QoSReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT="best_effort")  # type: ignore[reportAttributeAccessIssue]
    fake_qos.QoSDurabilityPolicy = types.SimpleNamespace(VOLATILE="volatile")  # type: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, "rclpy.qos", fake_qos)

    assert hasattr(ros2, "_make_live_qos")

    qos = ros2._make_live_qos()

    assert qos.reliability == "best_effort"
    assert qos.durability == "volatile"
    assert qos.depth == 10


@pytest.mark.parametrize("gripper_topics", [False, True], ids=["arm_topics", "gripper_topics"])
def test_ros2_transport_uses_live_qos_for_entities(monkeypatch, gripper_topics):
    """`gripper_topics`: a robot that commands its grippers on topics of their own, which the
    dual-PiPER deploy config does not."""
    node = _FakeNode()
    qos = object()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=object,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10, **_: qos)

    config = load_config(_split_gripper_collection() if gripper_topics else _PIPER_DEPLOY)
    robot = ROBOT_REGISTRY.build(config.robot.type)

    ros2.Ros2Transport(config, robot)

    assert node.subscriptions
    assert node.publishers
    assert {call[-1] for call in node.subscriptions} == {qos}
    assert {call[-1] for call in node.publishers} == {qos}
    gripper_commands = {
        f"/motion_target/target_position_gripper_{side}" for side in ("left", "right")
    }
    published = {topic for _, topic, _ in node.publishers}
    assert (gripper_commands <= published) is gripper_topics


def test_piper_telemetry_expires_and_station_publishes_policy_commands(monkeypatch):
    piper = _CONFIGS_DIR / "piper" / "station.py"
    messages = types.ModuleType("std_msgs.msg")
    messages.String = object()
    monkeypatch.setitem(sys.modules, "std_msgs.msg", messages)
    services = types.ModuleType("std_srvs.srv")
    services.Trigger = services.SetBool = types.SimpleNamespace(Request=types.SimpleNamespace)
    monkeypatch.setitem(sys.modules, "std_srvs.srv", services)
    calls = []

    def create_client(_self, _service, name):
        from concurrent.futures import Future

        def call_async(request):
            calls.append((name, request))
            reply = Future()
            reply.set_result(types.SimpleNamespace(success=True, message="ack"))
            return reply

        return types.SimpleNamespace(service_is_ready=lambda: True, call_async=call_async)

    monkeypatch.setattr(_FakeNode, "create_client", create_client, raising=False)
    now = 100.0
    monkeypatch.setattr(ros2.time, "monotonic", lambda: now)
    node, _, robot, transport = _build_ros2_transport(monkeypatch, piper)
    # The adapter acts on these only during a policy session (POLICY CONTROL).
    assert sorted(p[1] for p in node.publishers) == [
        "/inspatio/piper/left_follower/command",
        "/inspatio/piper/right_follower/command",
    ]
    assert transport.device_status() is None

    ingest = _subscription_callback(node, "/inspatio/piper/status")
    report = {
        "backend": "socketcan",
        "phase": "connected",
        "devices": {"left_leader": {}},
        "operations": ["connect", "home_all", "start"],
    }
    ingest(types.SimpleNamespace(data=json.dumps(report)))
    assert transport.device_status()["report"]["phase"] == "connected"
    assert transport.device_status()["report"]["operations"] == ["connect"]
    with pytest.raises(RuntimeError, match="unavailable"):
        transport.device_operation("home_all")
    assert transport.device_operation("connect") == "ack"
    report["backend"] = "sim"
    ingest(types.SimpleNamespace(data=json.dumps(report)))
    assert transport.device_operation("start") == "ack"
    assert [(name, vars(request)) for name, request in calls] == [
        ("/inspatio/piper/connect", {}),
        ("/inspatio/piper/set_following", {"data": True}),
    ]
    now += 2.6
    ingest(types.SimpleNamespace(data="{broken"))
    expired = transport.device_status()
    assert expired["connection"] == "stale"
    assert "report" not in expired
    with pytest.raises(RuntimeError, match="unavailable"):
        transport.device_operation("connect")
    with pytest.raises(RuntimeError, match="unavailable"):
        transport.device_operation("stop_motion")
    report["backend"] = "socketcan"
    report["operations"].extend(["prepare", "stop", "stop_motion"])
    ingest(types.SimpleNamespace(data=json.dumps(report)))
    assert set(transport.device_status()["report"]["operations"]) == {
        "connect",
        "prepare",
        "start",
        "stop",
        "stop_motion",
        "home_all",
    }
    assert transport.device_operation("start") == "ack"
    assert calls[-1][0] == "/inspatio/piper/set_following"
    assert transport.device_operation("home_all") == "ack"
    assert calls[-1][0] == "/inspatio/piper/home_all"
    report["operations"].remove("home_all")
    ingest(types.SimpleNamespace(data=json.dumps(report)))
    with pytest.raises(RuntimeError, match="unavailable"):
        transport.device_operation("home_all")
    now += 2.6
    with transport._device_operation_lock:
        assert transport.device_operation("stop_motion") == "ack"
    assert calls[-1][0] == "/inspatio/piper/stop_motion"
    action = np.asarray(robot.initial_qpos)
    transport.publish_action(action, target="sim")  # no sim publishers on ROS2
    assert not any(p.messages for p in node.publishers_by_topic.values())


def test_ros2_camera_subscriptions_use_deeper_qos(monkeypatch):
    node = _FakeNode()
    qoses = {}
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=object,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)

    def make_qos(depth=10):
        qos = object()
        qoses[qos] = depth
        return qos

    monkeypatch.setattr(ros2, "_make_live_qos", make_qos)

    config = load_config(_PIPER_DEPLOY)
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    camera_topics = set(transport._camera_topics.values())

    assert camera_topics
    seen_camera_topics = set()
    for _msg_type, topic, _callback, qos in node.subscriptions:
        if topic in camera_topics and qoses[qos] == ros2._CAMERA_QOS_DEPTH:
            seen_camera_topics.add(topic)
    assert seen_camera_topics == camera_topics


def test_ros2_collection_camera_subscriptions_use_depth_one_qos(monkeypatch):
    qoses = {}

    def make_qos(depth=10):
        qos = object()
        qoses[qos] = depth
        return qos

    node, _config, _robot, transport = _build_ros2_transport(
        monkeypatch,
        _split_gripper_collection(),
        make_qos=make_qos,
    )

    for camera in transport._collection_camera_specs():
        topic = transport._camera_topics[camera.name]
        depths = [
            qoses[qos]
            for _msg_type, sub_topic, _callback, qos in node.subscriptions
            if sub_topic == topic
        ]
        assert sorted(depths) == [1, ros2._CAMERA_QOS_DEPTH]


def test_ros2_collection_vector_subscriptions_use_depth_one_qos(monkeypatch):
    qoses = {}

    def make_qos(depth=10):
        qos = object()
        qoses[qos] = depth
        return qos

    node, config, _robot, transport = _build_ros2_transport(
        monkeypatch,
        _split_gripper_collection(),
        make_qos=make_qos,
    )
    depths_by_topic = {}
    for _msg_type, topic, _callback, qos in node.subscriptions:
        depths_by_topic.setdefault(topic, set()).add(qoses[qos])

    collection_topics = set()
    for topics in config.collection.transport.ros2.groups.values():
        for key in (
            "qpos_topic",
            "qpos_gripper_topic",
            "eef_topic",
            "action_qpos_topic",
            "action_qpos_gripper_topic",
            "action_eef_topic",
        ):
            topic = topics.get(key)
            if topic:
                collection_topics.add(topic)
    assert collection_topics
    assert all(1 in depths_by_topic[topic] for topic in collection_topics)

    live_state_topics = {
        group.state_topic for group in transport._group_topics.values() if group.state_topic
    }
    assert live_state_topics
    assert all(10 in depths_by_topic[topic] for topic in live_state_topics)


def test_ros2_camera_subscription_keeps_raw_capture_deque_independent(monkeypatch):
    _node, transport, camera, callbacks = _build_collection_camera_transport(monkeypatch)
    assert transport._camera_deques[camera.name].maxlen == ros2._CAMERA_QOS_DEPTH
    assert transport._collection_camera_deques[camera.name].maxlen is None
    live_callback, collection_callback = callbacks

    before = _compressed_msg(1, b"before collection")
    live_callback(before)
    collection_callback(before)

    assert len(transport._camera_deques[camera.name]) == 1
    assert len(transport._collection_camera_deques[camera.name]) == 0

    transport.start_collection()
    during = _compressed_msg(2, b"during collection")
    live_callback(during)
    collection_callback(during)

    assert len(transport._camera_deques[camera.name]) == 2
    assert len(transport._collection_camera_deques[camera.name]) == 1
    transport._camera_deques[camera.name].popleft()
    assert len(transport._collection_camera_deques[camera.name]) == 1

    transport.stop_collection()

    assert len(transport._collection_camera_deques[camera.name]) == 0


def test_ros2_live_camera_deque_drops_old_frames_without_touching_collection(monkeypatch):
    _node, transport, camera, callbacks = _build_collection_camera_transport(monkeypatch)
    live_callback, collection_callback = callbacks

    for stamp in range(ros2._CAMERA_QOS_DEPTH + 1):
        live_callback(_compressed_msg(stamp, str(stamp).encode()))

    live_deque = transport._camera_deques[camera.name]
    assert len(live_deque) == ros2._CAMERA_QOS_DEPTH
    assert live_deque[0].header.stamp.sec == 1
    assert live_deque[-1].header.stamp.sec == ros2._CAMERA_QOS_DEPTH
    assert len(transport._collection_camera_deques[camera.name]) == 0

    transport.start_collection()
    collection_callback(_compressed_msg(999, b"collection"))
    assert len(transport._collection_camera_deques[camera.name]) == 1


def test_ros2_collection_raw_releases_consumed_camera_messages(monkeypatch):
    _node, transport, camera, callbacks = _build_collection_camera_transport(monkeypatch)
    collection_callback = callbacks[1]
    transport.start_collection()
    collection_callback(_compressed_msg(1, b"one"))
    collection_callback(_compressed_msg(2, b"two"))
    collection_callback(_compressed_msg(3, b"three"))

    snapshot = transport.acquire_collection_raw()

    assert snapshot is not None
    assert len(transport._collection_camera_deques[camera.name]) == 1
    assert transport._collection_camera_deques[camera.name][0].data == b"three"


def _build_piper_transport(monkeypatch):
    profile = _CONFIGS_DIR / "piper" / "station.py"
    messages = types.ModuleType("std_msgs.msg")
    messages.String = object()
    monkeypatch.setitem(sys.modules, "std_msgs.msg", messages)
    services = types.ModuleType("std_srvs.srv")
    services.Trigger = services.SetBool = object()
    monkeypatch.setitem(sys.modules, "std_srvs.srv", services)
    monkeypatch.setattr(_FakeNode, "create_client", lambda *_args: object(), raising=False)
    return _build_ros2_transport(monkeypatch, profile)


def test_piper_keeps_uint16_depth_headers_and_session_in_raw_collection(monkeypatch):
    node, config, robot, transport = _build_piper_transport(monkeypatch)
    transport.start_collection()

    for key, topic in config.collection.transport.ros2.depth_topics.items():
        callback = _subscription_callback(node, topic)
        for stamp in (10, 11):
            msg = _image_msg(np.array([[0, 6384, 65535]], dtype="<u2"), "16UC1")
            msg.header = _stamped_msg(stamp, nanosec=6_000_000).header
            callback(msg)
        assert f"{key}_depth" not in transport._camera_deques
    for group in robot.actuator_groups:
        cfg = config.collection.transport.ros2.groups[group.name]
        msg = _stamped_msg(11, [0.1] * group.dof)
        msg.header.frame_id = f"inspatio_epoch/session-1/{group.name}"
        _subscription_callbacks(node, cfg.qpos_topic)[-1](msg)
        _subscription_callback(node, cfg.action_qpos_topic)(msg)

    snapshot = transport.acquire_collection_raw()
    assert snapshot is not None
    batch = snapshot.decode_raw()
    assert set(batch.images) == {f"{key}_depth" for key in config.collection.schema.cameras}
    for samples in batch.images.values():
        assert [sample.timestamp for sample in samples] == [10.006, 11.006]
        assert samples[0].value.decode().dtype == np.uint16
        assert samples[0].value.decode().tolist() == [[0, 6384, 65535]]
    assert all(
        sample.session == "session-1" for samples in batch.vectors.values() for sample in samples
    )
    transport.stop_collection()
    assert not any(transport._depth_deques().values())


def test_policy_rollout_capture_keeps_rgb_only(monkeypatch):
    node, config, _robot, transport = _build_piper_transport(monkeypatch)
    transport.start_policy_collection()
    transport.clear_collection_backlog()  # what a rollout start does next; stays RGB-only
    for topic in config.collection.transport.ros2.depth_topics.values():
        _subscription_callback(node, topic)(_stamped_msg(10, nanosec=6_000_000))
    assert not any(transport._depth_deques().values())
    assert not any(key.endswith("_depth") for _, key, *_ in transport._collection_raw_streams())

    transport.start_collection()  # teaching collection records depth again
    assert any(key.endswith("_depth") for _, key, *_ in transport._collection_raw_streams())


def test_ros2_hil_relay_switch_keeps_collection_camera_capture_active(monkeypatch):
    _node, transport, camera, callbacks = _build_collection_camera_transport(monkeypatch)
    collection_callback = callbacks[1]
    transport.start_collection()

    transport.set_hil_relay_enabled(True)
    collection_callback(_compressed_msg(1, b"hil"))
    transport.set_hil_relay_enabled(False)
    collection_callback(_compressed_msg(2, b"policy"))

    assert [msg.data for msg in transport._collection_camera_deques[camera.name]] == [
        b"hil",
        b"policy",
    ]


def test_ros2_camera_subscriptions_report_minimum_image_hz(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(transport_utils.time, "monotonic", lambda: now[0])
    node, _config, _robot, transport = _build_ros2_transport(
        monkeypatch,
        _PIPER_DEPLOY,
    )

    topics = tuple(transport._camera_topics.values())
    for topic in topics:
        now[0] = 0.0
        _subscription_callback(node, topic)(_stamped_msg(1))
    for topic, t in zip(topics, (0.05, 0.10, 0.20), strict=True):
        now[0] = t
        _subscription_callback(node, topic)(_stamped_msg(2))

    assert transport.image_min_hz() == pytest.approx(5.0)


def test_ros2_hil_relay_subscriptions_use_depth_one_qos(monkeypatch):
    node = _FakeNode()
    qoses = {}
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)

    def make_qos(depth=10):
        qos = object()
        qoses[qos] = depth
        return qos

    monkeypatch.setattr(ros2, "_make_live_qos", make_qos)

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    ros2.Ros2Transport(config, robot)

    hil_qos_depths = {
        topic: qoses[qos]
        for _msg_type, topic, _callback, qos in node.subscriptions
        if topic.startswith("/inspatio/hil/input_joint_state_arm_")
    }
    assert hil_qos_depths == {
        "/inspatio/hil/input_joint_state_arm_left": 1,
        "/inspatio/hil/input_joint_state_arm_right": 1,
    }


def test_ros2_hil_relay_is_disabled_until_enabled(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport._group_state_deques["left_arm"].append(_stamped_msg(1, [10, 20, 30, 40, 50, 60]))
    callback = _subscription_callback(node, "/inspatio/hil/input_joint_state_arm_left")

    callback(_stamped_msg(2, [1, 2, 3, 4, 5, 6]))

    published = node.publishers_by_topic["/motion_target/target_joint_state_arm_left"].messages
    assert published == []


def test_ros2_hil_relay_publishes_after_enable(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport.set_hil_control_mode("absolute")
    transport.set_hil_relay_enabled(True)
    transport._group_state_deques["left_arm"].append(_stamped_msg(1, [10, 20, 30, 40, 50, 60]))
    callback = _subscription_callback(node, "/inspatio/hil/input_joint_state_arm_left")

    callback(_stamped_msg(2, [1, 2, 3, 4, 5, 6]))

    published = node.publishers_by_topic["/motion_target/target_joint_state_arm_left"].messages
    np.testing.assert_allclose(published[0].position, [1, 2, 3, 4, 5, 6])


def test_ros2_hil_relative_relay_anchors_slave_to_first_cat_frame(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport.set_hil_relay_enabled(True)
    transport.set_hil_control_mode("relative")
    transport._group_state_deques["left_arm"].append(_stamped_msg(1, [10, 20, 30, 40, 50, 60]))
    callback = _subscription_callback(node, "/inspatio/hil/input_joint_state_arm_left")

    callback(_stamped_msg(2, [1, 2, 3, 4, 5, 6]))
    callback(_stamped_msg(3, [1.5, 1, 3, 4, 5, 8]))

    published = node.publishers_by_topic["/motion_target/target_joint_state_arm_left"].messages
    np.testing.assert_allclose(published[0].position, [10, 20, 30, 40, 50, 60])
    np.testing.assert_allclose(published[1].position, [10.5, 19, 30, 40, 50, 62])


def test_ros2_hil_relay_does_not_write_collection_action_qpos(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport.set_hil_relay_enabled(True)
    transport.set_hil_control_mode("relative")
    transport._group_state_deques["left_arm"].append(_stamped_msg(1, [10, 20, 30, 40, 50, 60]))
    callback = _subscription_callback(node, "/inspatio/hil/input_joint_state_arm_left")

    node.clock_stamp = types.SimpleNamespace(sec=20, nanosec=0)
    callback(_stamped_msg(2, [1, 2, 3, 4, 5, 6]))
    node.clock_stamp = types.SimpleNamespace(sec=30, nanosec=0)
    callback(_stamped_msg(3, [2, 4, 3, 4, 5, 8]))

    samples = list(transport._collection_action_qpos_deques["left_arm"])
    assert samples == []


def test_ros2_hil_relay_restamps_commands_with_local_clock(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport.set_hil_relay_enabled(True)
    transport.set_hil_control_mode("relative")
    transport._group_state_deques["left_arm"].append(_stamped_msg(100, [10, 20, 30, 40, 50, 60]))
    callback = _subscription_callback(node, "/inspatio/hil/input_joint_state_arm_left")

    node.clock_stamp = types.SimpleNamespace(sec=100, nanosec=123)
    callback(_stamped_msg(2, [1, 2, 3, 4, 5, 6]))
    node.clock_stamp = types.SimpleNamespace(sec=101, nanosec=456)
    callback(_stamped_msg(3, [2, 4, 3, 4, 5, 8]))

    published = node.publishers_by_topic["/motion_target/target_joint_state_arm_left"].messages
    samples = list(transport._collection_action_qpos_deques["left_arm"])
    assert [(m.header.stamp.sec, m.header.stamp.nanosec) for m in published] == [
        (100, 123),
        (101, 456),
    ]
    assert samples == []


def test_ros2_collection_action_qpos_subscribes_motion_target_when_hil_enabled(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    action_callback = _subscription_callback(node, "/motion_target/target_joint_state_arm_left")

    action_callback(_stamped_msg(2, [1, 2, 3, 4, 5, 6]))

    samples = list(transport._collection_action_qpos_deques["left_arm"])
    assert len(samples) == 1
    np.testing.assert_allclose(samples[0].position, [1, 2, 3, 4, 5, 6])


def test_ros2_subscribes_hil_topic_when_configured(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    ros2.Ros2Transport(config, robot)

    subscribed_topics = {topic for _msg_type, topic, _callback, _qos in node.subscriptions}
    assert "/inspatio/hil/input_joint_state_arm_left" in subscribed_topics
    assert "/inspatio/hil/input_joint_state_arm_right" in subscribed_topics
    assert "/motion_target/target_joint_state_arm_left" in subscribed_topics
    assert "/motion_target/target_joint_state_arm_right" in subscribed_topics


def test_ros2_hil_relative_relay_anchors_to_last_command_target(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport.set_hil_relay_enabled(True)
    transport.set_hil_control_mode("relative")
    transport.publish_action(
        np.array(
            [
                12,
                21,
                30,
                40,
                50,
                60,
                100,
                -10,
                -20,
                -30,
                -40,
                -50,
                -60,
                0,
            ],
            dtype=np.float32,
        )
    )
    transport._group_state_deques["left_arm"].append(_stamped_msg(1, [10, 20, 30, 40, 50, 60]))
    callback = _subscription_callback(node, "/inspatio/hil/input_joint_state_arm_left")

    callback(_stamped_msg(2, [1, 2, 3, 4, 5, 6]))

    published = node.publishers_by_topic["/motion_target/target_joint_state_arm_left"].messages
    np.testing.assert_allclose(published[-1].position, [12, 21, 30, 40, 50, 60])


def test_ros2_hil_relay_does_not_publish_gripper_target(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport.set_hil_relay_enabled(True)
    transport._group_state_deques["left_arm"].append(_stamped_msg(1, [10, 20, 30, 40, 50, 60]))
    transport._group_gripper_deques["left_arm"].append(_stamped_msg(1, [77]))
    callback = _subscription_callback(node, "/inspatio/hil/input_joint_state_arm_left")

    callback(_stamped_msg(2, [1, 2, 3, 4, 5, 6]))

    published = node.publishers_by_topic["/motion_target/target_position_gripper_left"].messages
    assert published == []


def test_ros2_hil_frame_uses_last_gripper_command_when_collection_frame_missing(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport.get_collection_frame = lambda: None
    transport.get_frame = lambda: Observation(
        images={}, state_qpos=np.zeros(robot.total_action_dim, dtype=np.float32), timestamp=1.0
    )
    transport._last_group_joint_commands = {
        "left_arm": np.zeros(6, dtype=np.float32),
        "right_arm": np.zeros(6, dtype=np.float32),
    }
    transport._last_group_gripper_commands = {"left_arm": 0.0, "right_arm": 100.0}
    transport._latest_group_qpos = lambda group: np.full(group.dof, 100.0, dtype=np.float32)

    frame = transport.get_hil_frame()

    assert frame is not None
    assert frame.action_qpos is not None
    np.testing.assert_allclose(frame.action_qpos[[6, 13]], [0.0, 100.0])


def test_ros2_hil_reorders_named_full_group_and_publishes_split_gripper(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport.set_hil_control_mode("absolute")
    transport.set_hil_relay_enabled(True)
    transport._group_state_deques["left_arm"].append(_stamped_msg(1, [0, 0, 0, 0, 0, 0]))
    transport._group_gripper_deques["left_arm"].append(_stamped_msg(1, [100]))
    callback = _subscription_callback(node, "/inspatio/hil/input_joint_state_arm_left")
    message = _stamped_msg(2, [7, 6, 5, 4, 3, 2, 1])
    message.name = list(reversed(robot.actuator_groups[0].joint_names))

    callback(message)

    arm = node.publishers_by_topic["/motion_target/target_joint_state_arm_left"].messages
    gripper = node.publishers_by_topic["/motion_target/target_position_gripper_left"].messages
    np.testing.assert_allclose(arm[-1].position, [1, 2, 3, 4, 5, 6])
    np.testing.assert_allclose(gripper[-1].position, [7])


def test_ros2_hil_relative_relay_keeps_gripper_absolute(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    group = robot.actuator_groups[0]
    transport.set_hil_control_mode("relative")

    first = transport._resolve_hil_joint_command(
        group,
        np.array([1, 2, 3, 4, 5, 6, 10], dtype=np.float32),
        np.array([10, 20, 30, 40, 50, 60, 100], dtype=np.float32),
    )
    second = transport._resolve_hil_joint_command(
        group,
        np.array([2, 1, 3, 4, 7, 6, 0], dtype=np.float32),
        np.array([90, 90, 90, 90, 90, 90, 90], dtype=np.float32),
    )

    np.testing.assert_allclose(first, [10, 20, 30, 40, 50, 60, 10])
    np.testing.assert_allclose(second, [11, 19, 30, 40, 52, 60, 0])


def test_ros2_hil_mode_switch_resets_relative_anchor(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    group = robot.actuator_groups[0]
    transport.set_hil_control_mode("relative")
    transport._resolve_hil_joint_command(
        group,
        np.array([1, 2, 3, 4, 5, 6], dtype=np.float32),
        np.array([10, 20, 30, 40, 50, 60], dtype=np.float32),
    )

    transport.set_hil_control_mode("absolute")
    transport.set_hil_control_mode("relative")
    resolved = transport._resolve_hil_joint_command(
        group,
        np.array([9, 9, 9, 9, 9, 9], dtype=np.float32),
        np.array([100, 101, 102, 103, 104, 105], dtype=np.float32),
    )

    np.testing.assert_allclose(resolved, [100, 101, 102, 103, 104, 105])


def test_pop_synced_msg_returns_none_when_queue_drains_before_frame_time():
    messages = deque([_stamped_msg(1)])

    assert ros2.Ros2Transport._pop_synced_msg(None, messages, 2.0) is None
    assert not messages


def test_ros2_get_camera_frame_reads_latest_without_consuming(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=object,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    monkeypatch.setattr(transport, "_decode_image_msg", lambda camera_name, msg: image)
    transport._camera_deques["front"].append(_stamped_msg(1))

    frame = transport.get_camera_frame("cam_high")

    np.testing.assert_array_equal(frame, image)
    assert len(transport._camera_deques["front"]) == 1


def test_ros2_get_camera_jpeg_reads_compressed_payload_without_consuming(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=object,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    payload = b"\xff\xd8raw-jpeg\xff\xd9"
    transport._camera_deques["front"].append(_compressed_msg(1, payload))

    jpeg = transport.get_camera_jpeg("cam_high")

    assert jpeg == payload
    assert len(transport._camera_deques["front"]) == 1


def test_ros2_collection_joint_vector_merges_configured_gripper_topics(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=object,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport._collection_qpos_deques["left_arm"].append(_stamped_msg(1, [0, 1, 2, 3, 4, 5]))
    transport._collection_qpos_deques["right_arm"].append(_stamped_msg(1, [10, 11, 12, 13, 14, 15]))
    transport._collection_qpos_gripper_deques["left_arm"].append(_stamped_msg(1, [42]))
    transport._collection_qpos_gripper_deques["right_arm"].append(_stamped_msg(1, [43]))

    qpos = transport._collection_joint_vector(
        transport._collection_qpos_deques,
        1.0,
        gripper_deques_by_group=transport._collection_qpos_gripper_deques,
    )

    np.testing.assert_array_equal(
        qpos,
        np.array([0, 1, 2, 3, 4, 5, 42, 10, 11, 12, 13, 14, 15, 43], dtype=np.float32),
    )


def test_ros2_collection_action_gripper_snaps_to_robot_open_close(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=object,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport._collection_action_qpos_deques["left_arm"].append(_stamped_msg(1, [0, 1, 2, 3, 4, 5]))
    transport._collection_action_qpos_deques["right_arm"].append(
        _stamped_msg(1, [10, 11, 12, 13, 14, 15])
    )
    transport._collection_action_qpos_gripper_deques["left_arm"].append(_stamped_msg(1, [1]))
    transport._collection_action_qpos_gripper_deques["right_arm"].append(_stamped_msg(1, [0]))

    action = transport._collection_joint_vector(
        transport._collection_action_qpos_deques,
        1.0,
        gripper_deques_by_group=transport._collection_action_qpos_gripper_deques,
        action_gripper=True,
    )

    np.testing.assert_array_equal(
        action,
        np.array([0, 1, 2, 3, 4, 5, 100, 10, 11, 12, 13, 14, 15, 0], dtype=np.float32),
    )


def test_ros2_collection_raw_batch_merges_gripper_topics(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    monkeypatch.setattr(
        transport,
        "_decode_image_msg",
        lambda _camera_name, _msg: np.zeros((2, 2, 3), dtype=np.uint8),
    )
    for camera in transport._collection_camera_specs():
        transport._collection_camera_deques[camera.name].append(_compressed_msg(1, b"jpeg"))
    transport._collection_qpos_deques["left_arm"].append(_stamped_msg(1, [0, 1, 2, 3, 4, 5]))
    transport._collection_qpos_deques["right_arm"].append(_stamped_msg(1, [10, 11, 12, 13, 14, 15]))
    transport._collection_qpos_gripper_deques["left_arm"].append(_stamped_msg(1, [42]))
    transport._collection_qpos_gripper_deques["right_arm"].append(_stamped_msg(1, [43]))

    snapshot = transport.acquire_collection_raw()
    assert snapshot is not None
    batch = snapshot.decode_raw()

    np.testing.assert_array_equal(
        batch.vectors["state_qpos:left_arm"][0].value,
        np.array([0, 1, 2, 3, 4, 5, 42], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        batch.vectors["state_qpos:right_arm"][0].value,
        np.array([10, 11, 12, 13, 14, 15, 43], dtype=np.float32),
    )


def test_ros2_collection_snapshot_keeps_compressed_bytes_not_ros_image_messages(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    camera = transport._collection_camera_specs()[0]
    message = _compressed_msg(1, b"jpeg payload")
    transport._collection_camera_deques[camera.name].append(message)

    snapshot = transport.acquire_collection_raw()

    assert snapshot is not None
    batch = snapshot.decode_raw()
    image = batch.images[camera.observation_key][0].value
    assert isinstance(image, CollectionRawImage)
    assert image.encoded == b"jpeg payload"
    assert image.decoder.__closure__ is None
    assert image.decoder.__defaults__ == (b"jpeg payload",)


def test_ros2_live_gripper_consumer_holds_collection_deque_lock(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    messages = transport._group_gripper_deques["left_arm"]
    messages.extend([_stamped_msg(1), _stamped_msg(2), _stamped_msg(3)])
    started = threading.Event()
    finished = threading.Event()

    def consume_live_gripper() -> None:
        started.set()
        transport._pop_latest_before(messages, 3.0)
        finished.set()

    thread = threading.Thread(target=consume_live_gripper)
    with transport._deque_guard():
        thread.start()
        assert started.wait(timeout=1.0)
        assert not finished.wait(timeout=0.05)
    thread.join(timeout=1.0)

    assert finished.is_set()


def test_ros2_collection_operator_gripper_action_seed_is_latched(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport._group_gripper_deques["left_arm"].append(_stamped_msg(1, [100]))
    transport._group_gripper_deques["right_arm"].append(_stamped_msg(1, [0]))
    transport.start_collection()
    transport._collection_action_qpos_deques["left_arm"].append(
        _stamped_msg(10, [0, 1, 2, 3, 4, 5])
    )
    transport._collection_action_qpos_deques["right_arm"].append(
        _stamped_msg(10, [10, 11, 12, 13, 14, 15])
    )

    action = transport._collection_joint_vector(transport._collection_action_qpos_deques, 10.0)

    np.testing.assert_array_equal(
        action,
        np.array([0, 1, 2, 3, 4, 5, 100, 10, 11, 12, 13, 14, 15, 0], dtype=np.float32),
    )


def test_ros2_clear_collection_backlog_seeds_operator_gripper_action(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport._group_gripper_deques["left_arm"].append(_stamped_msg(1, [100]))
    transport._group_gripper_deques["right_arm"].append(_stamped_msg(1, [0]))

    transport.clear_collection_backlog()

    assert len(transport._collection_action_qpos_gripper_deques["left_arm"]) == 1
    assert len(transport._collection_action_qpos_gripper_deques["right_arm"]) == 1


def test_ros2_clear_collection_backlog_drops_collection_camera_messages(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport.start_collection()
    for camera in transport._collection_camera_specs():
        transport._collection_camera_deques[camera.name].append(_compressed_msg(1, b"before start"))

    transport.clear_collection_backlog()

    assert all(not deque for deque in transport._collection_camera_deques.values())


def test_ros2_clear_collection_backlog_does_not_synthesize_action_qpos(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)

    transport.clear_collection_backlog()

    assert list(transport._collection_action_qpos_deques["left_arm"]) == []
    assert list(transport._collection_action_qpos_deques["right_arm"]) == []


def test_ros2_collection_raw_requires_motion_target_action_after_clear(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)

    transport.clear_collection_backlog()

    assert len(transport._collection_action_qpos_deques["left_arm"]) == 0
    assert len(transport._collection_action_qpos_deques["right_arm"]) == 0

    left = _stamped_msg(2, [0, 1, 2, 3, 4, 5])
    right = _stamped_msg(2, [10, 11, 12, 13, 14, 15])
    transport._collection_qpos_deques["left_arm"].append(left)
    transport._collection_qpos_deques["right_arm"].append(right)

    snapshot = transport.acquire_collection_raw()
    assert snapshot is not None
    batch = snapshot.decode_raw()

    assert "action_qpos:left_arm" not in batch.vectors
    assert "action_qpos:right_arm" not in batch.vectors


def test_ros2_collection_operator_gripper_action_records_new_latched_target(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport._group_gripper_deques["left_arm"].append(_stamped_msg(1, [100]))
    transport._group_gripper_deques["right_arm"].append(_stamped_msg(1, [0]))
    transport.start_collection()
    transport.record_collection_gripper_action(
        "left_arm",
        0.0,
        stamp=_stamped_msg(5).header.stamp,
    )
    transport._collection_action_qpos_deques["left_arm"].append(
        _stamped_msg(10, [0, 1, 2, 3, 4, 5])
    )
    transport._collection_action_qpos_deques["right_arm"].append(
        _stamped_msg(10, [10, 11, 12, 13, 14, 15])
    )

    action = transport._collection_joint_vector(transport._collection_action_qpos_deques, 10.0)

    np.testing.assert_array_equal(
        action,
        np.array([0, 1, 2, 3, 4, 5, 0, 10, 11, 12, 13, 14, 15, 0], dtype=np.float32),
    )


def test_ros2_collection_raw_action_qpos_is_complete_from_seeded_gripper(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    monkeypatch.setattr(
        transport,
        "_decode_image_msg",
        lambda _camera_name, _msg: np.zeros((2, 2, 3), dtype=np.uint8),
    )
    transport._group_gripper_deques["left_arm"].append(_stamped_msg(1, [100]))
    transport._group_gripper_deques["right_arm"].append(_stamped_msg(1, [0]))
    transport.clear_collection_backlog()
    for camera in transport._collection_camera_specs():
        transport._collection_camera_deques[camera.name].append(_compressed_msg(2, b"jpeg"))
    transport._collection_qpos_deques["left_arm"].append(_stamped_msg(2, [0, 1, 2, 3, 4, 5]))
    transport._collection_qpos_deques["right_arm"].append(_stamped_msg(2, [10, 11, 12, 13, 14, 15]))
    transport._collection_action_qpos_deques["left_arm"].append(
        _stamped_msg(2, [20, 21, 22, 23, 24, 25])
    )
    transport._collection_action_qpos_deques["right_arm"].append(
        _stamped_msg(2, [30, 31, 32, 33, 34, 35])
    )

    snapshot = transport.acquire_collection_raw()
    assert snapshot is not None
    batch = snapshot.decode_raw()

    np.testing.assert_array_equal(
        batch.vectors["action_qpos:left_arm"][0].value,
        np.array([20, 21, 22, 23, 24, 25, 100], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        batch.vectors["action_qpos:right_arm"][0].value,
        np.array([30, 31, 32, 33, 34, 35, 0], dtype=np.float32),
    )


def test_ros2_collection_diagnostics_reports_missing_action_gripper(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        image_type=object,
        compressed_image_type=object,
        joint_state_type=object,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_split_gripper_collection())
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport._collection_action_qpos_deques["left_arm"].append(_stamped_msg(1, [0, 1, 2, 3, 4, 5]))
    transport._collection_action_qpos_deques["right_arm"].append(
        _stamped_msg(1, [10, 11, 12, 13, 14, 15])
    )
    transport._collection_qpos_gripper_deques["left_arm"].append(_stamped_msg(1, [42]))
    transport._collection_action_qpos_gripper_deques["right_arm"].append(_stamped_msg(1, [0]))

    diagnostics = transport.collection_diagnostics()

    assert "action_qpos_gripper:left_arm" in diagnostics
    assert "source=operator" in diagnostics
    assert "no messages" in diagnostics


def test_strict_rgb_delivers_same_frame_to_preview_and_recording(monkeypatch):
    node, _, robot, transport = _build_piper_transport(monkeypatch)
    camera = robot.observation_schema.cameras[0].name
    (receive,) = _subscription_callbacks(node, transport._camera_topics[camera])
    capture = transport._collection_camera_deques[camera]
    receive(_stamped_msg(1))
    assert not capture

    transport.start_collection()
    msg = _stamped_msg(2)
    receive(msg)
    assert capture[-1] is transport._camera_deques[camera].pop() is msg
    transport.stop_collection()
    assert not capture


def test_piper_recorded_images_request_reliable_delivery(monkeypatch):
    node, config, _, _ = _build_piper_transport(monkeypatch)
    topics = set(config.transport.topics.camera_topics.values())
    topics.update(config.collection.transport.ros2.depth_topics.values())
    reliable = [topic for _, topic, _, qos in node.subscriptions if qos == (20, True)]
    assert sorted(reliable) == sorted(topics)
