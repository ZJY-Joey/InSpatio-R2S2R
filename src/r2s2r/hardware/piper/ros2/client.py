"""Clients of the PiPER ROS 2 station node: one arm and the station cameras, over ROS 2.

`PiperRosArm` is the `r2s2r.hardware.arm.StreamingArm` of one follower arm, driven through the
node's policy-command interface (``set_commanding``, ``<side>_follower/command``).
`PiperRosCameras` is a frame source for calibration capture
(`r2s2r.real2sim.capture.capture.FrameSource`) over the camera publisher's colour topics. Both
share one `RosLink`.

The node stays the only owner of the CAN buses and the cameras and the only place where motion
is bounded: it moves a follower only after POLICY CONTROL is authorized, ramps every target at
``command_joint_speed_rad_s``, clips targets to its joint travel, holds a side whose targets stop
for ``leader_pause_s`` and faults on a tracking error above 10 degrees. Nothing here relaxes
that. What a caller of ``StreamingArm`` needs to know about it:

- ``limits()`` are the node's command limits: its joint travel less the margin it keeps
  (``CommandInput.LIMIT_MARGIN_MDEG``) away from every limit that is not zero.
- A target is sent again every ``KEEPALIVE_S`` while the caller sends none (waiting, captures),
  as an arm in PiPER's JS mode keeps following its last target; without it the node would hold
  the side after ``leader_pause_s`` and the next target would have to join again.
- Targets go out from a sender thread of their own, so a slow publish never holds the caller's
  control loop or the feedback; a target not out within ``SEND_LATE_S`` is a communication
  problem (``comm_problem``), which stops a run.
- The gripper keeps the opening it had when the arm entered streaming.
- ``hold(q)`` is a target that the node ramps to; the arm's own MOVE J planner is not reachable
  through the node, so ``hold_speed_percent`` has no effect (it is recorded in ``info``).
- Taking control prepares the node and authorizes policy commands for both followers; a node that
  already follows another source (a leader arm or another client) is left alone. Closing the last
  arm revokes the authorization, after which the node holds both followers where they are.

rclpy and the message packages are imported lazily: importing this module needs no ROS.
"""

from __future__ import annotations

import dataclasses
import json
import math
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from r2s2r.hardware.arm import CommandDelay, JointSample

from .config import Settings
from .position import CommandInput

NAMESPACE = "/inspatio/piper"
CAMERA_PREFIX = "/inspatio/piper/cameras"
SIDES = ("left", "right")
# Capture role (r2s2r.real2sim.capture) -> the camera publisher's role.
CAMERA_ROLES = {"front": "front", "left": "left_wrist", "right": "right_wrist"}
JOINT_NAMES = (*(f"joint{i}" for i in range(1, 7)), "gripper")
KEEPALIVE_S = 0.04  # below the node's 50 ms source age budget and far below leader_pause_s
SEND_LATE_S = 0.1  # a target not out within this (js_motion's loop budget) is a comm problem
STATUS_TIMEOUT_S = 1.0  # the node reports status at 30 Hz
SERVICE_TIMEOUT_S = 5.0
PREPARE_TIMEOUT_S = 5.0
HOLD_SETTLE_TIMEOUT_S = 3.0  # the node verifies a hold for at most hold_verify_timeout_s (2 s)
START_TIMEOUT_S = 2.0
CONNECT_TIMEOUT_S = 5.0
CAPTURE_SKIP_S = 0.1  # frames arriving sooner after a capture request are not kept
CAPTURE_TIMEOUT_S = 4.0
UNPUBLISHED_DISTORTION = "not in CameraInfo (camera publisher leaves it out); assumed zero"


def command_limits_rad(
    limits_mdeg: Sequence[Sequence[int]] | None = None,
) -> list[tuple[float, float]]:
    """Per joint, the node's command travel in radians: its limits less the margin it keeps."""
    if limits_mdeg is None:
        limits_mdeg = next(
            f.default for f in dataclasses.fields(Settings) if f.name == "joint_limits_mdeg"
        )
    margin = CommandInput.LIMIT_MARGIN_MDEG
    return [
        (
            math.radians((lo + margin * (lo != 0)) / 1000.0),
            math.radians((hi - margin * (hi != 0)) / 1000.0),
        )
        for lo, hi in limits_mdeg
    ]


def image_array(msg):
    """A ``sensor_msgs/Image`` (bgr8 or rgb8) as an HxWx3 BGR array, copied out of the message."""
    import numpy as np

    if msg.encoding not in ("bgr8", "rgb8"):
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    data = np.frombuffer(msg.data, dtype=np.uint8)
    rows = data.reshape(msg.height, msg.step)[:, : msg.width * 3]
    image = rows.reshape(msg.height, msg.width, 3)
    if msg.encoding == "rgb8":
        image = image[:, :, ::-1]
    return np.ascontiguousarray(image).copy()


def camera_intrinsics(msg) -> dict:
    """The capture's camera record from a ``sensor_msgs/CameraInfo``: factory values as published."""
    k = [float(x) for x in msg.k]
    d = [float(x) for x in msg.d]
    return {
        "width": int(msg.width),
        "height": int(msg.height),
        "K": [k[0:3], k[3:6], k[6:9]],
        "D": d if d else [0.0] * 5,
        "distortion": msg.distortion_model or UNPUBLISHED_DISTORTION,
    }


def stamp_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class RosLink:
    """One rclpy node and executor thread for the arm interface of one station node, plus a
    second node and thread for the cameras, so that images never delay joint feedback."""

    def __init__(self, namespace: str = NAMESPACE, node_name: str = "r2s2r_calibration_capture"):
        self.namespace = "/" + namespace.strip("/")
        self.node_name = node_name
        self.session: str | None = None  # the node's session this process started, if any
        self.control_lock = threading.Lock()
        self.errors: list[str] = []
        self._lock = threading.Lock()
        self._status: dict | None = None
        self._status_at = -math.inf
        self._states: dict[str, tuple[float, list[float]]] = {}
        self._targets: dict[str, list[float]] = {}
        self._sequence: dict[str, int] = {}  # per side, counts the targets given
        self._waiting: dict[str, float] = {}  # per side, since when a new target waits to go out
        self._sent_at: dict[str, float] = {}
        self.publish_s_max = 0.0  # the longest single publish, for the run's record
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._spinners: list[tuple] = []  # (node, executor, thread)
        self._pubs: dict = {}
        self._clients: dict = {}
        self._msgs: dict = {}
        self._owns_context = False
        self._sender_thread: threading.Thread | None = None

    # -- life cycle -------------------------------------------------------------------------
    def start(self) -> None:
        if self._spinners:
            return
        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        from std_srvs.srv import SetBool, Trigger

        if not rclpy.ok():
            rclpy.init()
            self._owns_context = True
        self._msgs = {"JointState": JointState, "SetBool": SetBool, "Trigger": Trigger}
        node = rclpy.create_node(self.node_name)
        best_effort = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        status_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        node.create_subscription(String, f"{self.namespace}/status", self._on_status, status_qos)
        for side in SIDES:
            node.create_subscription(
                JointState,
                f"{self.namespace}/{side}_follower/state",
                lambda msg, side=side: self._on_state(side, msg),
                best_effort,
            )
            self._pubs[side] = node.create_publisher(
                JointState, f"{self.namespace}/{side}_follower/command", best_effort
            )
        for name in ("connect", "prepare", "stop"):
            self._clients[name] = node.create_client(Trigger, f"{self.namespace}/{name}")
        self._clients["set_commanding"] = node.create_client(
            SetBool, f"{self.namespace}/set_commanding"
        )
        self._spin(node)
        self._sender_thread = threading.Thread(
            target=self._sender, name="r2s2r-ros2-sender", daemon=True
        )
        self._sender_thread.start()

    def camera_node(self, name: str):
        """A node of its own for image subscriptions, spun on its own thread."""
        import rclpy

        self.start()
        node = rclpy.create_node(name)
        self._spin(node)
        return node

    def _spin(self, node) -> None:
        from rclpy.executors import SingleThreadedExecutor

        executor = SingleThreadedExecutor()
        executor.add_node(node)
        thread = threading.Thread(target=executor.spin, name=f"ros2-{node.get_name()}", daemon=True)
        thread.start()
        self._spinners.append((node, executor, thread))

    def close(self) -> None:
        """Stop sending (the node then holds any side still targeted) and leave ROS."""
        self._stop.set()
        self._wake.set()
        if self._sender_thread is not None:
            self._sender_thread.join(timeout=1.0)
        with self._lock:
            self._targets.clear()
            self._waiting.clear()
        for node, executor, thread in reversed(self._spinners):
            executor.shutdown(timeout_sec=1.0)
            thread.join(timeout=2.0)
            node.destroy_node()
        self._spinners.clear()
        if self._owns_context:
            import rclpy

            rclpy.try_shutdown()
            self._owns_context = False

    # -- feedback ---------------------------------------------------------------------------
    def _on_status(self, msg) -> None:
        try:
            status = json.loads(msg.data)
        except ValueError:
            return
        with self._lock:
            self._status, self._status_at = status, time.monotonic()

    def _on_state(self, side: str, msg) -> None:
        sample = (stamp_s(msg.header.stamp), [float(v) for v in msg.position])
        with self._lock:
            self._states[side] = sample

    def status(self) -> tuple[dict | None, float]:
        """The newest status report and its age in seconds (infinite before the first)."""
        with self._lock:
            return self._status, time.monotonic() - self._status_at

    def state(self, side: str) -> tuple[float, list[float]] | None:
        """The newest ``(wall-clock time, positions)`` of one follower: six joints, the opening."""
        with self._lock:
            return self._states.get(side)

    # -- commands ---------------------------------------------------------------------------
    def command(self, side: str, positions: Sequence[float]) -> None:
        """Keep one target (six joints in radians, the opening in metres) for ``side`` and have
        it sent at once. Never waits for ROS: the sender thread publishes it."""
        values = [float(v) for v in positions]
        if len(values) != len(JOINT_NAMES) or not all(math.isfinite(v) for v in values):
            raise ValueError("a target is seven finite values: six joints and the opening")
        with self._lock:
            self._targets[side] = values
            self._sequence[side] = self._sequence.get(side, 0) + 1
            self._waiting.setdefault(side, time.monotonic())
        self._wake.set()

    def release(self, side: str) -> None:
        """Send no more targets for ``side``; the node holds it once its targets stop."""
        with self._lock:
            self._targets.pop(side, None)
            self._waiting.pop(side, None)

    def targeted(self) -> list[str]:
        with self._lock:
            return list(self._targets)

    def send_delay(self, side: str) -> float:
        """How far the sending of ``side`` is behind: how long its newest target has waited to
        go out, or how far the resend of the last one is overdue. 0 when on time or untargeted."""
        now = time.monotonic()
        with self._lock:
            if side not in self._targets:
                return 0.0
            waiting = now - self._waiting[side] if side in self._waiting else 0.0
            overdue = now - self._sent_at[side] - KEEPALIVE_S if side in self._sent_at else 0.0
        return max(waiting, overdue, 0.0)

    def _sender(self) -> None:
        """The only thread that publishes targets: a new one at once, the last one again every
        KEEPALIVE_S (an arm in PiPER's JS mode keeps following its last target; the node holds a
        side whose targets stop). The lock is never held across a publish, so a slow one delays
        no reader of the feedback and no caller of ``command``."""
        while not self._stop.is_set():
            self._wake.wait(KEEPALIVE_S / 4)
            self._wake.clear()
            now = time.monotonic()
            with self._lock:
                due = [
                    (side, list(target), self._sequence[side])
                    for side, target in self._targets.items()
                    if side in self._waiting
                    or now - self._sent_at.get(side, -math.inf) >= KEEPALIVE_S
                ]
            for side, target, sequence in due:
                self._publish(side, target, sequence)

    def _publish(self, side: str, target: list[float], sequence: int) -> None:
        msg = self._msgs["JointState"]()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(time.time_ns(), 1_000_000_000)
        # The node judges the command's age on this monotonic stamp (node.command_origin_ns).
        msg.header.frame_id = f"monotonic_ns={time.monotonic_ns()}"
        msg.name = list(JOINT_NAMES)
        msg.position = target
        began = time.monotonic()
        try:
            self._pubs[side].publish(msg)
        except Exception as exc:  # recorded; StreamingArm.comm_problem reports it
            with self._lock:
                self.errors.append(f"{side}: target not published: {exc}")
            return
        done = time.monotonic()
        with self._lock:
            self._sent_at[side] = done
            self.publish_s_max = max(self.publish_s_max, done - began)
            if self._sequence.get(side) == sequence:
                self._waiting.pop(side, None)

    def call(self, name: str, data: bool | None = None, timeout: float = SERVICE_TIMEOUT_S) -> dict:
        """Call one of the node's services; returns ``{"success", "message"}``."""
        client = self._clients[name]
        if not client.wait_for_service(timeout_sec=timeout):
            raise TimeoutError(f"the station node offers no {self.namespace}/{name} service")
        if name == "set_commanding":
            request = self._msgs["SetBool"].Request()
            request.data = bool(data)
        else:
            request = self._msgs["Trigger"].Request()
        future = client.call_async(request)
        end = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > end:
                raise TimeoutError(f"the station node did not answer {name} within {timeout} s")
            time.sleep(0.005)
        response = future.result()
        return {"success": bool(response.success), "message": str(response.message)}


class PiperRosArm:
    """One PiPER follower through the ROS 2 station node: a ``StreamingArm``."""

    def __init__(
        self,
        link: RosLink,
        side: str,
        *,
        limits_mdeg: Sequence[Sequence[int]] | None = None,
        poll_s: float = 0.01,
    ):
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}")
        self.link, self.side, self.poll_s = link, side, poll_s
        self._limits = command_limits_rad(limits_mdeg)
        self._gripper: float | None = None
        self._clipped_at_start: int | None = None
        self._problem: str | None = None
        self.info: dict = {}

    # -- connection -------------------------------------------------------------------------
    def connect(self) -> dict:
        """Wait for the node's status and this follower's feedback; connect a node that is
        disconnected (read-only telemetry). Sends no motion command."""
        self.link.start()
        status = self._wait(lambda s: True, CONNECT_TIMEOUT_S, "a status report")
        if status.get("phase") == "disconnected":
            reply = self.link.call("connect")
            if not reply["success"]:
                raise RuntimeError(f"station node connect: {reply['message']}")
            status = self._wait(
                lambda s: s.get("phase") != "disconnected", CONNECT_TIMEOUT_S, "connect"
            )
        end = time.monotonic() + CONNECT_TIMEOUT_S
        while self.link.state(self.side) is None:
            if time.monotonic() > end:
                raise TimeoutError(f"{self.side}: no joint feedback on {self.link.namespace}")
            time.sleep(self.poll_s)
        self.info = {
            "backend": "ros2",
            "namespace": self.link.namespace,
            "side": self.side,
            "node_backend": status.get("backend"),
            "port": (status.get("ports") or {}).get(f"{self.side}_follower"),
            "phase_at_connect": status.get("phase"),
            "limits_rad": [list(x) for x in self._limits],
        }
        return dict(self.info)

    def close(self) -> None:
        """Stop targeting this arm; the last arm out revokes policy control (the node then holds
        both followers). Sends no other command."""
        self.link.release(self.side)
        if self.link.session is None or self.link.targeted():
            return
        with self.link.control_lock:
            if self.link.session is None:
                return
            try:
                reply = self.link.call("set_commanding", False)
                self.info["revoke"] = reply
            except Exception as exc:  # recorded: closing never raises
                self.info["revoke_error"] = repr(exc)
            self.link.session = None

    # -- feedback ---------------------------------------------------------------------------
    def read(self) -> JointSample | None:
        state = self.link.state(self.side)
        if state is None:
            return None
        t, positions = state
        status, age = self.link.status()
        return JointSample(
            t=t,
            q=tuple(positions[:6]),
            controlled=self._controlled(status),
            fault=self._fault(status, age),
            status=self._view(status, age),
        )

    def limits(self) -> list[tuple[float, float]]:
        return list(self._limits)

    def motion_ready(self) -> list[str]:
        status, age = self.link.status()
        reasons = []
        if status is None:
            return [f"{self.side}: no status from the station node"]
        if age > STATUS_TIMEOUT_S:
            reasons.append(f"station node status is {age:.2f} s old")
        phase = status.get("phase")
        if phase in ("disconnected", "fault", "homing", "preparing"):
            reasons.append(f"station node is {phase}: {status.get('reason') or ''}".rstrip(": "))
        if phase == "following" and not self._ours(status):
            reasons.append(f"station node is following another source ({status.get('source')})")
        if status.get("motion_stopped"):
            reasons.append("the station node's global stop is latched")
        if "start_command" not in (status.get("operations") or []):
            reasons.append(
                "the station node does not accept policy commands (follow/hold not enabled)"
            )
        device = (status.get("devices") or {}).get(f"{self.side}_follower") or {}
        if device.get("feedback") not in (None, "fresh"):
            reasons.append(f"follower feedback {device['feedback']}")
        if device.get("mode") not in (None, "CAN_CTRL"):
            reasons.append(f"follower in mode {device['mode']}, not CAN control")
        if device.get("fault_code") not in (None, 0):
            reasons.append(f"follower fault code {device['fault_code']}")
        if any(m is False for m in device.get("motors_enabled") or ()):
            reasons.append("follower motors not all enabled")
        if self.link.state(self.side) is None:
            reasons.append("no joint feedback")
        return [f"{self.side}: {r}" for r in reasons]

    # -- control ----------------------------------------------------------------------------
    def take_control(self, hold_speed_percent: int) -> None:
        """Prepare the node and authorize policy commands; nothing moves until a target is sent."""
        self.info["hold_speed_percent_ignored"] = hold_speed_percent
        with self.link.control_lock:
            status, _ = self.link.status()
            if status is not None and self._ours(status):
                self._mark_clipped(status)
                return
            # Right after a client gives up policy control the node verifies its hold, and it
            # refuses to prepare until the hold's feedback has been stable.
            status = self._wait(
                lambda s: (s.get("hold") or {}).get("state") != "requested",
                HOLD_SETTLE_TIMEOUT_S,
                "a verified hold",
            )
            phase = status.get("phase")
            if phase == "following":
                raise RuntimeError(
                    f"the station node follows another source ({status.get('source')})"
                )
            if phase not in ("connected", "not_ready", "ready"):
                raise RuntimeError(f"cannot take control while the station node is {phase}")
            if phase != "ready":
                self._check(self.link.call("prepare"), "prepare")
                self._wait(lambda s: s.get("phase") == "ready", PREPARE_TIMEOUT_S, "prepare")
            self._check(self.link.call("set_commanding", True), "set_commanding")
            status = self._wait(
                lambda s: (
                    s.get("phase") == "following"
                    and s.get("source") == "command"
                    and bool(s.get("session"))
                ),
                START_TIMEOUT_S,
                "policy control",
            )
            self.link.session = status["session"]
        self._mark_clipped(status)

    def _measured_gripper_target(self) -> float:
        state = self.link.state(self.side)
        if state is None:
            raise RuntimeError(f"{self.side}: no joint feedback")
        opening = float(state[1][6]) if len(state[1]) > 6 else 0.0
        if not math.isfinite(opening):
            raise ValueError(f"{self.side}: invalid measured gripper opening {opening}")
        status, _ = self.link.status()
        maximum = (status or {}).get("command_open_max_m", Settings.gripper_open_max_m)
        return min(maximum, max(0.0, opening))

    def enter_stream(self, q: Sequence[float]) -> None:
        self._gripper = self._measured_gripper_target()
        self._send(q)

    def send_stream(self, q: Sequence[float]) -> None:
        if self._gripper is None:
            self._problem = "a streamed target before entering streaming"
            return
        self._send(q)

    def leave_stream(self, q: Sequence[float]) -> None:
        """The node has no separate hold mode for a commanded side: ``q`` stays the target."""
        self.send_stream(q)

    def hold(self, q: Sequence[float]) -> None:
        if self._gripper is None:
            self._gripper = self._measured_gripper_target()
        self._send(q)

    def comm_problem(self) -> str | None:
        if self.link.errors:
            return self.link.errors[0]
        if self._problem is not None:
            return self._problem
        status, _ = self.link.status()
        clipped = ((status or {}).get("command_clipped") or {}).get(self.side)
        if (
            self._clipped_at_start is not None
            and clipped is not None
            and clipped > self._clipped_at_start
        ):
            return f"{clipped - self._clipped_at_start} targets clipped to the station node's joint travel"
        delay = self.link.send_delay(self.side)
        if delay > SEND_LATE_S:
            return CommandDelay(f"targets not sent for {delay:.3f} s")
        return None

    # -- helpers ----------------------------------------------------------------------------
    def _send(self, q: Sequence[float]) -> None:
        if len(q) != 6:
            raise ValueError(f"{self.side}: six joint targets expected, got {len(q)}")
        self.link.command(self.side, [*q, self._gripper])

    def _ours(self, status: dict) -> bool:
        return (
            self.link.session is not None
            and status.get("phase") == "following"
            and status.get("source") == "command"
            and status.get("session") == self.link.session
        )

    def _controlled(self, status: dict | None) -> bool:
        return status is not None and self._ours(status)

    def _fault(self, status: dict | None, age: float) -> str | None:
        if status is None:
            return "no status from the station node"
        if age > STATUS_TIMEOUT_S:
            return f"station node status {age:.2f} s old"
        if status.get("phase") == "fault":
            return f"station node fault: {status.get('reason')}"
        if status.get("motion_stopped"):
            return "the station node's global stop is latched"
        device = (status.get("devices") or {}).get(f"{self.side}_follower") or {}
        if device.get("fault_code") not in (None, 0):
            return f"follower fault code {device['fault_code']}"
        return None

    def _view(self, status: dict | None, age: float) -> dict:
        status = status or {}
        return {
            "phase": status.get("phase"),
            "source": status.get("source"),
            "reason": status.get("reason"),
            "active": self.side in (status.get("active_sides") or ()),
            "status_age_s": None if math.isinf(age) else round(age, 3),
        }

    def _mark_clipped(self, status: dict) -> None:
        if self._clipped_at_start is None:
            self._clipped_at_start = int((status.get("command_clipped") or {}).get(self.side, 0))

    def _wait(self, ready: Callable[[dict], bool], timeout: float, what: str) -> dict:
        end = time.monotonic() + timeout
        while True:
            status, age = self.link.status()
            if status is not None and age <= STATUS_TIMEOUT_S and ready(status):
                return status
            if time.monotonic() > end:
                last = (
                    "no status"
                    if status is None
                    else f"{status.get('phase')}: {status.get('reason')}"
                )
                raise TimeoutError(f"station node: {what} not reached within {timeout} s ({last})")
            time.sleep(self.poll_s)

    @staticmethod
    def _check(reply: dict, what: str) -> None:
        if not reply["success"]:
            raise RuntimeError(f"station node {what}: {reply['message']}")


class PiperRosCameras:
    """The station's colour streams, from the camera publisher, as a calibration frame source."""

    def __init__(
        self, link: RosLink, *, prefix: str = CAMERA_PREFIX, roles: dict[str, str] | None = None
    ):
        self.link, self.prefix = link, "/" + prefix.strip("/")
        self.roles = dict(roles or CAMERA_ROLES)
        self._lock = threading.Lock()
        self._intrinsics: dict[str, dict] = {}
        self._seen: dict[str, float] = {}
        self._request: dict | None = None
        self._reply: dict | None = None
        self._writer: threading.Thread | None = None
        self._node = None

    def start(self, timeout: float = 10.0) -> dict:
        """Subscribe and wait for every camera's CameraInfo and a first image; returns the
        intrinsics by capture role."""
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image

        self._node = self.link.camera_node("r2s2r_calibration_cameras")
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        for role, node_role in self.roles.items():
            base = f"{self.prefix}/{node_role}/color"
            self._node.create_subscription(
                Image, f"{base}/image_raw", lambda msg, role=role: self._on_image(role, msg), qos
            )
            self._node.create_subscription(
                CameraInfo,
                f"{base}/camera_info",
                lambda msg, role=role: self._on_info(role, msg),
                qos,
            )
        end = time.monotonic() + timeout
        while True:
            with self._lock:
                missing = [
                    r for r in self.roles if r not in self._intrinsics or r not in self._seen
                ]
            if not missing:
                return self.intrinsics()
            if time.monotonic() > end:
                topics = [f"{self.prefix}/{self.roles[r]}/color" for r in missing]
                raise TimeoutError(f"no images and camera info within {timeout} s on {topics}")
            time.sleep(0.05)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.join(timeout=10.0)

    # -- the FrameSource of r2s2r.real2sim.capture.capture ----------------------------------
    def intrinsics(self) -> dict:
        with self._lock:
            return {role: dict(c) for role, c in self._intrinsics.items()}

    def request(self, folder, label: str, samples: int) -> None:
        with self._lock:
            self._reply = None
            self._request = {
                "folder": Path(folder),
                "label": str(label),
                "samples": int(samples),
                "since": time.time(),
                "images": {role: [] for role in self.roles},
                "done": False,
            }

    def poll(self) -> dict | None:
        with self._lock:
            if self._reply is not None:
                reply, self._reply, self._request = self._reply, None, None
                return reply
            request = self._request
            if (
                request is not None
                and not request["done"]
                and time.time() > request["since"] + CAPTURE_TIMEOUT_S
            ):
                counts = {role: len(v) for role, v in request["images"].items()}
                self._request = None
                return {
                    "label": request["label"],
                    "error": f"frames within {CAPTURE_TIMEOUT_S} s: {counts}",
                }
        return None

    # -- callbacks --------------------------------------------------------------------------
    def _on_info(self, role: str, msg) -> None:
        record = camera_intrinsics(msg)
        with self._lock:
            self._intrinsics[role] = record

    def _on_image(self, role: str, msg) -> None:
        now = time.time()
        with self._lock:
            self._seen[role] = now
            request = self._request
            if request is None or request["done"] or now < request["since"] + CAPTURE_SKIP_S:
                return
            kept = request["images"][role]
            if len(kept) >= request["samples"]:
                return
        try:
            image = image_array(msg)
        except ValueError as exc:
            with self._lock:
                self._reply = {"label": request["label"], "error": f"{role}: {exc}"}
            return
        with self._lock:
            if self._request is not request or request["done"]:
                return
            kept.append((image, stamp_s(msg.header.stamp)))
            if all(len(v) >= request["samples"] for v in request["images"].values()):
                request["done"] = True
                self._writer = threading.Thread(
                    target=self._write, args=(request,), name="r2s2r-capture-writer", daemon=True
                )
                self._writer.start()

    def _write(self, request: dict) -> None:
        """Write the frames as PNG files away from the control loop; the reply is polled."""
        try:
            import cv2

            frames = []
            (request["folder"] / request["label"]).mkdir(parents=True, exist_ok=True)
            for role in self.roles:
                for k, (image, t) in enumerate(request["images"][role]):
                    rgb = f"{request['label']}/{role}-{k:02d}-rgb.png"
                    if not cv2.imwrite(str(request["folder"] / rgb), image):
                        raise OSError(f"could not write {rgb}")
                    frames.append({"camera": role, "sample": k, "rgb": rgb, "t": round(t, 6)})
            reply = {"label": request["label"], "frames": frames}
        except Exception as exc:  # reported through poll()
            reply = {"label": request["label"], "error": str(exc)}
        with self._lock:
            if self._request is request:
                self._reply = reply
