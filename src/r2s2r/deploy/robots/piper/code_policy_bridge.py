#!/usr/bin/env python3
"""Minimal, config-driven ROS 2 HTTP bridge for AgileX Piper dual-arm stations.

Runs on the robot workstation host in READ-ONLY mode by default. Motion and
enable endpoints return HTTP 403 unless the operator explicitly passes
`--allow-command`.

Commands only ever reach the arms through the PiPER station's ROS 2 safety node
(`r2s2r.hardware.piper.ros2.node`, node name `inspatio_piper_adapter`), which bounds,
rate-limits and holds every motion. Before any motion request the bridge checks that
the namespace's status comes from that node and that it is the only reader of the
command topics; otherwise it refuses with HTTP 403 (`UnprotectedHardwareError`), so a
driver that writes to the CAN bus directly can never be steered from here. The safety
node's simulation backend (`--backend sim`) passes the same check.

Example (robot host):
  # 1. Safe read-only mode (verify /health, /state, and cameras first):
  python src/r2s2r/deploy/robots/piper/code_policy_bridge.py --config config.yaml --direct-realsense

  # 2. Command-enabled mode (only after --check-only passes and workspace is clear):
  python src/r2s2r/deploy/robots/piper/code_policy_bridge.py --config config.yaml --direct-realsense --allow-command
"""

from __future__ import annotations

import argparse
import base64
import json
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

CAMERA_ROLES = ("front", "left_wrist", "right_wrist")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18765
DEFAULT_NAMESPACE = "/inspatio/piper"  # the station safety node's default (four_arm.yaml)
DEFAULT_MAX_GRIPPER_M = 0.089
# A chunk starts from the previous target when that target is at most this old (seconds).
CHUNK_JOIN_MAX_AGE_S = 0.25
# The station's ROS 2 safety node (r2s2r/hardware/piper/ros2/node.py) and its backends.
SAFETY_NODE_NAME = "inspatio_piper_adapter"
SAFETY_NODE_BACKENDS = ("sim", "socketcan")
FOLLOWER_SIDES = ("left_follower", "right_follower")
MONOTONIC_FRAME = "monotonic_ns="  # node.command_origin_ns judges the age on this clock


class UnprotectedHardwareError(PermissionError):
    """A motion request would not pass through the PiPER station's ROS 2 safety node."""


class TrajectoryBusyError(RuntimeError):
    """Another trajectory is running: two at once would send the arms interleaved targets."""


def _namespace_prefix(namespace: str) -> str:
    path = namespace.strip("/")
    return f"/{path}" if path else ""  # At the ROS root, "/status" already has its slash.


def station_guard(
    namespace: str,
    status: dict[str, Any] | None,
    command_readers: dict[str, list[tuple[str, str]]],
) -> dict[str, Any]:
    """Whether motion commands on ``namespace`` reach the arms only through the safety node.

    ``status`` is the newest JSON of ``<namespace>/status``; ``command_readers`` maps each
    follower to the ``(node name, node namespace)`` of every subscriber of its command topic.
    Returns ``{"ok", "reason", "backend"}``; ``ok`` is True only when the status is the safety
    node's, it offers policy control, and it alone reads both command topics.
    """
    ns = _namespace_prefix(namespace)

    def refuse(reason: str) -> dict[str, Any]:
        return {"ok": False, "reason": reason, "backend": None}

    if not isinstance(status, dict):
        return refuse(f"no status on {ns}/status: the PiPER station safety node is not running")
    backend = status.get("backend")
    if backend not in SAFETY_NODE_BACKENDS or not isinstance(status.get("operations"), list):
        return refuse(f"{ns}/status does not come from the PiPER station safety node")
    if "start_command" not in status["operations"]:
        return refuse("the station does not offer policy control (hardware follow/hold off)")
    for side in FOLLOWER_SIDES:
        topic = f"{ns}/{side}/command"
        readers = command_readers.get(side) or []
        if not readers:
            return refuse(f"the station safety node does not read {topic}")
        others = sorted(
            f"{n_ns.rstrip('/')}/{name}"
            for name, n_ns in readers
            if name != SAFETY_NODE_NAME or n_ns.rstrip("/") != ns
        )
        if others:
            return refuse(
                f"{topic} is also read by {', '.join(others)}: a driver outside the station "
                "safety node could write to the arm"
            )
    return {"ok": True, "reason": "", "backend": backend}


def load_bridge_config(path: str | Path | None) -> dict[str, Any]:
    """Load optional YAML config for bridge host/namespace/camera serials."""
    if not path:
        return {}
    cfg_path = Path(path).expanduser()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Bridge config not found: {cfg_path}")
    import yaml

    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Bridge config must be a YAML mapping: {cfg_path}")
    return data


def _clamp_gripper_array(raw_grip: Any, n_steps: int, max_gripper_m: float) -> np.ndarray:
    if isinstance(raw_grip, (list, tuple, np.ndarray)):
        arr = np.clip(np.asarray(raw_grip, dtype=np.float64), 0.0, max_gripper_m)
        if arr.shape != (n_steps,):
            raise ValueError(
                f"gripper_m length {arr.shape} must match waypoints length ({n_steps},)"
            )
        return arr
    val = float(np.clip(float(raw_grip), 0.0, max_gripper_m))
    return np.full(n_steps, val, dtype=np.float64)


def upsample_single_arm(
    q_start: np.ndarray,
    g_start: float,
    waypoints: np.ndarray,
    grip_arr: np.ndarray,
    *,
    dt_s: float = 0.02,
    stream_hz: float = 100.0,
    max_gripper_m: float = DEFAULT_MAX_GRIPPER_M,
) -> list[list[float]]:
    """Linearly upsample 50 Hz (N, 6) waypoints to dense 100 Hz 7D [j1..j6, grip] commands."""
    wps = np.asarray(waypoints, dtype=np.float64)
    if wps.ndim != 2 or wps.shape[1] != 6:
        raise ValueError(f"waypoints must have shape (N, 6), got {wps.shape}")
    sub = max(1, int(round(max(0.005, float(dt_s)) * float(np.clip(stream_hz, 25.0, 200.0)))))
    dense: list[list[float]] = []
    prev_q = np.asarray(q_start, dtype=np.float64).reshape(6)
    prev_g = float(np.clip(float(g_start), 0.0, max_gripper_m))
    for idx in range(wps.shape[0]):
        nxt_q = wps[idx]
        nxt_g = float(np.clip(float(grip_arr[idx]), 0.0, max_gripper_m))
        for k in range(1, sub + 1):
            a = k / sub
            q_k = (1.0 - a) * prev_q + a * nxt_q
            g_k = (1.0 - a) * prev_g + a * nxt_g
            dense.append(
                [
                    float(q_k[0]),
                    float(q_k[1]),
                    float(q_k[2]),
                    float(q_k[3]),
                    float(q_k[4]),
                    float(q_k[5]),
                    float(g_k),
                ]
            )
        prev_q, prev_g = nxt_q, nxt_g
    return dense


def upsample_bimanual(
    left_start: tuple[np.ndarray, float],
    right_start: tuple[np.ndarray, float],
    left_wps: np.ndarray,
    right_wps: np.ndarray,
    left_grip: np.ndarray,
    right_grip: np.ndarray,
    *,
    dt_s: float = 0.02,
    stream_hz: float = 100.0,
    max_gripper_m: float = DEFAULT_MAX_GRIPPER_M,
) -> list[tuple[list[float], list[float]]]:
    """Synchronously upsample dual-arm waypoints to dense 100 Hz command pairs."""
    dense_l = upsample_single_arm(
        left_start[0],
        left_start[1],
        left_wps,
        left_grip,
        dt_s=dt_s,
        stream_hz=stream_hz,
        max_gripper_m=max_gripper_m,
    )
    dense_r = upsample_single_arm(
        right_start[0],
        right_start[1],
        right_wps,
        right_grip,
        dt_s=dt_s,
        stream_hz=stream_hz,
        max_gripper_m=max_gripper_m,
    )
    return list(zip(dense_l, dense_r))


class DirectRealSenseManager:
    """Reads configured D435 cameras by serial with color-aligned depth and atomic RGB-D snapshots."""

    def __init__(
        self,
        camera_serials: dict[str, str],
        *,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        exposure: int | None = 200,
        gain: int | None = 64,
    ) -> None:
        self.camera_serials = {
            k: str(v) for k, v in camera_serials.items() if v and not str(v).startswith("<")
        }
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.exposure = exposure
        self.gain = gain
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frames: dict[str, dict[str, Any]] = {}
        self._infos: dict[str, dict[str, Any]] = {}
        self._threads: list[threading.Thread] = []
        self._pipelines: list[Any] = []
        self.errors: dict[str, str] = {}

    def start(self) -> None:
        import pyrealsense2 as rs

        if not self.camera_serials:
            raise ValueError(
                "No valid camera serials configured for --direct-realsense (check config.yaml)."
            )
        ctx = rs.context()
        found = {d.get_info(rs.camera_info.serial_number): d for d in ctx.query_devices()}
        for role, serial in self.camera_serials.items():
            if serial not in found:
                self.errors[role] = f"Serial {serial} not found (seen: {sorted(found.keys())})"
                print(f"[realsense] WARN {role}: {self.errors[role]}", flush=True)
                continue
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            profile = pipe.start(cfg)
            self._pipelines.append(pipe)

            dev = profile.get_device()
            if self.exposure is not None:
                for sensor in dev.query_sensors():
                    name = sensor.get_info(rs.camera_info.name)
                    if "RGB" in name or "Color" in name:
                        try:
                            sensor.set_option(rs.option.enable_auto_exposure, 0)
                            sensor.set_option(rs.option.exposure, int(self.exposure))
                            if self.gain is not None:
                                sensor.set_option(rs.option.gain, int(self.gain))
                        except Exception as exc:
                            print(f"[realsense] WARN {role} exposure opt: {exc}", flush=True)

            depth_scale = float(dev.first_depth_sensor().get_depth_scale())
            c_intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            with self._lock:
                self._infos[role] = {
                    "width": int(c_intr.width),
                    "height": int(c_intr.height),
                    "k": [
                        float(c_intr.fx),
                        0.0,
                        float(c_intr.ppx),
                        0.0,
                        float(c_intr.fy),
                        float(c_intr.ppy),
                        0.0,
                        0.0,
                        1.0,
                    ],
                    "d": [float(x) for x in c_intr.coeffs],
                    "depth_scale_m": depth_scale,
                    "aligned_to_color": True,
                }
            align = rs.align(rs.stream.color)
            th = threading.Thread(
                target=self._loop, args=(role, pipe, align, depth_scale), daemon=True
            )
            th.start()
            self._threads.append(th)
            print(
                f"[realsense] READY {role} ({serial}) {self.width}x{self.height}@{self.fps} (scale={depth_scale})",
                flush=True,
            )

    def _loop(self, role: str, pipe: Any, align: Any, depth_scale: float) -> None:
        for _ in range(10):
            if self._stop.is_set():
                return
            try:
                pipe.wait_for_frames(timeout_ms=2000)
            except Exception:
                pass
        while not self._stop.is_set():
            try:
                frames = pipe.wait_for_frames(timeout_ms=1500)
                aligned = align.process(frames)
                cf = aligned.get_color_frame()
                df = aligned.get_depth_frame()
                if not cf or not df:
                    continue
                bgr = np.asanyarray(cf.get_data()).copy()
                dep = np.asanyarray(df.get_data()).copy()
                ts = time.time()
                with self._lock:
                    self._frames[role] = {
                        "bgr": bgr,
                        "z16": dep,
                        "depth_scale_m": depth_scale,
                        "received_s": ts,
                    }
            except Exception as exc:
                self.errors[role] = str(exc)
                time.sleep(0.05)

    def get_rgbd_payload(self, role: str) -> dict[str, Any] | None:
        """Atomic same-frame RGB + aligned Depth payload (zero inter-endpoint frame skew)."""
        import cv2

        with self._lock:
            entry = self._frames.get(role)
            info = self._infos.get(role)
        if entry is None:
            return None
        bgr = entry["bgr"]
        z16 = entry["z16"]
        ok_c, buf_c = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        ok_d, buf_d = cv2.imencode(".png", z16)
        if not (ok_c and ok_d):
            return None
        return {
            "width": int(bgr.shape[1]),
            "height": int(bgr.shape[0]),
            "encoding": "bgr8",
            "jpeg_b64": base64.b64encode(buf_c.tobytes()).decode("ascii"),
            "png16_b64": base64.b64encode(buf_d.tobytes()).decode("ascii"),
            "depth_scale_m": float(entry["depth_scale_m"]),
            "aligned_to_color": True,
            "received_s": float(entry["received_s"]),
            "camera_info": info,
        }

    def get_color_payload(self, role: str) -> dict[str, Any] | None:
        import cv2

        with self._lock:
            entry = self._frames.get(role)
            info = self._infos.get(role)
        if entry is None:
            return None
        bgr = entry["bgr"]
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return None
        return {
            "width": int(bgr.shape[1]),
            "height": int(bgr.shape[0]),
            "encoding": "bgr8",
            "jpeg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "received_s": float(entry["received_s"]),
            "camera_info": info,
        }

    def get_depth_payload(self, role: str) -> dict[str, Any] | None:
        import cv2

        with self._lock:
            entry = self._frames.get(role)
            info = self._infos.get(role)
        if entry is None:
            return None
        z16 = entry["z16"]
        ok, buf = cv2.imencode(".png", z16)
        if not ok:
            return None
        return {
            "width": int(z16.shape[1]),
            "height": int(z16.shape[0]),
            "depth_scale_m": float(entry["depth_scale_m"]),
            "aligned_to_color": True,
            "png16_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "received_s": float(entry["received_s"]),
            "camera_info": info,
        }

    def roles_ready(self) -> tuple[list[str], list[str]]:
        with self._lock:
            ready = sorted(self._frames.keys())
            return ready, ready

    def stop(self) -> None:
        self._stop.set()
        for th in self._threads:
            th.join(timeout=1.0)
        for p in self._pipelines:
            try:
                p.stop()
            except Exception:
                pass
        self._pipelines.clear()


def _create_ros2_bridge_node(
    namespace: str = DEFAULT_NAMESPACE,
    allow_command: bool = False,
    rs_mgr: DirectRealSenseManager | None = None,
    max_gripper_m: float = DEFAULT_MAX_GRIPPER_M,
) -> Any:
    """Create the ROS 2 bridge node with lazy rclpy imports."""
    import cv2
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from std_msgs.msg import String
    from std_srvs.srv import SetBool, Trigger

    class PiperRos2BridgeNode(Node):
        def __init__(self) -> None:
            super().__init__("piper_sim2real_bridge")
            self.ns = _namespace_prefix(namespace)
            self.allow_command = bool(allow_command)
            self.rs_mgr = rs_mgr
            self.max_gripper_m = float(max_gripper_m)
            self._lock = threading.Lock()

            self.station_status: dict[str, Any] | None = None
            self.joint_states: dict[str, dict[str, Any]] = {}
            self.camera_frames: dict[str, dict[str, Any]] = {}
            self.depth_frames: dict[str, dict[str, Any]] = {}
            self.camera_infos: dict[str, dict[str, Any]] = {}

            self._last_cmd: dict[str, tuple[list[float], float]] = {}
            self._cmd_watchdog_s = 0.45
            self._traj_abort = threading.Event()
            self._streaming_sides: set[str] = set()

            best_effort_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
            )
            status_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )

            self.create_subscription(String, f"{self.ns}/status", self._on_status, status_qos)
            for side in ("left_follower", "right_follower"):
                self.create_subscription(
                    JointState,
                    f"{self.ns}/{side}/state",
                    lambda msg, s=side: self._on_joint_state(s, msg),
                    best_effort_qos,
                )

            if self.rs_mgr is None:
                cam_qos = QoSProfile(
                    reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST,
                    depth=5,
                )
                for role in CAMERA_ROLES:
                    self.create_subscription(
                        Image,
                        f"{self.ns}/cameras/{role}/color/image_raw",
                        lambda msg, r=role: self._on_color_image(r, msg),
                        cam_qos,
                    )
                    self.create_subscription(
                        Image,
                        f"{self.ns}/cameras/{role}/depth/image_rect_raw",
                        lambda msg, r=role: self._on_depth_image(r, msg),
                        cam_qos,
                    )
                    self.create_subscription(
                        CameraInfo,
                        f"{self.ns}/cameras/{role}/color/camera_info",
                        lambda msg, r=role: self._on_camera_info(r, msg),
                        cam_qos,
                    )

            self._cmd_pubs: dict[str, Any] = {}
            if self.allow_command:
                for side in ("left_follower", "right_follower"):
                    self._cmd_pubs[side] = self.create_publisher(
                        JointState, f"{self.ns}/{side}/command", best_effort_qos
                    )
                self.create_timer(
                    0.01, self._republish_fresh_targets
                )  # 100 Hz local freshness heartbeat

            self._connect_client = self.create_client(Trigger, f"{self.ns}/connect")
            self._disconnect_client = self.create_client(Trigger, f"{self.ns}/disconnect")
            self._stop_client = self.create_client(Trigger, f"{self.ns}/stop_motion")
            self._hold_client = self.create_client(Trigger, f"{self.ns}/hold")
            self._prepare_client = self.create_client(Trigger, f"{self.ns}/prepare")
            self._home_all_client = self.create_client(Trigger, f"{self.ns}/home_all")
            self._commanding_client = self.create_client(SetBool, f"{self.ns}/set_commanding")

        def _on_status(self, msg: Any) -> None:
            try:
                parsed = json.loads(msg.data)
            except Exception:
                parsed = {"raw": msg.data}
            with self._lock:
                self.station_status = parsed

        def _on_joint_state(self, side: str, msg: Any) -> None:
            pos = list(msg.position)
            q = pos[:6] if len(pos) >= 6 else pos
            grip = float(pos[6]) if len(pos) >= 7 else 0.0
            with self._lock:
                self.joint_states[side] = {
                    "q": q,
                    "gripper_m": grip,
                    "names": list(msg.name),
                    "received_s": time.time(),
                }

        def _on_color_image(self, role: str, msg: Any) -> None:
            if msg.encoding not in ("bgr8", "rgb8"):
                return
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            bgr = arr if msg.encoding == "bgr8" else cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if not ok:
                return
            with self._lock:
                self.camera_frames[role] = {
                    "width": int(msg.width),
                    "height": int(msg.height),
                    "encoding": msg.encoding,
                    "jpeg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                    "received_s": time.time(),
                }

        def _on_depth_image(self, role: str, msg: Any) -> None:
            if msg.encoding != "16UC1":
                return
            arr = np.frombuffer(msg.data, dtype=np.uint16).reshape((msg.height, msg.width))
            ok, buf = cv2.imencode(".png", arr)
            if not ok:
                return
            with self._lock:
                self.depth_frames[role] = {
                    "width": int(msg.width),
                    "height": int(msg.height),
                    "depth_scale_m": 0.001,
                    "aligned_to_color": False,
                    "png16_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                    "received_s": time.time(),
                }

        def _on_camera_info(self, role: str, msg: Any) -> None:
            with self._lock:
                self.camera_infos[role] = {
                    "width": int(msg.width),
                    "height": int(msg.height),
                    "k": [float(x) for x in msg.k],
                    "d": [float(x) for x in msg.d],
                }

        def station_guard(self) -> dict[str, Any]:
            readers = {
                side: [
                    (info.node_name, info.node_namespace)
                    for info in self.get_subscriptions_info_by_topic(f"{self.ns}/{side}/command")
                ]
                for side in FOLLOWER_SIDES
            }
            with self._lock:
                status = self.station_status
            return station_guard(self.ns, status, readers)

        def _require_safety_node(self) -> None:
            """Raise unless motion commands reach the arms only through the safety node."""
            guard = self.station_guard()
            if not guard["ok"]:
                raise UnprotectedHardwareError(
                    f"SAFETY: refusing to command the arms: {guard['reason']}. Code-policy "
                    f"commands must go through the PiPER station's ROS 2 safety node "
                    f"({SAFETY_NODE_NAME}); start it (stations/piper_dual/start_station_ros2.sh, "
                    f"or its --backend sim) and point --namespace at it."
                )

        def _publish_joint_target(self, side: str, pos7: list[float]) -> None:
            js = JointState()
            ns = time.time_ns()
            js.header.stamp.sec, js.header.stamp.nanosec = divmod(ns, 1_000_000_000)
            js.header.frame_id = f"{MONOTONIC_FRAME}{time.monotonic_ns()}"
            js.name = [f"joint{i + 1}" for i in range(6)] + ["gripper"]
            js.position = pos7
            self._cmd_pubs[side].publish(js)

        def _republish_fresh_targets(self) -> None:
            now_m = time.monotonic()
            with self._lock:
                active = [
                    (s, pos)
                    for s, (pos, ts) in self._last_cmd.items()
                    if (s not in self._streaming_sides) and (now_m - ts <= self._cmd_watchdog_s)
                ]
            for side, pos in active:
                self._publish_joint_target(side, pos)

        def execute_trajectory(self, body: dict[str, Any]) -> dict[str, Any]:
            if not self.allow_command:
                raise PermissionError(
                    "Bridge started in read-only mode (restart with --allow-command)."
                )
            self._require_safety_node()
            side = str(body.get("side", ""))
            if side not in ("left_follower", "right_follower"):
                raise ValueError(f"side must be 'left_follower' or 'right_follower', got {side!r}")
            raw_wps = body.get("waypoints") or []
            if not raw_wps:
                return {"ok": True, "completed": True, "steps_sent": 0}
            dt_s = max(0.005, float(body.get("dt_s", 0.02)))
            stream_hz = float(np.clip(float(body.get("stream_hz", 100.0)), 25.0, 200.0))
            tick_dt = 1.0 / stream_hz
            stop_grip = body.get("stop_on_grip_drop_m")
            stop_grip_m = float(stop_grip) if stop_grip is not None else None
            drop_confirm = max(1, int(body.get("drop_confirm_steps", 3)))

            wps_arr = np.asarray(raw_wps, dtype=np.float64)
            grip_arr = _clamp_gripper_array(
                body.get("gripper_m", 0.06), wps_arr.shape[0], self.max_gripper_m
            )
            with self._lock:
                cur_st = self.joint_states.get(side)
                q_start = (
                    np.asarray(cur_st["q"], dtype=np.float64)
                    if cur_st is not None
                    else wps_arr[0].copy()
                )
                g_start = float(cur_st["gripper_m"]) if cur_st is not None else float(grip_arr[0])
                # Chunks that follow one another continue from the last target sent, not from the
                # measured pose: the arm trails its target, so restarting from the measurement
                # steps the target backwards and jerks the arm at every chunk.
                last = self._last_cmd.get(side)
                if last is not None and time.monotonic() - last[1] <= CHUNK_JOIN_MAX_AGE_S:
                    q_start = np.asarray(last[0][:6], dtype=np.float64)
                    g_start = float(last[0][6])

            dense_pos7 = upsample_single_arm(
                q_start,
                g_start,
                wps_arr,
                grip_arr,
                dt_s=dt_s,
                stream_hz=stream_hz,
                max_gripper_m=self.max_gripper_m,
            )
            sub = max(1, int(round(dt_s / tick_dt)))
            drop_confirm_ticks = max(drop_confirm, drop_confirm * sub)

            self._traj_abort.clear()
            with self._lock:
                self._streaming_sides.add(side)
            steps_sent, completed, aborted_reason, low_streak = 0, True, "", 0
            try:
                t_start = time.monotonic()
                for i, pos7 in enumerate(dense_pos7):
                    if self._traj_abort.is_set():
                        completed, aborted_reason = False, "stop_motion"
                        break
                    self._publish_joint_target(side, pos7)
                    now_m = time.monotonic()
                    with self._lock:
                        self._last_cmd[side] = (pos7, now_m)
                        live_st = self.joint_states.get(side)
                        live_g = float(live_st["gripper_m"]) if live_st is not None else None
                    steps_sent += 1
                    if stop_grip_m is not None and live_g is not None:
                        if live_g < stop_grip_m:
                            low_streak += 1
                            if low_streak >= drop_confirm_ticks:
                                completed, aborted_reason = (
                                    False,
                                    f"grip_drop({live_g * 1000:.1f}mm)",
                                )
                                break
                        else:
                            low_streak = 0
                    sleep_s = (t_start + (i + 1) * tick_dt) - time.monotonic()
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
            finally:
                with self._lock:
                    self._streaming_sides.discard(side)

            return {
                "ok": True,
                "completed": completed,
                "aborted_reason": aborted_reason,
                "steps_sent": steps_sent,
                "stream_hz": stream_hz,
            }

        def execute_bimanual_trajectory(self, body: dict[str, Any]) -> dict[str, Any]:
            if not self.allow_command:
                raise PermissionError(
                    "Bridge started in read-only mode (restart with --allow-command)."
                )
            self._require_safety_node()
            raw_l = body.get("left_waypoints") or []
            raw_r = body.get("right_waypoints") or []
            if not raw_l or len(raw_l) != len(raw_r):
                raise ValueError(
                    "left_waypoints and right_waypoints must be non-empty and have equal length"
                )
            dt_s = max(0.005, float(body.get("dt_s", 0.02)))
            stream_hz = float(np.clip(float(body.get("stream_hz", 100.0)), 25.0, 200.0))
            tick_dt = 1.0 / stream_hz
            l_arr = np.asarray(raw_l, dtype=np.float64)
            r_arr = np.asarray(raw_r, dtype=np.float64)
            lg_arr = _clamp_gripper_array(
                body.get("left_gripper_m", 0.06), l_arr.shape[0], self.max_gripper_m
            )
            rg_arr = _clamp_gripper_array(
                body.get("right_gripper_m", 0.06), r_arr.shape[0], self.max_gripper_m
            )

            with self._lock:
                st_l = self.joint_states.get("left_follower")
                st_r = self.joint_states.get("right_follower")
                l_start = (
                    np.asarray(st_l["q"], dtype=np.float64)
                    if st_l is not None
                    else l_arr[0].copy(),
                    float(st_l["gripper_m"]) if st_l is not None else float(lg_arr[0]),
                )
                r_start = (
                    np.asarray(st_r["q"], dtype=np.float64)
                    if st_r is not None
                    else r_arr[0].copy(),
                    float(st_r["gripper_m"]) if st_r is not None else float(rg_arr[0]),
                )
                now_m = time.monotonic()
                last_l = self._last_cmd.get("left_follower")
                last_r = self._last_cmd.get("right_follower")
                if last_l is not None and now_m - last_l[1] <= CHUNK_JOIN_MAX_AGE_S:
                    l_start = (np.asarray(last_l[0][:6], dtype=np.float64), float(last_l[0][6]))
                if last_r is not None and now_m - last_r[1] <= CHUNK_JOIN_MAX_AGE_S:
                    r_start = (np.asarray(last_r[0][:6], dtype=np.float64), float(last_r[0][6]))

            dense_pairs = upsample_bimanual(
                l_start,
                r_start,
                l_arr,
                r_arr,
                lg_arr,
                rg_arr,
                dt_s=dt_s,
                stream_hz=stream_hz,
                max_gripper_m=self.max_gripper_m,
            )
            self._traj_abort.clear()
            with self._lock:
                self._streaming_sides.update(("left_follower", "right_follower"))
            steps_sent, completed, aborted_reason = 0, True, ""
            try:
                t_start = time.monotonic()
                for i, (lpos7, rpos7) in enumerate(dense_pairs):
                    if self._traj_abort.is_set():
                        completed, aborted_reason = False, "stop_motion"
                        break
                    self._publish_joint_target("left_follower", lpos7)
                    self._publish_joint_target("right_follower", rpos7)
                    now_m = time.monotonic()
                    with self._lock:
                        self._last_cmd["left_follower"] = (lpos7, now_m)
                        self._last_cmd["right_follower"] = (rpos7, now_m)
                    steps_sent += 1
                    sleep_s = (t_start + (i + 1) * tick_dt) - time.monotonic()
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
            finally:
                with self._lock:
                    self._streaming_sides.discard("left_follower")
                    self._streaming_sides.discard("right_follower")

            return {
                "ok": True,
                "completed": completed,
                "aborted_reason": aborted_reason,
                "steps_sent": steps_sent,
                "stream_hz": stream_hz,
            }

        def publish_command(self, body: dict[str, Any]) -> dict[str, Any]:
            if not self.allow_command:
                raise PermissionError(
                    "Bridge started in read-only mode (restart with --allow-command)."
                )
            self._require_safety_node()
            sent: list[str] = []
            now_m = time.monotonic()
            for side in ("left_follower", "right_follower"):
                if side not in body:
                    continue
                item = body[side]
                q = [float(x) for x in item["q"]]
                grip = float(np.clip(float(item.get("gripper_m", 0.06)), 0.0, self.max_gripper_m))
                if len(q) != 6:
                    raise ValueError(f"{side}.q must have 6 floats")
                pos7 = q + [grip]
                self._publish_joint_target(side, pos7)
                with self._lock:
                    self._last_cmd[side] = (pos7, now_m)
                sent.append(side)
            return {"ok": True, "published": sent}

        def _call_trigger(self, client: Any, name: str, timeout_s: float = 5.0) -> dict[str, Any]:
            if not client.wait_for_service(timeout_sec=1.5):
                return {"ok": False, "error": f"{self.ns}/{name} service unavailable"}
            fut = client.call_async(Trigger.Request())
            deadline = time.monotonic() + timeout_s
            while not fut.done() and time.monotonic() < deadline:
                time.sleep(0.02)
            if not fut.done():
                return {"ok": False, "error": f"{name} timed out"}
            res = fut.result()
            return {"ok": bool(res.success), "message": res.message}

        def _call_set_bool(self, client: Any, name: str, value: bool) -> dict[str, Any]:
            if not client.wait_for_service(timeout_sec=1.5):
                return {"ok": False, "error": f"{self.ns}/{name} service unavailable"}
            req = SetBool.Request()
            req.data = bool(value)
            fut = client.call_async(req)
            deadline = time.monotonic() + 3.0
            while not fut.done() and time.monotonic() < deadline:
                time.sleep(0.02)
            if not fut.done():
                return {"ok": False, "error": f"{name} timed out"}
            res = fut.result()
            return {"ok": bool(res.success), "message": res.message}

        def trigger_connect(self) -> dict[str, Any]:
            return self._call_trigger(self._connect_client, "connect")

        def trigger_disconnect(self) -> dict[str, Any]:
            self._traj_abort.set()
            with self._lock:
                self._last_cmd.clear()
            return self._call_trigger(self._disconnect_client, "disconnect")

        def trigger_stop_motion(self) -> dict[str, Any]:
            self._traj_abort.set()
            with self._lock:
                self._last_cmd.clear()
            return self._call_trigger(self._stop_client, "stop_motion")

        def trigger_hold(self) -> dict[str, Any]:
            self._traj_abort.set()
            with self._lock:
                self._last_cmd.clear()
            return self._call_trigger(self._hold_client, "hold")

        def trigger_prepare(self) -> dict[str, Any]:
            if not self.allow_command:
                raise PermissionError("Read-only mode")
            self._require_safety_node()
            return self._call_trigger(self._prepare_client, "prepare", timeout_s=8.0)

        def trigger_home_all(self) -> dict[str, Any]:
            if not self.allow_command:
                raise PermissionError("Read-only mode")
            self._require_safety_node()
            self._traj_abort.set()
            with self._lock:
                self._last_cmd.clear()
            return self._call_trigger(self._home_all_client, "home_all", timeout_s=25.0)

        def set_commanding(self, enabled: bool) -> dict[str, Any]:
            if enabled and not self.allow_command:
                raise PermissionError("Read-only mode")
            if enabled:
                self._require_safety_node()
            if not enabled:
                self._traj_abort.set()
                with self._lock:
                    self._last_cmd.clear()
            return self._call_set_bool(self._commanding_client, "set_commanding", enabled)

    return PiperRos2BridgeNode()


def make_handler(node: Any):
    trajectory_running = threading.Lock()

    @contextmanager
    def only_trajectory() -> Iterator[None]:
        if not trajectory_running.acquire(blocking=False):
            raise TrajectoryBusyError("Another trajectory is already running on this bridge.")
        try:
            yield
        finally:
            trajectory_running.release()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            _ = (fmt, args)

        def do_GET(self) -> None:
            if self.path == "/health":
                if node.rs_mgr is not None:
                    c_seen, d_seen = node.rs_mgr.roles_ready()
                else:
                    with node._lock:
                        c_seen = sorted(node.camera_frames.keys())
                        d_seen = sorted(node.depth_frames.keys())
                with node._lock:
                    phase = (node.station_status or {}).get("phase")
                    payload = {
                        "ok": True,
                        "robot_type": "agilex_piper",
                        "read_only": not node.allow_command,
                        "namespace": node.ns,
                        "direct_realsense": node.rs_mgr is not None,
                        "atomic_rgbd": True,
                        "has_status": node.station_status is not None,
                        "station_phase": phase,
                        "arms_seen": sorted(node.joint_states.keys()),
                        "cameras_color_seen": c_seen,
                        "cameras_depth_seen": d_seen,
                        "camera_errors": node.rs_mgr.errors if node.rs_mgr is not None else {},
                    }
                # Outside the lock: station_guard takes it itself.
                payload["station_guard"] = node.station_guard()
                self._send_json(200, payload)
                return

            if self.path == "/state":
                with node._lock:
                    if (
                        "left_follower" not in node.joint_states
                        or "right_follower" not in node.joint_states
                    ):
                        self._send_json(
                            503,
                            {
                                "error": "Waiting for left_follower/right_follower JointState",
                                "arms_seen": sorted(node.joint_states.keys()),
                                "station_status": node.station_status,
                            },
                        )
                        return
                    payload = {
                        "timestamp_s": time.time(),
                        "left_follower": node.joint_states["left_follower"],
                        "right_follower": node.joint_states["right_follower"],
                        "station_status": node.station_status,
                    }
                self._send_json(200, payload)
                return

            if self.path.startswith("/camera/"):
                parts = self.path.split("/")
                if len(parts) == 4:
                    role, kind = parts[2], parts[3]
                    if kind == "rgbd":
                        if node.rs_mgr is not None:
                            frame = node.rs_mgr.get_rgbd_payload(role)
                        else:
                            with node._lock:
                                fc = node.camera_frames.get(role)
                                fd = node.depth_frames.get(role)
                                info = node.camera_infos.get(role)
                            frame = (
                                {
                                    "width": fc["width"],
                                    "height": fc["height"],
                                    "encoding": fc["encoding"],
                                    "jpeg_b64": fc["jpeg_b64"],
                                    "png16_b64": fd["png16_b64"],
                                    "depth_scale_m": fd["depth_scale_m"],
                                    "aligned_to_color": fd["aligned_to_color"],
                                    "received_s": max(fc["received_s"], fd["received_s"]),
                                    "camera_info": info,
                                }
                                if (fc is not None and fd is not None)
                                else None
                            )
                        if frame is None:
                            self._send_json(
                                503, {"error": f"No RGB-D frame received yet for role={role}"}
                            )
                            return
                        self._send_json(200, frame)
                        return
                    if kind == "color":
                        if node.rs_mgr is not None:
                            frame = node.rs_mgr.get_color_payload(role)
                        else:
                            with node._lock:
                                f = node.camera_frames.get(role)
                                info = node.camera_infos.get(role)
                            frame = {**f, "camera_info": info} if f is not None else None
                        if frame is None:
                            self._send_json(
                                503, {"error": f"No color frame received yet for role={role}"}
                            )
                            return
                        self._send_json(200, frame)
                        return
                    if kind == "depth":
                        if node.rs_mgr is not None:
                            frame = node.rs_mgr.get_depth_payload(role)
                        else:
                            with node._lock:
                                frame = node.depth_frames.get(role)
                        if frame is None:
                            self._send_json(
                                503, {"error": f"No depth frame received yet for role={role}"}
                            )
                            return
                        self._send_json(200, frame)
                        return

            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            try:
                if self.path == "/connect":
                    self._send_json(200, node.trigger_connect())
                elif self.path == "/disconnect":
                    self._send_json(200, node.trigger_disconnect())
                elif self.path == "/stop_motion":
                    self._send_json(200, node.trigger_stop_motion())
                elif self.path == "/hold":
                    self._send_json(200, node.trigger_hold())
                elif self.path == "/prepare":
                    self._send_json(200, node.trigger_prepare())
                elif self.path == "/home_all":
                    self._send_json(200, node.trigger_home_all())
                elif self.path == "/set_commanding":
                    self._send_json(200, node.set_commanding(bool(body.get("data", False))))
                elif self.path == "/command":
                    self._send_json(200, node.publish_command(body))
                elif self.path == "/execute_trajectory":
                    # Reply after the slot is free: the next chunk follows the reply at once.
                    with only_trajectory():
                        result = node.execute_trajectory(body)
                    self._send_json(200, result)
                elif self.path == "/execute_bimanual_trajectory":
                    with only_trajectory():
                        result = node.execute_bimanual_trajectory(body)
                    self._send_json(200, result)
                else:
                    self._send_json(404, {"error": f"Unknown path: {self.path}"})
            except PermissionError as exc:
                self._send_json(403, {"error": str(exc)})
            except TrajectoryBusyError as exc:
                self._send_json(409, {"error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Config-driven ROS 2 HTTP bridge for AgileX Piper dual-arm stations"
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional site config YAML (see src/r2s2r/code_policy/assets/piper/config.example.yaml)",
    )
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--namespace", default=None)
    parser.add_argument("--max-gripper-m", type=float, default=None)
    parser.add_argument(
        "--allow-command", action="store_true", help="Enable motion endpoints (default: read-only)"
    )
    parser.add_argument(
        "--direct-realsense",
        action="store_true",
        help="Read D435 cameras directly with color-aligned depth",
    )
    args = parser.parse_args()

    cfg = load_bridge_config(args.config)
    b_cfg = cfg.get("bridge", {})
    c_cfg = cfg.get("cameras", {})

    host = str(args.host or b_cfg.get("host") or DEFAULT_HOST)
    port = int(args.port or b_cfg.get("port") or DEFAULT_PORT)
    namespace = str(args.namespace or b_cfg.get("ros_namespace") or DEFAULT_NAMESPACE)
    max_gripper_m = float(
        args.max_gripper_m or b_cfg.get("max_command_gripper_m") or DEFAULT_MAX_GRIPPER_M
    )

    rs_mgr = None
    if args.direct_realsense:
        rs_mgr = DirectRealSenseManager(
            c_cfg.get("serials") or {},
            width=int(c_cfg.get("width", 640)),
            height=int(c_cfg.get("height", 480)),
            fps=int(c_cfg.get("fps", 30)),
            exposure=c_cfg.get("anti_flicker_exposure_us_100", 200),
            gain=c_cfg.get("gain", 64),
        )
        rs_mgr.start()

    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = _create_ros2_bridge_node(
        namespace=namespace,
        allow_command=args.allow_command,
        rs_mgr=rs_mgr,
        max_gripper_m=max_gripper_m,
    )
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()

    mode_str = "COMMAND ENABLED" if args.allow_command else "READ-ONLY"
    cam_str = "direct-realsense(color-aligned)" if args.direct_realsense else "ros2-topics"
    print(
        f"[piper_ros2_bridge] Listening on http://{host}:{port} ({mode_str}, {cam_str}, ns={namespace})",
        flush=True,
    )
    server = ThreadingHTTPServer((host, port), make_handler(node))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        executor.shutdown()
        spin.join(timeout=2.0)
        if rs_mgr is not None:
            rs_mgr.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
