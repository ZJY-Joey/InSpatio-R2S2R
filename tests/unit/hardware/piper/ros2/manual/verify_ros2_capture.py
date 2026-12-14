"""Calibration capture through the real station node (simulated arms) and a stand-in camera
publisher, end to end over ROS 2 Jazzy; no CAN, camera or GPU device is opened.

Run from the repository root after sourcing Jazzy, with the Python 3.12 station environment:
  python tests/unit/hardware/piper/ros2/manual/verify_ros2_capture.py
The node, the cameras and the client share a localhost-only DDS domain (199) and namespaces of
their own. The left arm drives a short tour with one capture stop through
`r2s2r.real2sim.capture.js_motion`, exactly as `r2s2r piper run --live --backend ros2` does.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ["ROS_DOMAIN_ID"] = "199"
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "src"))

import rclpy  # noqa: E402
import yaml  # noqa: E402

from r2s2r.hardware.piper.ros2.client import (  # noqa: E402
    SIDES,
    PiperRosArm,
    PiperRosCameras,
    RosLink,
)
from r2s2r.hardware.piper.ros2.config import load_settings  # noqa: E402
from r2s2r.real2sim.capture import js_motion  # noqa: E402
from r2s2r.real2sim.capture.capture import CaptureSession  # noqa: E402

CAMERA_ROLES = ("front", "left_wrist", "right_wrist")


def camera_publisher(prefix: str, stop: threading.Event) -> None:
    """Synthetic bgr8 frames and CameraInfo at 30 Hz, stamped with this host's clock."""
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image

    node = rclpy.create_node("verify_stand_in_cameras")
    qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
    pubs = {
        role: (
            node.create_publisher(Image, f"{prefix}/{role}/color/image_raw", qos),
            node.create_publisher(CameraInfo, f"{prefix}/{role}/color/camera_info", qos),
        )
        for role in CAMERA_ROLES
    }
    w, h = 640, 480
    frame = bytes((x * 7) % 256 for x in range(w * h * 3))
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    while not stop.wait(1 / 30):
        now = time.time_ns()
        for role, (image_pub, info_pub) in pubs.items():
            msg = Image()
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(now, 1_000_000_000)
            msg.header.frame_id = f"{role}_color_optical"
            msg.width, msg.height, msg.encoding, msg.step = w, h, "bgr8", w * 3
            msg.data = frame
            image_pub.publish(msg)
            info = CameraInfo()
            info.header = msg.header
            info.width, info.height = w, h
            info.k = [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0]
            # The station's publisher leaves the model out for the D435 colour model; so does
            # one stand-in camera here, to exercise that path.
            if role != "right_wrist":
                info.distortion_model, info.d = "plumb_bob", [0.0] * 5
            info_pub.publish(info)
    executor.shutdown(timeout_sec=1.0)
    node.destroy_node()


def main() -> None:
    keep = os.environ.get("R2S2R_VERIFY_KEEP")  # a directory to keep the run and recording in
    with tempfile.TemporaryDirectory(prefix="r2s2r-ros2-capture-") as scratch:
        base = Path(keep) if keep else Path(scratch)
        base.mkdir(parents=True, exist_ok=True)
        namespace = f"/r2s2r_capture_check/piper_{os.getpid()}"
        prefix = f"/r2s2r_capture_check/cameras_{os.getpid()}"
        settings = dataclasses.replace(
            load_settings(ROOT / "src/r2s2r/hardware/piper/ros2/four_arm.yaml"), namespace=namespace
        )
        config_path = base / "sim.yaml"
        config_path.write_text(yaml.safe_dump(dataclasses.asdict(settings)))
        os.environ["ROS_LOG_DIR"] = str(base / "ros_logs")
        log_file = (base / "node.log").open("w+")
        node = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "r2s2r.hardware.piper.ros2.node",
                "--backend",
                "sim",
                "--settings",
                str(config_path),
            ],
            cwd=ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{os.environ.get('PYTHONPATH', '')}"},
        )
        rclpy.init()
        stop = threading.Event()
        cameras_thread = threading.Thread(target=camera_publisher, args=(prefix, stop), daemon=True)
        cameras_thread.start()
        link = RosLink(namespace, node_name="verify_capture_client")
        arms, cameras, result = {}, None, {}
        try:
            arms = {side: PiperRosArm(link, side) for side in SIDES}
            result["arms_info"] = {side: arm.connect() for side, arm in arms.items()}
            result["not_ready"] = [r for arm in arms.values() for r in arm.motion_ready()]
            assert not result["not_ready"], result["not_ready"]
            cameras = PiperRosCameras(link, prefix=prefix)
            result["intrinsics"] = cameras.start()
            capture = CaptureSession(base / "recording", cameras, samples=2)
            start = list(arms["left"].read().q)
            view = list(start)
            view[0] += math.radians(4.0)
            route = [
                {"q_rad": view, "kind": "view", "stop": True, "id": "L-V01", "capture": "fit"},
                {"q_rad": list(start), "kind": "home", "stop": True},
            ]
            log = js_motion.RunLog(base / "run")
            summary = js_motion.Executor(arms, js_motion.MotionConfig(), log, capture=capture).run(
                None, ["left"], routes={"left": (start, route)}
            )
            log.close(summary)
            result["run"] = {
                k: summary.get(k)
                for k in ("result", "reason", "ticks", "targets", "late_ticks", "worst_gap_s")
            }
            result["peak_deg"] = summary.get("peak_deg")
            result["capture"] = capture.summary()
            assert summary["result"] == "completed", summary["reason"]
            assert result["capture"]["captures"] == 1, result["capture"]
            frames = sorted(p.name for p in (base / "recording/frames").rglob("*.png"))
            assert len(frames) == 6, frames
            session = json.loads((base / "recording/session.json").read_text())
            assert session["cameras"]["right"]["D"] == [0.0] * 5
            assert session["cameras"]["right"]["distortion"].startswith("not in CameraInfo")
            after = arms["left"].read().q
            result["home_error_deg"] = round(
                max(math.degrees(abs(a - b)) for a, b in zip(after, start, strict=True)), 4
            )
        finally:
            if cameras is not None:
                cameras.close()
            for arm in arms.values():
                arm.close()
            time.sleep(0.5)
            status, _ = link.status()
            result["phase_after_close"] = None if status is None else status.get("phase")
            result["session_after_close"] = None if status is None else status.get("session")
            link.close()
            stop.set()
            cameras_thread.join(timeout=3.0)
            rclpy.try_shutdown()
            node.terminate()
            try:
                node.wait(timeout=10)
            except subprocess.TimeoutExpired:
                node.kill()
            log_file.close()
        assert result["phase_after_close"] == "connected", result
        assert not result["session_after_close"], result
        print(json.dumps({"result": "PASS", **result}, indent=1, default=str))


if __name__ == "__main__":
    main()
