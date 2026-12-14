"""Station calibration through the ROS 2 station node, end to end with the `r2s2r piper` commands
an operator runs: plan, home, a probe and a capture tour with ``--live --backend ros2``, against
the node's simulated arms and a camera publisher that renders a synthetic ChArUco board as the
station cameras would see it (the wrist images follow the joint states the node publishes). No
CAN, camera or GPU device is opened.

Two steps, from the repository root, each in its own environment:

1. Capture, in the station's ROS 2 environment after sourcing Jazzy:
     python tests/unit/hardware/piper/ros2/manual/verify_ros2_calibration.py capture OUT
   The node, the cameras and the commands share a localhost-only DDS domain (199) and
   namespaces of their own.
2. Observe and solve, in the calibration environment (OpenCV 4.14 or later: with OpenCV 4.10,
   the corner-accuracy tests of tests/unit/real2sim/calibration fail), on any machine that has
   OUT:
     python tests/unit/hardware/piper/ros2/manual/verify_ros2_calibration.py solve OUT
   The solve must recover the synthetic station within the limits that
   `tests/unit/cli/test_piper.py` sets for the same tour on simulated arms.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "src"))

URDF = ROOT / "tests/fixtures/piper_like_d435.urdf"
STATION = ROOT / "stations/piper_dual/station.json"
BOARD = ROOT / "stations/piper_dual/charuco_a4_7x5_36mm.json"
LOOK_AT = (0.0, 0.32, 0.0)
CAMERA_TOPICS = {"front": "front", "left": "left_wrist", "right": "right_wrist"}
DOMAIN = {"ROS_DOMAIN_ID": "199", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
FRAME_RATE_HZ = 15.0
MIN_OPENCV = (4, 14)


def synthetic_station():
    from r2s2r.real2sim.calibration import charuco, synthetic, tour

    board = charuco.Board.load(BOARD)
    return synthetic.SyntheticStation(tour.Chain.load(URDF), STATION, board, list(LOOK_AT))


def r2s2r(*args, env: dict | None = None) -> dict:
    """One `r2s2r piper` command in a process of its own, as an operator runs it; its report."""
    argv = [sys.executable, "-m", "r2s2r.cli", "piper", *map(str, args)]
    env = env or {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    done = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"piper {args[0]}: exit {done.returncode}\n{done.stderr[-3000:]}")
    return json.loads(done.stdout)


def camera_publisher(namespace: str, prefix: str, stop: threading.Event, errors: list) -> None:
    """Synthetic frames (bgr8) with the synthetic intrinsics at FRAME_RATE_HZ, stamped with this
    host's clock; a wrist image is rendered at the arm's newest published joint state. As the
    station's publisher does for the D435 colour stream, CameraInfo leaves the distortion out."""
    import cv2
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image, JointState

    station = synthetic_station()
    intrinsics = station.intrinsics()
    node = rclpy.create_node("verify_synthetic_cameras")
    reliable = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
    best_effort = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    joints: dict[str, list[float]] = {}
    lock = threading.Lock()

    def on_state(side: str, msg) -> None:
        with lock:
            joints[side] = list(msg.position[:6])

    for side in ("left", "right"):
        node.create_subscription(
            JointState,
            f"{namespace}/{side}_follower/state",
            lambda msg, side=side: on_state(side, msg),
            best_effort,
        )
    pubs = {
        role: (
            node.create_publisher(Image, f"{prefix}/{topic}/color/image_raw", reliable),
            node.create_publisher(CameraInfo, f"{prefix}/{topic}/color/camera_info", reliable),
        )
        for role, topic in CAMERA_TOPICS.items()
    }
    front = cv2.cvtColor(station.render("front"), cv2.COLOR_GRAY2BGR).tobytes()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        while not stop.wait(1 / FRAME_RATE_HZ):
            for role, (image_pub, info_pub) in pubs.items():
                if role == "front":
                    data = front
                else:
                    with lock:
                        q = joints.get(role)
                    if q is None:
                        continue
                    data = cv2.cvtColor(station.render(role, q), cv2.COLOR_GRAY2BGR).tobytes()
                camera = intrinsics[role]
                msg = Image()
                msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(time.time_ns(), 10**9)
                msg.header.frame_id = f"{CAMERA_TOPICS[role]}_color_optical"
                msg.width, msg.height, msg.encoding = camera["width"], camera["height"], "bgr8"
                msg.step, msg.data = camera["width"] * 3, data
                image_pub.publish(msg)
                info = CameraInfo()
                info.header = msg.header
                info.width, info.height = camera["width"], camera["height"]
                info.k = [float(x) for row in camera["K"] for x in row]
                info_pub.publish(info)
    except Exception as error:  # reported by the caller; the run then fails its checks
        errors.append(repr(error))
    finally:
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()


def node_status(namespace: str) -> dict | None:
    from r2s2r.hardware.piper.ros2.client import RosLink

    link = RosLink(namespace, node_name="verify_calibration_status")
    try:
        link.start()
        end = time.monotonic() + 5.0
        status, _ = link.status()
        while status is None and time.monotonic() < end:
            time.sleep(0.05)
            status, _ = link.status()
        return status
    finally:
        link.close()


def capture(out: Path) -> dict:
    import rclpy
    import yaml

    from r2s2r.hardware.piper.ros2.config import load_settings

    out.mkdir(parents=True)  # a new directory
    namespace = f"/r2s2r_calibration_check/piper_{os.getpid()}"
    prefix = f"/r2s2r_calibration_check/cameras_{os.getpid()}"
    defaults = load_settings(ROOT / "src/r2s2r/hardware/piper/ros2/four_arm.yaml")
    settings = dataclasses.replace(defaults, namespace=namespace)
    (out / "sim.yaml").write_text(yaml.safe_dump(dataclasses.asdict(settings)))
    os.environ.update(DOMAIN)
    env = {
        **os.environ,
        "ROS_LOG_DIR": str(out / "ros_logs"),
        "PYTHONPATH": f"{ROOT / 'src'}:{os.environ.get('PYTHONPATH', '')}",
    }
    log = (out / "node.log").open("w")
    sim = ("--backend", "sim", "--settings", str(out / "sim.yaml"))
    node = subprocess.Popen(
        [sys.executable, "-m", "r2s2r.hardware.piper.ros2.node", *sim],
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    rclpy.init()
    stop, errors = threading.Event(), []
    cameras = threading.Thread(
        target=camera_publisher, args=(namespace, prefix, stop, errors), daemon=True
    )
    cameras.start()
    plan = out / "plan.json"
    live = ("--live", "--backend", "ros2", "--ros-namespace", namespace)
    result: dict = {"namespace": namespace, "camera_prefix": prefix}
    try:
        tour = ("--views", 8, "--holdout", 2, "--look-at", *LOOK_AT, "--out", plan)
        result["plan"] = r2s2r("plan", "--urdf", URDF, "--station", STATION, *tour, env=env)
        result["home"] = r2s2r("home", *live, "--plan", plan, "--out", out / "home", env=env)
        assert result["home"]["result"] == "completed", result["home"]
        probe = ("--arms", "left", "--probe", "--out", out / "probe-left")
        result["probe"] = r2s2r("run", "--plan", plan, *live, *probe, env=env)
        assert result["probe"]["result"] == "completed", result["probe"]
        recording = ("--camera-prefix", prefix, "--capture-dir", out / "recording")
        recording += ("--board", BOARD, "--frames", 2, "--out", out / "run")
        result["run"] = r2s2r("run", "--plan", plan, *live, *recording, env=env)
        assert result["run"]["result"] == "completed", result["run"]
        status = node_status(namespace) or {}
        result["node_after"] = {key: status.get(key) for key in ("phase", "source", "session")}
    finally:
        stop.set()
        cameras.join(timeout=3.0)
        rclpy.try_shutdown()
        node.terminate()
        try:
            node.wait(timeout=10)
        except subprocess.TimeoutExpired:
            node.kill()
        log.close()
    result["camera_errors"] = errors
    by_arm = {arm: {"fit": 6, "holdout": 2} for arm in ("left", "right")}
    assert result["run"]["capture"]["by_arm"] == by_arm, result["run"]["capture"]
    assert result["run"]["capture"]["skipped"] == [], result["run"]["capture"]
    run_log = json.loads((out / "run/session.json").read_text())
    assert run_log["board_precheck"]["detected"], run_log["board_precheck"]
    assert run_log["captures"]["taken"] == 16 and run_log["captures"]["skipped"] == 0
    session = json.loads((out / "recording/session.json").read_text())
    assert session["spec"] == "r2s2r.piper_calibration_capture/v0" and session["mode"] == "live"
    assert session["capture_backend"] == "ros2", session
    assert session["distortion_assumed_zero"] == ["front", "left", "right"], session
    assert all(c["D"] == [0.0] * 5 for c in session["cameras"].values())
    assert result["node_after"]["phase"] == "connected", result["node_after"]
    assert not result["node_after"]["session"], result["node_after"]
    assert not errors, errors
    result["captures"] = run_log["captures"]
    result["result"] = "PASS"
    return result


def solve(out: Path) -> dict:
    import cv2
    import numpy as np

    from r2s2r.real2sim.calibration import extrinsics as ex

    version = tuple(int(x) for x in cv2.__version__.split(".")[:2])
    if version < MIN_OPENCV:
        raise SystemExit(f"observe and solve need OpenCV >= 4.14, not {cv2.__version__}")
    observations = out / "observations.json"
    result: dict = {"opencv": cv2.__version__}
    result["observe"] = r2s2r(
        "observe", "--recordings", out / "recording", "--board", BOARD, "--out", observations
    )
    files = ("--urdf", URDF, "--station", STATION)
    solved = r2s2r(
        "solve", "--observations", observations, *files, "--no-overlays", "--out", out / "solved"
    )
    result["rms_px"] = solved["rms_px"]["rigid"]
    result["wrist_holdout_mm"] = solved["wrist_holdout_mm"]["rigid"]
    assert result["observe"]["skipped"] == 0, result["observe"]
    assert result["observe"]["by_camera"]["front"] == {"fit": 12, "holdout": 4}
    for camera, rms in result["rms_px"].items():
        assert rms["fit"] < 0.5 and rms["holdout"] < 0.5, (camera, rms)
    assert solved["physical_within_review_limits"] == {"rigid": True}, solved
    for arm, shift in result["wrist_holdout_mm"].items():
        assert shift["views"] == 2 and shift["max_mm"] < 1.0, (arm, shift)
    calibration = json.loads((out / "solved/calibration.json").read_text())
    truth = synthetic_station().truth()
    errors: dict = {}
    for arm in ("left", "right"):
        base = np.array(calibration["arms"][arm]["T_world_base"]["matrix"])
        hand_eye = np.array(calibration["cameras"][arm]["T_link6_camera"]["matrix"])
        errors[f"{arm}_base_mm"] = 1e3 * np.abs(base[:3, 3] - truth["T_world_base"][arm][:3, 3])
        errors[f"{arm}_hand_eye_mm"] = 1e3 * np.abs(
            hand_eye[:3, 3] - truth["T_wrist_camera"][:3, 3]
        )
    front = ex.inverse(truth["T_world_front"]) @ np.array(
        calibration["cameras"]["front"]["T_world_camera"]["matrix"]
    )
    result["error"] = {key: round(float(value.max()), 3) for key, value in errors.items()}
    result["error"]["front_mm"] = round(1e3 * float(np.linalg.norm(front[:3, 3])), 3)
    result["error"]["front_deg"] = round(float(ex.angle_deg(front[:3, :3])), 4)
    for key, value in result["error"].items():
        if key.endswith("_mm") and not key.startswith("front"):
            assert value < 2.0, (key, value)
    assert result["error"]["front_mm"] < 6.0 and result["error"]["front_deg"] < 0.5, result
    result["result"] = "PASS"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("capture", "solve"))
    parser.add_argument("out", type=Path, help="capture: a new directory; solve: that directory")
    args = parser.parse_args()
    result = capture(args.out) if args.step == "capture" else solve(args.out)
    print(json.dumps(result, indent=1, default=str))


if __name__ == "__main__":
    main()
