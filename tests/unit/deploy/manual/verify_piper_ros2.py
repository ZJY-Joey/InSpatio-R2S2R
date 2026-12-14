"""Real Jazzy services + spawned wire simulator; no CAN or camera device access.

Run from repo root after sourcing Jazzy, using the Python 3.12 adapter environment:
  python tests/unit/deploy/manual/verify_piper_ros2.py
The child and verifier use localhost-only DDS domain 198 and a unique namespace.
"""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["ROS_DOMAIN_ID"] = "198"
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import rclpy
import yaml
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from r2s2r.hardware.piper.ros2.config import load_settings


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="inspatio-piper-ros2-") as scratch:
        base = Path(scratch)
        settings = dataclasses.replace(
            load_settings(ROOT / "src/r2s2r/hardware/piper/ros2/four_arm.yaml"),
            namespace=f"/inspatio_preflight/piper_{os.getpid()}",
        )
        config_path = base / "sim.yaml"
        config_path.write_text(yaml.safe_dump(dataclasses.asdict(settings)))
        os.environ["ROS_LOG_DIR"] = str(base / "ros_logs")
        with (base / "node.log").open("w+") as log:
            process = subprocess.Popen(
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
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            rclpy.init()
            node = rclpy.create_node("inspatio_piper_service_verifier")
            received = {"status": None, "states": {}, "targets": {}}
            target_counts = {"left": 0, "right": 0}
            qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
            status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

            def status_callback(message):
                received["status"] = json.loads(message.data)

            subscriptions = [
                node.create_subscription(
                    String, settings.namespace + "/status", status_callback, status_qos
                )
            ]
            for side in ("left", "right"):

                def state_callback(message, side=side):
                    received["states"][side] = message

                def target_callback(message, side=side):
                    received["targets"][side] = message
                    target_counts[side] += 1

                subscriptions += [
                    node.create_subscription(
                        JointState,
                        settings.namespace + f"/{side}_follower/state",
                        state_callback,
                        qos,
                    )
                ]
                subscriptions += [
                    node.create_subscription(
                        JointState,
                        settings.namespace + f"/{side}_follower/forwarded_target",
                        target_callback,
                        qos,
                    )
                ]

            def wait_for(predicate, seconds=8):
                deadline = time.monotonic() + seconds
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise AssertionError(f"sim node exited {process.returncode}")
                    rclpy.spin_once(node, timeout_sec=0.02)
                    if predicate():
                        return
                raise AssertionError(f"condition timed out; last status={received['status']}")

            def call(name, value=None, *, success=True):
                service_type = Trigger if value is None else SetBool
                client = node.create_client(service_type, settings.namespace + "/" + name)
                try:
                    assert client.wait_for_service(timeout_sec=8), name
                    request = service_type.Request()
                    if value is not None:
                        request.data = value
                    future = client.call_async(request)
                    wait_for(future.done, seconds=12)
                    result = future.result()
                    assert result.success == success, (name, result.message)
                    return result
                finally:
                    node.destroy_client(client)

            def phase_is(phase):
                return received["status"] is not None and received["status"]["phase"] == phase

            try:
                wait_for(lambda: phase_is("disconnected"))
                assert not received["states"] and not received["targets"]
                call("set_following", True, success=False)
                call("connect")
                wait_for(lambda: len(received["states"]) == 2)
                assert not received["targets"]
                call("prepare")
                wait_for(lambda: phase_is("ready"))
                call("set_following", True)
                wait_for(lambda: phase_is("following") and min(target_counts.values()) >= 10)
                first_session = received["status"]["session"]
                for side in ("left", "right"):
                    for kind in ("states", "targets"):
                        msg = received[kind][side]
                        assert len(msg.position) == 7 and abs(msg.position[6] - 0.02) < 1e-9
                        assert msg.header.stamp.sec > 0
                    assert received["status"]["targets"][side]["sequence"] > 4
                stop_result = call("set_following", False)
                assert json.loads(stop_result.message)["hold"]["state"] == "requested"
                wait_for(lambda: phase_is("connected"))
                wait_for(lambda: received["status"]["hold"]["state"] == "feedback_stable")
                for role in ("left_follower", "right_follower"):
                    assert set(
                        received["status"]["feedback_status"][role]["motor_codes"].values()
                    ) == {64}
                assert not received["status"]["session"]
                assert not any(received["status"]["targets"].values())
                # Drain in-flight DDS delivery, then verify publication has stopped.
                deadline = time.monotonic() + 0.2
                while time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=0.02)
                counts_after_stop = dict(target_counts)
                deadline = time.monotonic() + 0.3
                while time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=0.02)
                assert target_counts == counts_after_stop
                call("set_following", True, success=False)
                call("prepare")
                wait_for(lambda: phase_is("ready"))
                call("set_following", True)
                wait_for(
                    lambda: phase_is("following") and received["status"]["session"] != first_session
                )
                call("stop")
                wait_for(lambda: received["status"]["hold"]["state"] == "feedback_stable")
                target_counts_at_home_start = dict(target_counts)
                before_home = json.loads(call("check_home").message)["home_check"]
                assert before_home["left_follower"] in (
                    "joint_outside_home_tolerance",
                    "gripper_outside_home_tolerance",
                ), before_home
                assert json.loads(call("home_all").message)["phase"] == "homing"
                wait_for(
                    lambda: (
                        phase_is("connected")
                        and received["status"]["reason"]
                        == "home confirmed for all four simulated arms; following is off"
                    )
                )
                assert target_counts == target_counts_at_home_start
                assert not received["status"]["session"]
                wait_for(
                    lambda: all(
                        abs(msg.position[6] - 0.07) < 1e-9 for msg in received["states"].values()
                    )
                )
                assert json.loads(call("check_home").message)["home_check"] == dict.fromkeys(
                    settings.adapters, "at_home"
                )
                call("disconnect")
                wait_for(lambda: phase_is("disconnected"))
                print(
                    json.dumps(
                        dict(
                            result="PASS",
                            backend="sim",
                            domain=198,
                            checks=[
                                "disconnected startup",
                                "explicit connect",
                                "fresh prepare gate",
                                "follow start",
                                "7D rad/m state and accepted targets",
                                "stop acknowledgement and no further target publication",
                                "frozen hold confirmed by later enabled stable feedback",
                                "restart requires prepare",
                                "new session",
                                "one-click home confirms fresh feedback without starting follow",
                                "explicit read-only home check for all four roles",
                                "disconnect",
                            ],
                            target_messages=target_counts,
                            hardware_access=False,
                        ),
                        indent=2,
                    )
                )
            finally:
                node.destroy_node()
                rclpy.try_shutdown()
                process.send_signal(signal.SIGINT) if process.poll() is None else None
                try:
                    process.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
                if process.returncode not in (0, -signal.SIGINT):
                    log.seek(0)
                    print(log.read(), file=sys.stderr)


if __name__ == "__main__":
    main()
