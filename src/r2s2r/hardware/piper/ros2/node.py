# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""ROS2 services and telemetry facade. Running it leaves devices disconnected."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import Settings, load_settings, prefer_local
from .worker import WorkerClient

DEFAULT_SETTINGS = Path(__file__).with_name("four_arm.yaml")
# A policy command's frame_id carries its sender's monotonic clock (client.py, same host).
MONOTONIC_FRAME = "monotonic_ns="


def command_origin_ns(
    stamp_ns: int, frame_id: str, now_wall_ns: int, now_monotonic_ns: int, max_age_ns: int
) -> int | None:
    """The monotonic time a policy command was sent, or None when it must not move an arm.

    A sender on this host (``client.py``) puts its ``time.monotonic_ns()`` in ``frame_id`` as
    ``monotonic_ns=<int>``; its age is then judged on the monotonic clock alone, so a wall-clock
    step (NTP, an operator setting the time) can neither make a queued command look fresh nor
    stretch its lifetime. A command with only the header stamp (wall clock, other publishers)
    falls back to the wall clock and must be between 0 and ``max_age_ns`` old: a stamp from the
    future, as after a backward clock step, is dropped rather than trusted.
    """
    if frame_id.startswith(MONOTONIC_FRAME):
        try:
            sent_ns = int(frame_id[len(MONOTONIC_FRAME) :])
        except ValueError:
            return None
        return sent_ns if 0 <= now_monotonic_ns - sent_ns <= max_age_ns else None
    if stamp_ns <= 0:
        return None  # Unstamped: its age cannot be checked, so it cannot move an arm.
    age_ns = now_wall_ns - stamp_ns
    if not 0 <= age_ns <= max_age_ns:
        return None
    return now_monotonic_ns - age_ns


def build_node(settings: Settings, backend: str = "sim"):
    # ROS is deliberately lazy: config/state-machine tests run without ROS installed.
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from std_srvs.srv import SetBool, Trigger

    can_hold = backend == "sim" or settings.hardware_hold_enabled
    can_follow = backend == "sim" or (settings.hardware_follow_enabled and can_hold)

    can_home = not settings.followers_only and (backend == "sim" or settings.hardware_home_enabled)
    can_teach = not settings.followers_only  # leader following needs the leader arms

    class PiperNode(Node):
        def __init__(self) -> None:
            super().__init__("inspatio_piper_adapter", namespace=settings.namespace)
            self.worker = WorkerClient(settings, backend)
            self.last_stamp = {}
            self.last_status_at = 0.0
            qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
            status_qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self.state_pubs = {
                role: self.create_publisher(JointState, f"{role}/state", qos)
                for role in settings.adapters
            }
            self.target_pubs = {
                side: self.create_publisher(JointState, f"{side}_follower/forwarded_target", qos)
                for side in ("left", "right")
            }
            self.label_pubs = {
                side: self.create_publisher(JointState, f"{side}_follower/collection_target", qos)
                for side in self.target_pubs
            }
            self.status_pub = self.create_publisher(String, "status", status_qos)
            for command in (
                "connect",
                "prepare",
                "home_all",
                "check_home",
                "stop",
                "hold",
                "stop_motion",
            ):
                self.create_service(Trigger, command, self._trigger(command))
            self.create_service(Trigger, "disconnect", self._disconnect)
            self.create_service(SetBool, "set_following", self._set_following)
            # Policy control: targets arrive on <side>_follower/command once authorized.
            self.create_service(SetBool, "set_commanding", self._set_commanding)
            for side in ("left", "right"):
                self.create_subscription(
                    JointState,
                    f"{side}_follower/command",
                    lambda msg, side=side: self._command(side, msg),
                    qos,
                )
            self.create_timer(1 / settings.publish_hz, self._publish)
            self.get_logger().info(
                f"backend={backend}; disconnected; no automatic enable/role/reset"
            )

        def _trigger(self, command: str):
            def callback(_request, response):
                return self._request(command, response)

            return callback

        def _request(self, command: str, response):
            try:
                if command in {"hold", "stop_motion"} and not can_hold:
                    raise RuntimeError("hardware hold has not been enabled for this adapter")
                if command in {"prepare", "start", "start_command", "stop"} and not can_follow:
                    raise RuntimeError("hardware follow and hold must both be enabled")
                if command == "home_all" and not can_home:
                    raise RuntimeError("hardware four-arm homing is not enabled for this station")
                if command == "start" and not can_teach:
                    raise RuntimeError("followers-only station: no leader arms to follow")
                result = self.worker.request(command)
                response.success = True
                keys = ("phase", "reason", "hold", "home", "home_check")
                response.message = json.dumps({key: result[key] for key in keys if key in result})
            except Exception as exc:
                response.success = False
                response.message = str(exc)
            return response

        def _disconnect(self, _request, response):
            self.worker.close()
            self.last_stamp.clear()
            response.success = True
            response.message = "disconnected; no motor disable/reset command sent"
            return response

        def _set_following(self, request, response):
            return self._request("start" if request.data else "stop", response)

        def _set_commanding(self, request, response):
            return self._request("start_command" if request.data else "stop", response)

        def _command(self, side: str, msg) -> None:
            if len(msg.position) != 7:  # The controller rejects anything else it is given.
                return
            origin_ns = command_origin_ns(
                msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec,
                str(getattr(msg.header, "frame_id", "") or ""),
                time.time_ns(),
                time.monotonic_ns(),
                round(settings.source_max_age_s * 1e9),
            )
            if origin_ns is None:
                return  # Stale, from the future or unstamped: it cannot move an arm.
            self.worker.command(side, [float(v) for v in msg.position], origin_ns)

        def _joint(self, publisher, key: str, sample: dict, snapshot: dict, *, frame=None) -> None:
            source_ns = sample["source_ns"]
            identity = (snapshot.get("session", ""), source_ns)
            if self.last_stamp.get(key) == identity:
                return  # Do not stamp held data with a new "capture" time.
            msg = JointState()
            # Both clocks of one worker sample; without them, both read now (never one each).
            if "wall_ns" in snapshot:
                wall_offset = snapshot["wall_ns"] - snapshot["monotonic_ns"]
            else:
                wall_offset = time.time_ns() - time.monotonic_ns()
            stamp = source_ns + wall_offset
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
            session = snapshot.get("session")
            frame = frame or key
            msg.header.frame_id = f"inspatio_epoch/{session}/{frame}" if session else frame
            msg.name = [f"joint{i}" for i in range(1, 7)] + ["gripper"]
            msg.position = [float(v) for v in sample["qpos"]]
            publisher.publish(msg)
            self.last_stamp[key] = identity

        def _publish(self) -> None:
            snapshot = self.worker.snapshot()
            for role, sample in snapshot["states"].items():
                if sample is not None and role in self.state_pubs:
                    self._joint(self.state_pubs[role], role, sample, snapshot)
            for side, sample in snapshot["targets"].items():
                if sample is not None and snapshot["phase"] == "following":
                    self._joint(self.target_pubs[side], f"{side}_forwarded", sample, snapshot)
                if snapshot["phase"] == "following" and snapshot.get("source") == "leader":
                    label = snapshot.get("teaching_holds", {}).get(side) or sample
                    if label is not None:
                        frame = "label." + label.get("origin", "accepted")
                        self._joint(
                            self.label_pubs[side], f"{side}_label", label, snapshot, frame=frame
                        )
            # Joint topics run at publish_hz; the large JSON report is capped separately.
            if time.monotonic() - self.last_status_at < 1 / settings.status_hz:
                return
            # Full component timestamps accompany the compact JointState topics.
            devices = snapshot.get("devices", {})
            operations = ["connect", "disconnect", "check_home"]
            if can_follow:
                operations.append("prepare")
                if can_teach:
                    operations.append("start")
                operations.extend(("start_command", "stop"))
            if can_home:
                operations.append("home_all")
            if can_hold:
                operations.append("stop_motion")
            report = dict(
                snapshot,
                backend=backend,
                operations=operations,
                command_open_max_m=settings.command_open_max_um / 1e6,
                devices={
                    role: dict(
                        devices.get(role, {}),
                        port=(snapshot.get("ports") or {}).get(role),
                    )
                    for role in settings.adapters
                },
            )
            msg = String()
            msg.data = json.dumps(report, separators=(",", ":"))
            self.status_pub.publish(msg)
            self.last_status_at = time.monotonic()

        def destroy_node(self):
            self.worker.close()
            return super().destroy_node()

    return PiperNode()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # The station's four_arm.local.yaml when it exists; the tracked template otherwise.
    parser.add_argument("--settings", type=Path, default=prefer_local(DEFAULT_SETTINGS))
    parser.add_argument("--backend", choices=("sim", "socketcan"), default="sim")
    parser.add_argument("--allow-hardware-connection", action="store_true")
    args, ros_args = parser.parse_known_args(argv)
    if args.backend == "socketcan" and not args.allow_hardware_connection:
        parser.error(
            "socketcan requires --allow-hardware-connection; devices still wait for connect"
        )
    settings = load_settings(args.settings)
    import rclpy

    rclpy.init(args=ros_args)
    node = None
    try:
        node = build_node(settings, args.backend)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
