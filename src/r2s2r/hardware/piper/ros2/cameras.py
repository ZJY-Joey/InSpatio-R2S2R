# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Publish native D435 RGB-D streams and log source frame provenance."""

import argparse
import json
import math
import signal
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import yaml

ROLES = ("front", "left_wrist", "right_wrist")
DEFAULT_BINDINGS = Path(__file__).with_name("camera_bindings.yaml")
PLACEHOLDER_PREFIX = "REPLACE_ME_"  # serials of the tracked template (config.PLACEHOLDER_PREFIX)


def default_bindings() -> Path:
    """The station's camera_bindings.local.yaml when it exists; the tracked template otherwise."""
    local = DEFAULT_BINDINGS.with_name("camera_bindings.local.yaml")
    return local if local.is_file() else DEFAULT_BINDINGS


def apply_color_controls(
    sensor, controls: dict, options, fps: int, flicker_hz: float | None = None
) -> dict:
    """Set fixed RGB sensor options in file order and return the values read back.

    ``controls`` maps pyrealsense2 option names to numbers. Auto modes must be
    turned off before their manual value, so list them first. Nothing is clamped:
    an unsupported option, an out-of-range value or a failed read-back raises.

    ``flicker_hz`` is the brightness ripple of the room lighting (twice the mains
    frequency). A fixed exposure must span whole ripple periods, or the image
    brightness beats against the frame rate.
    """
    if not isinstance(controls, dict) or not controls:
        raise ValueError("color_controls must list at least one option; delete the key for auto")
    applied = {}
    for name, value in controls.items():
        option = getattr(options, name, None)
        if option is None or not sensor.supports(option):
            raise ValueError(f"color_controls.{name}: not supported by this sensor")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"color_controls.{name}: must be a number")
        limits = sensor.get_option_range(option)
        if not limits.min <= value <= limits.max:
            raise ValueError(f"color_controls.{name}: {value} outside {limits.min}..{limits.max}")
        # RealSense RGB exposure is in units of 100 microseconds.
        if name == "exposure" and value * 1e-4 >= 1 / fps:
            raise ValueError(
                f"color_controls.exposure: {value * 0.1:.1f} ms does not fit a {fps} Hz frame"
            )
        if name == "exposure" and flicker_hz:
            periods = value * 1e-4 * flicker_hz
            if periods < 1 or abs(periods - round(periods)) > 1e-6:
                raise ValueError(
                    f"color_controls.exposure: {value * 0.1:.1f} ms is not a whole multiple of "
                    f"the {1000 / flicker_hz:.1f} ms lighting period ({flicker_hz:g} Hz flicker)"
                )
        sensor.set_option(option, float(value))
        applied[name] = sensor.get_option(option)
        if abs(applied[name] - value) > max(limits.step, 1e-6):
            raise RuntimeError(
                f"color_controls.{name}: wrote {value}, sensor reports {applied[name]}"
            )
    return applied


def optics(info, profile, rs):
    intr = profile.as_video_stream_profile().get_intrinsics()
    info.width, info.height = intr.width, intr.height
    info.k = [intr.fx, 0.0, intr.ppx, 0.0, intr.fy, intr.ppy, 0.0, 0.0, 1.0]
    info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.p = [intr.fx, 0.0, intr.ppx, 0.0, 0.0, intr.fy, intr.ppy, 0.0, 0.0, 0.0, 1.0, 0.0]
    if intr.model in (rs.distortion.brown_conrady, rs.distortion.none):
        info.distortion_model = "plumb_bob"
        info.d = list(intr.coeffs)
    return info


def main():
    import pyrealsense2 as rs
    import rclpy
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bindings", type=Path, default=default_bindings())
    parser.add_argument("--seconds", type=float, help="omit to run until interrupted")
    args = parser.parse_args()
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be positive and finite")
    bindings = yaml.safe_load(args.bindings.read_text())
    if bindings.get("schema_version") != 1 or set(bindings["cameras"]) != set(ROLES):
        parser.error("bindings must define front, left_wrist and right_wrist")
    serials = [bindings["cameras"][role]["serial"] for role in ROLES]
    if (
        any(not isinstance(serial, str) or not serial for serial in serials)
        or len(set(serials)) != 3
    ):
        parser.error("cameras must use distinct nonempty serial strings")
    if any(serial.startswith(PLACEHOLDER_PREFIX) for serial in serials):
        parser.error(f"{args.bindings}: placeholder serials; use camera_bindings.local.yaml")
    stream = bindings["requested_streams"]
    w, h, fps = [stream[key] for key in ("width", "height", "fps")]
    if (
        any(type(value) is not int or value <= 0 for value in (w, h, fps))
        or (stream["color_format"], stream["depth_format"]) != ("bgr8", "z16")
        or stream["align_depth_to_color"] is not False
    ):
        parser.error("required an unaligned bgr8/z16 profile with positive dimensions and fps")
    context = rs.context()
    devices = {d.get_info(rs.camera_info.serial_number): d for d in context.query_devices()}
    if missing := set(serials) - devices.keys():
        parser.error(f"D435 devices missing: {', '.join(sorted(missing))}")
    args.output.mkdir(parents=True, exist_ok=False)
    rclpy.init()
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    node = rclpy.create_node("inspatio_piper_cameras")
    qos = QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=20
    )
    sensors = ExitStack()
    streams = []
    camera_meta, stats = {}, {}
    samples_path = args.output / "published.jsonl"
    try:
        for role, serial in zip(ROLES, serials, strict=True):
            if stop:
                return
            dev = devices[serial]
            if not dev.get_info(rs.camera_info.usb_type_descriptor).startswith("3"):
                raise RuntimeError(f"{role}: USB3 is required")
            scale = dev.first_depth_sensor().get_depth_scale()
            if abs(scale - 0.001) > 1e-7:
                raise RuntimeError(f"{role}: depth unit is {scale}, expected 0.001 m")
            camera_meta[role] = dict(serial=serial, scale_m=scale, streams={})
            for kind, extension, rs_type, fmt, encoding in (
                ("color", "image_raw", rs.stream.color, rs.format.bgr8, "bgr8"),
                ("depth", "image_rect_raw", rs.stream.depth, rs.format.z16, "16UC1"),
            ):
                topic = f"/inspatio/piper/cameras/{role}/{kind}/{extension}"
                match = next(
                    (
                        (sensor, profile)
                        for sensor in dev.query_sensors()
                        for profile in sensor.get_stream_profiles()
                        if profile.stream_type() == rs_type
                        and profile.format() == fmt
                        and profile.fps() == fps
                        and profile.as_video_stream_profile().width() == w
                        and profile.as_video_stream_profile().height() == h
                    ),
                    None,
                )
                if match is None:
                    raise RuntimeError(f"{topic}: exact stream profile not found")
                sensor, profile = match
                if kind == "color" and "color_controls" in bindings:
                    camera_meta[role]["color_controls"] = apply_color_controls(
                        sensor,
                        bindings["color_controls"],
                        rs.option,
                        fps,
                        bindings.get("light_flicker_hz"),
                    )
                    print(f"COLOR {role} {camera_meta[role]['color_controls']}", flush=True)
                opt = rs.option.global_time_enabled
                if not sensor.supports(opt) or not sensor.get_option(opt):
                    raise RuntimeError(f"{topic}: RealSense global timestamps not already enabled")
                sensor.open(profile)
                sensors.callback(sensor.close)
                # Queue in librealsense so device callbacks need no Python interpreter time.
                frames = rs.frame_queue(20, keep_frames=True)
                stats[topic] = Counter()
                sensor.start(frames)
                sensors.callback(sensor.stop)
                stream_info = optics(CameraInfo(), profile, rs)
                pub = node.create_publisher(Image, topic, qos)
                info_pub = node.create_publisher(
                    CameraInfo, topic.rsplit("/", 1)[0] + "/camera_info", qos
                )
                streams.append((topic, frames, pub, info_pub, stream_info, encoding))
                camera_meta[role]["streams"][kind] = dict(
                    K=list(stream_info.k),
                    distortion=list(profile.as_video_stream_profile().get_intrinsics().coeffs),
                    distortion_model=str(profile.as_video_stream_profile().get_intrinsics().model),
                )
            # Wait for both streams of this serial while draining earlier cameras during startup.
            due = time.monotonic() + 15
            seen = set()
            while not stop and time.monotonic() < due and len(seen) < 2:
                for topic, frames, *_ in streams:
                    frame = frames.poll_for_frame()
                    if not frame:
                        continue
                    if (
                        f"/{role}/" in topic
                        and frame.get_frame_timestamp_domain() == rs.timestamp_domain.global_time
                    ):
                        seen.add(topic)
                time.sleep(0.002)
            if len(seen) != 2:
                if stop:
                    return
                raise RuntimeError(f"{role}: RGB-D did not produce valid global-time frames")
            print(f"READY {role} {serial}", flush=True)

        for counter in stats.values():
            counter.clear()
        ready = time.monotonic() + 2
        finish = ready + args.seconds if args.seconds is not None else math.inf
        last_time = {}
        last_info = {}
        last_number = {}
        last_arrival = dict.fromkeys(stats, ready)
        offered_ready = False
        evidence_flush = ready
        with samples_path.open("x", buffering=1 << 18) as evidence:
            while not stop and time.monotonic() < finish:
                more = False
                for topic, frames, pub, info_pub, info, encoding in streams:
                    frame = frames.poll_for_frame()
                    if not frame:
                        continue
                    more = True
                    if time.monotonic() < ready:
                        continue
                    if frame.get_frame_timestamp_domain() != rs.timestamp_domain.global_time:
                        raise RuntimeError(f"{topic}: camera clock domain changed")
                    ns = round(frame.get_timestamp() * 1e6)
                    now = time.time_ns()
                    if abs(now - ns) > 500_000_000 or ns <= last_time.get(topic, 0):
                        # One bad stamp is dropped like a lost frame. A stream that stays
                        # bad stops the publisher through the 1 s check below.
                        stats[topic]["invalid_timestamps"] += 1
                        print(
                            f"WARN {topic}: dropped a frame stamped {ns} "
                            f"(previous {last_time.get(topic, 0)}, clock {now})",
                            flush=True,
                        )
                        continue
                    last_time[topic] = ns
                    last_arrival[topic] = time.monotonic()
                    msg = Image()
                    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 1_000_000_000)
                    msg.header.frame_id = (
                        topic.split("/")[-3] + "_" + topic.split("/")[-2] + "_optical"
                    )
                    msg.width, msg.height, msg.encoding = w, h, encoding
                    msg.step = w * (3 if encoding == "bgr8" else 2)
                    msg.data.frombytes(memoryview(frame.get_data()).cast("B"))
                    if len(msg.data) != msg.step * h:
                        raise RuntimeError(f"{topic}: unexpected image size")
                    pub.publish(msg)
                    meta = rs.frame_metadata_value.frame_counter
                    hardware_count = (
                        frame.get_frame_metadata(meta)
                        if frame.supports_frame_metadata(meta)
                        else None
                    )
                    number = frame.get_frame_number()
                    if topic in last_number:
                        stats[topic]["frame_number_gaps"] += max(0, number - last_number[topic] - 1)
                    last_number[topic] = number
                    print(
                        json.dumps([topic, ns, now, number, hardware_count]),
                        file=evidence,
                    )
                    stats[topic]["published"] += 1
                    if ns - last_info.get(topic, 0) > 1_000_000_000:
                        last_info[topic] = ns
                        info.header = msg.header
                        info_pub.publish(info)
                now = time.monotonic()
                stalled = [topic for topic, last in last_arrival.items() if now - last > 1.0]
                if stalled:
                    raise RuntimeError(f"no fresh frames for 1 s: {', '.join(stalled)}")
                if not offered_ready and len(last_time) == len(streams):
                    offered_ready = True
                    print("READY ALL", flush=True)
                if now >= evidence_flush:
                    evidence.flush()
                    evidence_flush = now + 1.0
                if not more:
                    time.sleep(0.001)
    finally:
        try:
            sensors.close()
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
            (args.output / "camera-summary.json").write_text(
                json.dumps(dict(cameras=camera_meta, counts=stats), indent=2)
            )


if __name__ == "__main__":
    main()
