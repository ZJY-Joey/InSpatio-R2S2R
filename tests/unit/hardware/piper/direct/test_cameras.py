"""The camera process without cameras: cold-start warm-up, and which frames a capture keeps
and writes."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from r2s2r.hardware.piper.direct import cameras

pytestmark = pytest.mark.fast


def request(tmp_path, samples=2):
    return {"type": "capture", "folder": str(tmp_path), "label": "007-L-V03", "samples": samples}


def test_frames_after_the_skip_are_kept_and_written_as_named_files(tmp_path):
    capture = cameras._Capture(request(tmp_path), now=100.0)
    for role in cameras.ROLES:
        capture.offer(role, f"{role}-early", 100.0 + cameras.CAPTURE_SKIP_S / 2)  # dropped
    assert not capture.complete()
    for k in range(3):
        for role in cameras.ROLES:
            capture.offer(role, f"{role}-{k}", 100.2 + k / 30)
    assert capture.complete()
    written = {}

    def imwrite(path, image):
        written[path] = image
        return True

    reply = capture.finish(imwrite)
    assert reply["type"] == "captured" and reply["label"] == "007-L-V03" and "error" not in reply
    assert [(f["camera"], f["sample"]) for f in reply["frames"]] == [
        (role, k) for role in cameras.ROLES for k in range(2)
    ]
    assert written[str(tmp_path / "007-L-V03/front-00-rgb.png")] == "front-0"
    assert written[str(tmp_path / "007-L-V03/right-01-rgb.png")] == "right-1"
    assert reply["frames"][0]["t"] == pytest.approx(100.2)


def test_missing_frames_a_failed_write_or_no_opencv_is_an_error_reply(tmp_path):
    capture = cameras._Capture(request(tmp_path), now=0.0)
    capture.offer("front", "f", 0.5)
    assert not capture.expired(1.0) and capture.expired(cameras.CAPTURE_TIMEOUT_S + 0.1)
    assert "front: 1" in capture.finish(lambda path, image: True)["error"].replace("'", "")
    full = cameras._Capture(request(tmp_path, samples=1), now=0.0)
    for role in cameras.ROLES:
        full.offer(role, role, 0.5)
    assert "OpenCV" in full.finish(None)["error"]
    assert "could not write" in full.finish(lambda path, image: False)["error"]


class Clock:
    """A clock whose ``sleep`` advances it: the camera loop runs at once and repeatably."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += max(0.0, dt)


def fake_realsense(clock: Clock, fps: float = 30.0):
    """pyrealsense2 with colour streams that deliver a frame every 1/fps on ``clock``; frame n of
    a stream is an image filled with the value n."""
    import numpy as np

    class Pipeline:
        def __init__(self):
            self.n, self.t0 = 0, None

        def start(self, cfg):
            self.t0 = clock()
            intrinsics = SimpleNamespace(
                width=6, height=4, fx=5.0, fy=5.0, ppx=3.0, ppy=2.0, coeffs=[0.0] * 5, model="m"
            )
            stream = SimpleNamespace(get_intrinsics=lambda: intrinsics, fps=lambda: fps)
            stream.as_video_stream_profile = lambda: stream
            return SimpleNamespace(get_stream=lambda kind: stream)

        def poll_for_frames(self):
            if clock() < self.t0 + (self.n + 1) / fps:
                return None
            self.n += 1
            image = np.full((4, 6, 3), self.n, np.uint8)
            color = SimpleNamespace(get_data=lambda: image)
            return SimpleNamespace(get_color_frame=lambda: color)

        def stop(self):
            pass

    module = types.ModuleType("pyrealsense2")
    module.pipeline = Pipeline
    module.config = lambda: SimpleNamespace(
        enable_device=lambda serial: None, enable_stream=lambda *args: None
    )
    module.stream = SimpleNamespace(color="color")
    module.format = SimpleNamespace(bgr8="bgr8")
    return module


class Conn:
    """The parent's end of the pipe: asks for one capture once the cameras are ready, then
    closes them."""

    def __init__(self, clock: Clock, folder):
        self.clock, self.folder = clock, folder
        self.sent: list[tuple[float, dict]] = []
        self.inbox: list[dict] = []

    def send(self, msg):
        self.sent.append((self.clock(), msg))
        if msg["type"] == "ready":
            self.inbox.append(request(self.folder))
        elif msg["type"] == "captured":
            self.inbox.append({"type": "close"})

    def poll(self, timeout=0.0):
        return bool(self.inbox)

    def recv(self):
        return self.inbox.pop(0)


def test_cold_start_frames_are_dropped_before_the_cameras_report_ready(tmp_path, monkeypatch):
    import cv2

    clock = Clock()
    fake_time = SimpleNamespace(
        time=clock, monotonic=clock, sleep=clock.sleep, strftime=lambda f: ""
    )
    monkeypatch.setattr(cameras, "time", fake_time)
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_realsense(clock))
    conn = Conn(clock, tmp_path)
    start = clock()
    cameras._worker(conn, dict.fromkeys(cameras.ROLES, "serial"), (6, 4), 30)
    kinds = [msg["type"] for _, msg in conn.sent]
    assert kinds == ["ready", "captured", "closed"], conn.sent
    ready_at, ready = conn.sent[0]
    assert ready_at - start >= cameras.WARMUP_S
    dropped = ready["warmup"]["frames_dropped"]
    assert min(dropped.values()) >= cameras.WARMUP_FRAMES  # about 1 s at 30 fps
    captured = conn.sent[1][1]
    assert "error" not in captured, captured
    for frame in captured["frames"]:
        image = cv2.imread(str(tmp_path / frame["rgb"]))
        assert int(image[0, 0, 0]) > dropped[frame["camera"]]  # never a warm-up frame


def test_warmup_needs_both_the_time_and_the_frames_of_every_camera():
    warmup = cameras._Warmup(now=0.0)
    for _ in range(cameras.WARMUP_FRAMES):
        for role in cameras.ROLES:
            warmup.drop(role)
    assert not warmup.warm(cameras.WARMUP_S - 0.01)  # enough frames, too early
    late = cameras._Warmup(now=0.0)
    for role in ("front", "left"):
        for _ in range(cameras.WARMUP_FRAMES):
            late.drop(role)
    assert not late.warm(cameras.WARMUP_S + 1.0)  # one camera still short of frames
    assert warmup.warm(cameras.WARMUP_S) and not warmup.expired(cameras.WARMUP_TIMEOUT_S)
    assert late.expired(cameras.WARMUP_TIMEOUT_S + 0.1)
