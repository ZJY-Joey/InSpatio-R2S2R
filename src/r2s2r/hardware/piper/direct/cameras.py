"""The station's three RealSense D435 colour streams (front and both wrists), in a child process.

pyrealsense2, NumPy and OpenCV are imported lazily, in the child only. Only colour streams are
opened (640x480 at 30 fps). Auto exposure needs about a second after a cold start, so the child
drops every frame until the streams have run ``WARMUP_S`` and each camera has delivered
``WARMUP_FRAMES`` frames; only then does ``start`` return, with each camera's factory intrinsics
as the device reports them (K and distortion coefficients; nothing here estimates them). While a viewer command
is given (``show``), the child sends the three views side by side as JPEG frames (MJPEG) to that
command's standard input about ten times a second; a slow viewer only loses frames, never slows
the cameras. Camera serial numbers come from the station's local bindings and are never logged.

Captures (``request`` and ``poll``: the ``FrameSource`` of `r2s2r.real2sim.capture.capture`): the
child keeps the next ``samples`` frames of every camera that arrive ``CAPTURE_SKIP_S`` or later
after the request, writes them as PNG files and then replies; the caller never waits.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import queue
import subprocess
import threading
import time
from pathlib import Path

ROLES = ("front", "left", "right")
WARMUP_S = 1.0  # frames from the first second after the streams start are dropped,
WARMUP_FRAMES = 30  # and from each camera at least this many (30 fps: one second)
WARMUP_TIMEOUT_S = 10.0
VIEW_PERIOD_S = 0.1
CAPTURE_SKIP_S = 0.1  # frames arriving sooner after a capture request are not kept
CAPTURE_TIMEOUT_S = 4.0
TILE_SCALE = 0.75
TITLE_PX = 28


def mosaic(images: dict, title: str, size=(640, 480), scale: float = TILE_SCALE):
    """The views in ROLES order side by side under a title bar (BGR); a missing view is black."""
    import cv2
    import numpy as np

    w, h = round(size[0] * scale), round(size[1] * scale)
    tiles = []
    for role in ROLES:
        image = images.get(role)
        tile = (
            np.zeros((h, w, 3), np.uint8)
            if image is None
            else cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        )
        cv2.putText(
            tile, role, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA
        )
        tiles.append(tile)
    bar = np.full((TITLE_PX, w * len(tiles), 3), 40, np.uint8)
    cv2.putText(
        bar, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
    )
    return np.vstack([bar, np.hstack(tiles)])


class _Viewer:
    """A viewer process fed by a thread through a one-frame slot: old frames are dropped."""

    def __init__(self, argv, env):
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
        self.slot: queue.Queue = queue.Queue(maxsize=1)
        self.alive = True
        threading.Thread(target=self._feed, daemon=True).start()

    def _feed(self) -> None:
        try:
            while True:
                data = self.slot.get()
                if data is None:
                    break
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        self.alive = False

    def offer(self, data: bytes) -> None:
        with contextlib.suppress(queue.Full):
            self.slot.put_nowait(data)

    def close(self) -> None:
        with contextlib.suppress(queue.Full):
            self.slot.put_nowait(None)
        with contextlib.suppress(OSError):
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.proc.terminate()


class _Warmup:
    """The frames the cameras deliver right after their streams start, before auto exposure has
    settled: all dropped until ``WARMUP_S`` has passed and every camera has delivered
    ``WARMUP_FRAMES`` frames."""

    def __init__(self, now: float):
        self.started = now
        self.frames = dict.fromkeys(ROLES, 0)

    def drop(self, role: str) -> None:
        self.frames[role] += 1

    def warm(self, now: float) -> bool:
        return now >= self.started + WARMUP_S and min(self.frames.values()) >= WARMUP_FRAMES

    def expired(self, now: float) -> bool:
        return now > self.started + WARMUP_TIMEOUT_S

    def record(self, now: float) -> dict:
        return {"s": round(now - self.started, 3), "frames_dropped": dict(self.frames)}


class _Capture:
    """One capture request in the camera process: the next ``samples`` frames of every camera
    that arrive ``CAPTURE_SKIP_S`` or later after it, then written as PNG files."""

    def __init__(self, request: dict, now: float):
        self.folder, self.label = Path(request["folder"]), str(request["label"])
        self.samples, self.since = int(request["samples"]), now
        self.images: dict[str, list] = {role: [] for role in ROLES}

    def offer(self, role: str, image, now: float) -> None:
        kept = self.images[role]
        if now >= self.since + CAPTURE_SKIP_S and len(kept) < self.samples:
            kept.append((image, now))

    def complete(self) -> bool:
        return all(len(v) >= self.samples for v in self.images.values())

    def expired(self, now: float) -> bool:
        return now > self.since + CAPTURE_TIMEOUT_S

    def finish(self, imwrite) -> dict:
        """The reply: the frames written, or why there are none."""
        reply = {"type": "captured", "label": self.label}
        if not self.complete():
            counts = {role: len(v) for role, v in self.images.items()}
            return {**reply, "error": f"frames within {CAPTURE_TIMEOUT_S} s: {counts}"}
        if imwrite is None:
            return {**reply, "error": "OpenCV is not installed: frames cannot be written"}
        frames = []
        (self.folder / self.label).mkdir(parents=True, exist_ok=True)
        for role, kept in self.images.items():
            for k, (image, t) in enumerate(kept):
                rgb = f"{self.label}/{role}-{k:02d}-rgb.png"
                if not imwrite(str(self.folder / rgb), image):
                    return {**reply, "error": f"could not write {rgb}"}
                frames.append({"camera": role, "sample": k, "rgb": rgb, "t": round(t, 6)})
        return {**reply, "frames": frames}


def _worker(conn, serials: dict, size, fps: int) -> None:
    pipes, viewer, capture = {}, None, None
    try:
        import numpy as np
        import pyrealsense2 as rs

        try:
            import cv2
        except ImportError:
            cv2 = None
        intrinsics = {}
        for role in ROLES:
            cfg = rs.config()
            cfg.enable_device(serials[role])
            cfg.enable_stream(rs.stream.color, size[0], size[1], rs.format.bgr8, fps)
            pipe = rs.pipeline()
            stream = pipe.start(cfg).get_stream(rs.stream.color).as_video_stream_profile()
            pipes[role] = pipe
            i = stream.get_intrinsics()
            intrinsics[role] = {
                "width": i.width,
                "height": i.height,
                "K": [[i.fx, 0.0, i.ppx], [0.0, i.fy, i.ppy], [0.0, 0.0, 1.0]],
                "D": [float(x) for x in i.coeffs],
                "distortion": str(i.model),
                "model": str(i.model),
                "fps": stream.fps(),
                "source": "device factory calibration",
            }
        warmup = _Warmup(time.time())
        while not warmup.warm(time.time()):
            if warmup.expired(time.time()):
                raise RuntimeError(f"Cameras not warm within {WARMUP_TIMEOUT_S} s: {warmup.frames}")
            for role, pipe in pipes.items():
                if pipe.poll_for_frames():
                    warmup.drop(role)
            time.sleep(0.002)
        ready = {"type": "ready", "intrinsics": intrinsics, "viewer": cv2 is not None}
        conn.send({**ready, "warmup": warmup.record(time.time())})
        held, title, next_view = {}, "", 0.0
        while True:
            while conn.poll():
                msg = conn.recv()
                if msg["type"] == "close":
                    return
                if msg["type"] == "show" and cv2 is not None and viewer is None:
                    viewer, title = _Viewer(msg["argv"], msg["env"]), msg["title"]
                elif msg["type"] == "hide" and viewer is not None:
                    viewer.close()
                    viewer = None
                elif msg["type"] == "capture":
                    capture = _Capture(msg, time.time())
            for role, pipe in pipes.items():
                frames = pipe.poll_for_frames()
                if frames:
                    held[role] = frames
                    color = frames.get_color_frame() if capture is not None else None
                    if color:
                        capture.offer(role, np.asanyarray(color.get_data()).copy(), time.time())
            if capture is not None and (capture.complete() or capture.expired(time.time())):
                conn.send(capture.finish(None if cv2 is None else cv2.imwrite))
                capture = None
            now = time.monotonic()
            if viewer is not None and viewer.alive and now >= next_view:
                next_view = now + VIEW_PERIOD_S
                images = {}
                for role, frames in held.items():
                    color = frames.get_color_frame()
                    if color:
                        images[role] = np.asanyarray(color.get_data())
                label = f"{title}   {time.strftime('%H:%M:%S')}"
                ok, data = cv2.imencode(
                    ".jpg", mosaic(images, label, size), [cv2.IMWRITE_JPEG_QUALITY, 80]
                )
                if ok:
                    viewer.offer(data.tobytes())
            time.sleep(0.002)
    except BaseException as exc:
        with contextlib.suppress(Exception):
            conn.send({"type": "error", "error": repr(exc)})
    finally:
        if viewer is not None:
            viewer.close()
        for pipe in pipes.values():
            with contextlib.suppress(Exception):
                pipe.stop()
        with contextlib.suppress(Exception):
            conn.send({"type": "closed"})


class CameraRig:
    def __init__(self, serials: dict, size=(640, 480), fps: int = 30):
        if set(serials) != set(ROLES):
            raise ValueError(f"Expected camera serials for {ROLES}")
        self.serials, self.size, self.fps = dict(serials), tuple(size), fps
        self._conn = self._proc = None
        self._intrinsics: dict = {}
        self.warmup: dict | None = None  # how long the cameras warmed up, frames dropped

    def start(self, timeout: float = 30.0) -> dict:
        """Open the three colour streams and let them warm up; returns their factory intrinsics
        by role."""
        ctx = multiprocessing.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(
            target=_worker, args=(child, self.serials, self.size, self.fps), daemon=True
        )
        self._proc.start()
        child.close()
        if not self._conn.poll(timeout):
            raise TimeoutError("The cameras did not start")
        msg = self._conn.recv()
        if msg.get("type") != "ready":
            raise RuntimeError(f"The cameras did not start: {msg.get('error', msg)}")
        self.viewer_capable = msg["viewer"]
        self._intrinsics = msg["intrinsics"]
        self.warmup = msg.get("warmup")
        return msg["intrinsics"]

    # -- the FrameSource of r2s2r.real2sim.capture.capture ------------------------------------
    def intrinsics(self) -> dict:
        return {role: dict(c) for role, c in self._intrinsics.items()}

    def request(self, folder, label: str, samples: int) -> None:
        msg = {"type": "capture", "folder": str(folder), "label": label, "samples": int(samples)}
        self._conn.send(msg)

    def poll(self) -> dict | None:
        """The reply to a capture request, an error if the camera process failed, else None."""
        while self._conn.poll():
            msg = self._conn.recv()
            if msg.get("type") == "captured":
                return msg
            if msg.get("type") in ("error", "closed"):
                return {"label": None, "error": msg.get("error", "the camera process closed")}
        return None

    def show(self, argv, env, title: str) -> None:
        self._conn.send({"type": "show", "argv": list(argv), "env": dict(env), "title": title})

    def hide(self) -> None:
        self._conn.send({"type": "hide"})

    def close(self) -> None:
        if self._conn is None:
            return
        with contextlib.suppress(OSError):
            self._conn.send({"type": "close"})
        self._proc.join(timeout=10.0)
        if self._proc.is_alive():
            self._proc.terminate()
        self._conn = None
