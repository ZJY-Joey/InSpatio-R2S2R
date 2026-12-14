"""Captures during a tour: taken at capture stops with the arm at rest, readable as recordings."""

from __future__ import annotations

import json
import math

import pytest

from r2s2r.hardware.sim_arm import FakeClock, SimArm
from r2s2r.real2sim.calibration import recordings
from r2s2r.real2sim.capture import js_motion as jm
from r2s2r.real2sim.capture.capture import RECORDING_SPEC, CaptureSession, camera_record

pytestmark = pytest.mark.fast

D = math.radians
HOME = [0.0] * 6
LIFT = [0.0, D(35), D(-20), 0.0, 0.0, 0.0]
V1 = [D(20), D(60), D(-50), D(10), D(30), D(20)]
V2 = [D(-15), D(55), D(-45), D(-20), D(20), D(-30)]
ROLES = ("front", "left", "right")
CAMERA = {
    "width": 640,
    "height": 480,
    "K": [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]],
    "D": [0.0] * 5,
    "model": "distortion.inverse_brown_conrady",
    "serial": "never-written",
    "fps": 30,
}


class FakeCameras:
    """Writes placeholder frame files ``delay_s`` after a request; request numbers in ``fail``
    get an error instead."""

    def __init__(self, clock, delay_s: float = 0.2, fail=()):
        self.clock, self.delay_s, self.fail = clock, delay_s, set(fail)
        self.pending = None
        self.requested: list[float] = []

    def intrinsics(self):
        return dict.fromkeys(ROLES, CAMERA)

    def request(self, folder, label, samples):
        self.pending = (folder, label, samples, self.clock() + self.delay_s)
        self.requested.append(self.clock())

    def poll(self):
        if self.pending is None or self.clock() < self.pending[3]:
            return None
        folder, label, samples, _ = self.pending
        self.pending = None
        if len(self.requested) in self.fail:
            return {"label": label, "error": "camera timeout"}
        frames = []
        for role in ROLES:
            for k in range(samples):
                rgb = f"{label}/{role}-{k:02d}-rgb.png"
                (folder / label).mkdir(parents=True, exist_ok=True)
                (folder / rgb).write_bytes(b"placeholder")
                frames.append({"camera": role, "sample": k, "rgb": rgb, "t": self.clock()})
        return {"label": label, "frames": frames}


def tour():
    return [
        {"q_rad": LIFT, "kind": "lift", "stop": False},
        {"q_rad": V1, "kind": "view", "stop": True, "id": "L-V01", "capture": "fit"},
        {"q_rad": V2, "kind": "view", "stop": True, "id": "L-V02", "capture": "holdout"},
        {"q_rad": LIFT, "kind": "lift", "stop": False},
        {"q_rad": HOME, "kind": "home", "stop": True},
    ]


def run(tmp_path, clock, cameras, arms=None, **kw):
    arms = arms or {s: SimArm(clock) for s in ("left", "right")}
    session = CaptureSession(tmp_path / "rec", cameras, samples=2, notes={"mode": "test"})
    log = jm.RunLog(tmp_path / "run")
    plan = {"spec": jm.TOUR_SPEC, "arms": {"left": {"start_rad": HOME, "route": tour()}}}
    executor = jm.Executor(
        arms, jm.MotionConfig(), log, clock=clock, sleep=clock.sleep, capture=session, **kw
    )
    summary = executor.run(plan, ["left"])
    log.close(summary)
    return summary, session


def test_a_tour_records_every_capture_stop_as_a_readable_recording(tmp_path):
    clock = FakeClock()
    summary, session = run(tmp_path, clock, FakeCameras(clock))
    assert summary["result"] == "completed", summary["reason"]
    assert summary["captures"] == {"taken": 2, "skipped": 0, "retried": 0}
    cameras, captures, _ = recordings.load_recording(tmp_path / "rec")
    assert [(c.label, c.id, c.kind, c.arm) for c in captures] == [
        ("001-L-V01", "L-V01", "fit", "left"),
        ("002-L-V02", "L-V02", "holdout", "left"),
    ]
    for capture, view in zip(captures, (V1, V2), strict=True):
        assert jm.span_deg(capture.q_rad, view) < 0.5  # measured at the stop
        assert {role: len(paths) for role, paths in capture.frames.items()} == dict.fromkeys(
            ROLES, 2
        )
        paths = [p for v in capture.frames.values() for p in v]
        assert all((tmp_path / "rec/frames" / p).is_file() for p in paths)
    assert (
        cameras["front"].record()["K"] == CAMERA["K"]
        and cameras["left"].distortion == (CAMERA["model"])
    )
    text = (tmp_path / "rec/session.json").read_text()
    assert json.loads(text)["spec"] == RECORDING_SPEC and "never-written" not in text
    rows = [json.loads(x) for x in (tmp_path / "rec/captures.jsonl").read_text().splitlines()]
    assert all(r["q_spread_deg"] <= jm.MotionConfig().capture_still_deg for r in rows)
    assert all(r["t"][0] < f["t"] for r in rows for f in r["frames"])  # frames after the request
    assert session.summary()["by_arm"] == {"left": {"fit": 1, "holdout": 1}}


def test_frames_are_requested_only_once_the_arm_rests_at_the_stop(tmp_path):
    clock = FakeClock()
    cameras = FakeCameras(clock)
    run(tmp_path, clock, cameras)
    events = [json.loads(x) for x in (tmp_path / "run/events.jsonl").read_text().splitlines()]
    ticks = [json.loads(x) for x in (tmp_path / "run/ticks.jsonl").read_text().splitlines()]
    window = jm.MotionConfig().rest_window_s
    for t in cameras.requested:
        before = [r["q"]["left"] for r in ticks if t - window <= r["t"] <= t]
        assert jm.span_deg(before[0], before[-1]) <= jm.MotionConfig().rest_deg
    assert [e["id"] for e in events if e["event"] == "capture"] == ["L-V01", "L-V02"]


def pushed_run(tmp_path, name: str, pushes: list[float]):
    """The tour with J1 pushed 0.3 deg at each of the times ``pushes``."""
    clock = FakeClock()
    cameras = FakeCameras(clock, delay_s=0.5)
    arms = {"left": SimArm(clock, push=[(t, 0, 0.3) for t in pushes]), "right": SimArm(clock)}
    summary, session = run(tmp_path / name, clock, cameras, arms=arms)
    assert summary["result"] == "completed", summary["reason"]
    return summary, session, cameras.requested


def test_a_capture_during_which_the_arm_moved_is_taken_again_once_it_rests(tmp_path):
    _, _, asked = pushed_run(tmp_path, "undisturbed", [])
    assert len(asked) == 2  # one request per capture stop
    # The same run again, with J1 pushed into the first capture.
    summary, session, asked = pushed_run(tmp_path, "pushed", [asked[0] + 0.2])
    assert summary["captures"] == {"taken": 2, "skipped": 0, "retried": 1}
    # Asked again only after the first frames came (0.5 s) and the arm had rested a while.
    assert len(asked) == 3 and asked[1] - asked[0] >= 0.2 + jm.MotionConfig().rest_window_s
    assert session.skipped == [] and session.summary()["retried"] == session.retried
    [again] = session.retried
    assert again["label"] == "001-L-V01" and again["reason"].startswith("moved 0.2")
    _, captures, _ = recordings.load_recording(tmp_path / "pushed/rec")
    assert [(c.label, c.id) for c in captures] == [("002-L-V01", "L-V01"), ("003-L-V02", "L-V02")]
    # Discarded attempt images are moved out of frames/ into frames_discarded/.
    assert sorted(p.name for p in (tmp_path / "pushed/rec/frames").iterdir()) == [
        "002-L-V01",
        "003-L-V02",
    ]
    assert sorted(p.name for p in (tmp_path / "pushed/rec/frames_discarded").iterdir()) == [
        "001-L-V01"
    ]
    rows = [
        json.loads(x) for x in (tmp_path / "pushed/rec/captures.jsonl").read_text().split("\n") if x
    ]
    assert [r["attempts"] for r in rows] == [2, 1]
    assert all(r["q_spread_deg"] <= jm.MotionConfig().capture_still_deg for r in rows)
    events = [
        json.loads(x) for x in (tmp_path / "pushed/run/events.jsonl").read_text().split("\n") if x
    ]
    kinds = [e["event"] for e in events if e["event"].startswith("capture")]
    assert kinds == ["capture_retry", "capture", "capture"]


def test_an_arm_that_moves_in_every_try_is_given_up_and_the_tour_goes_on(tmp_path):
    tries = jm.MotionConfig().capture_tries
    assert tries == 5
    pushes: list[float] = []
    for _ in range(tries):  # push it into each try of the first stop in turn
        _, _, asked = pushed_run(tmp_path, f"find-{len(pushes)}", pushes)
        pushes.append(asked[len(pushes)] + 0.2)
    summary, session, asked = pushed_run(tmp_path, "pushed", pushes)
    assert summary["captures"] == {"taken": 1, "skipped": 1, "retried": tries - 1}
    assert len(asked) == tries + 1
    assert session.skipped[0]["id"] == "L-V01" and "moved" in session.skipped[0]["reason"]
    assert [r["label"] for r in session.retried] == [f"{k:03d}-L-V01" for k in range(1, tries)]
    _, captures, _ = recordings.load_recording(tmp_path / "pushed/rec")
    assert [c.id for c in captures] == ["L-V02"]
    with pytest.raises(ValueError, match="outside its safe range"):
        jm.MotionConfig(capture_tries=0)


def test_a_camera_error_skips_that_capture_only(tmp_path):
    clock = FakeClock()
    summary, session = run(tmp_path, clock, FakeCameras(clock, fail={1}))
    assert summary["result"] == "completed"
    assert summary["captures"] == {"taken": 1, "skipped": 1, "retried": 0}
    assert session.skipped == [{"label": "001-L-V01", "id": "L-V01", "reason": "camera timeout"}]
    assert [c.id for c in recordings.load_recording(tmp_path / "rec")[1]] == ["L-V02"]


def test_a_stopped_tour_leaves_a_valid_recording_of_the_captures_taken(tmp_path):
    clock = FakeClock()
    stop = tmp_path / "STOP"

    class Touching(FakeCameras):
        def poll(self):
            reply = super().poll()
            if reply is not None:
                stop.touch()  # right after the first capture's frames
            return reply

    summary, _ = run(tmp_path, clock, Touching(clock), stop_file=stop)
    assert summary["result"] == "stopped" and summary["reason"] == "stop file present"
    assert summary["hold"]["action"] == "leave_stream"
    assert [c.id for c in recordings.load_recording(tmp_path / "rec")[1]] == ["L-V01"]


def test_a_session_needs_a_new_folder_and_every_camera_and_never_writes_serials(tmp_path):
    clock = FakeClock()
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        CaptureSession(tmp_path / "taken", FakeCameras(clock))
    partial = FakeCameras(clock)
    partial.intrinsics = lambda: {"front": CAMERA}
    with pytest.raises(ValueError, match="No intrinsics"):
        CaptureSession(tmp_path / "partial", partial)
    record = camera_record(CAMERA)
    assert record["distortion"] == CAMERA["model"] and "serial" not in record


def test_a_late_arrival_still_gets_its_full_settle_time_and_is_captured(tmp_path):
    """The settle deadline of a capture stop counts from the arrival, not from the end of the
    move: an arm that arrived late in its arrival window and still creeps is captured once it
    rests."""
    clock = FakeClock()
    cfg = jm.MotionConfig()
    slow = SimArm(clock, speed_limit=0.02)  # rad/s: a slow final creep
    arms = {"left": slow, "right": SimArm(clock)}
    session = CaptureSession(tmp_path / "rec", FakeCameras(clock), samples=2)
    log = jm.RunLog(tmp_path / "run")
    executor = jm.Executor(arms, cfg, log, clock=clock, sleep=clock.sleep, capture=session)
    since = clock()  # the move's last target went out here,
    clock.sleep(cfg.arrive_timeout_s - 0.1)  # the arm arrived only now
    slow.take_control(10)
    slow.hold([D(0.6), 0.0, 0.0, 0.0, 0.0, 0.0])  # and still creeps 0.6 deg into place
    result = executor.capture_at("left", {"id": "L-V01", "capture": "fit"}, since)
    log.close({})
    assert "skipped" not in result, result
    assert result["label"] == "001-L-V01" and result["kind"] == "fit"
    assert clock() - since > cfg.capture_settle_s  # longer than a deadline counted from `since`
    assert [c.id for c in recordings.load_recording(tmp_path / "rec")[1]] == ["L-V01"]
