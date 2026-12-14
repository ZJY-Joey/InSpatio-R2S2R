"""Smooth calibration tours, streamed to position-controlled arms (PiPER: JS, high-follow mode).

Arms are driven only through `r2s2r.hardware.arm.StreamingArm`; no vendor SDK is imported
here, and the number of joints is each arm's own (``len(limits())``), checked against the tour.
The tour (`r2s2r.piper_tour/v0`, planned by `r2s2r.real2sim.calibration.tour` from the arm's URDF
and read from disk) is a list of joint-space waypoints per arm. Every move between two waypoints
is a straight joint-space line followed on a smooth time law (``Segment``): sinusoidal
acceleration ramps, so
joint velocity and acceleration are continuous and all joints move in proportion. Targets go out
at a fixed rate (100 Hz) as streamed joint targets: the drives follow each one directly, without
the controller's own planning. Waypoints that are not stops are passed moving ("corners"): each
joint's speed may change there by at most its acceleration bound times ``corner_jump_s``, and the
stream's time runs on across the corner, so no tick is cut short.

Everything runs in one loop at the stream rate, on an injected clock: read both arms, check them,
send the next target, log. Any anomaly stops the stream and holds the arm where it is measured
(``Executor.stop``): streaming is left for the arm's own hold of that pose, the leave sent several
times because no PiPER feedback can tell JS from MOVE J. The executor never sends an emergency
stop, a reset, an enable or a disable; the ``StreamingArm`` interface has no such calls.

Calibration capture: at a stop the tour marks for capture (``capture``: its kind, ``id``: the
stop), the executor waits until the arm is at rest, has a ``Capturer`` take the frames of every
camera while the loop keeps running and checking, and records the capture with the joint angles
measured meanwhile only if the arm stayed at rest (`r2s2r.real2sim.capture.capture`).

Known behaviour of PiPER in JS, which the checks allow for: without integral action a joint rests
short of its target (friction) or off it (gravity), up to about 1.5 deg, so a move arrives once
every joint is within ``arrive_deg`` of its end, or once the arm is at rest within ``lag_deg``;
home rests on the J2 and J3 limits with readings up to about 1 deg beyond them.
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from r2s2r.hardware.arm import CommandDelay, JointSample, StreamingArm

TOUR_SPEC = "r2s2r.piper_tour/v0"  # written by r2s2r.real2sim.calibration.tour
RUN_SPEC = "r2s2r.piper_js_run/v0"
CAPTURE_KINDS = ("skeleton", "fit", "holdout", "repeat")
NOMINAL_SPEED_DEG_S = 90.0  # joint speed at speed_percent 100
NOMINAL_ACCEL_DEG_S2 = 180.0  # joint acceleration at speed_percent 100


class Capturer(Protocol):
    """What the executor needs to record captures (`r2s2r.real2sim.capture.capture`)."""

    def begin(self, side: str, stop: dict) -> str: ...  # start taking frames; the capture label
    def poll(self) -> dict | None: ...  # None while taking; then {"frames": [...]} or {"error"}
    def commit(self, label: str, side: str, stop: dict, q, frames, extra: dict) -> dict: ...
    def discard(
        self, label: str | None, stop: dict, reason: str, again: bool = False
    ) -> None: ...  # frames not recorded; ``again``: the stop is tried once more


@dataclass(frozen=True)
class MotionConfig:
    speed_percent: float = 10.0  # of NOMINAL_SPEED_DEG_S and NOMINAL_ACCEL_DEG_S2
    rate_hz: float = 100.0
    max_step_deg: float = 0.5  # per joint between consecutive targets
    max_gap_s: float = 0.1  # a longer pause of the control loop stops the run
    tube_deg: float = 2.0  # largest joint gap from the line being followed
    lag_deg: float = 3.0  # largest joint gap between a target and the measured pose
    arrive_deg: float = 1.5
    rest_deg: float = 0.05  # peak to peak per joint over rest_window_s: at rest
    rest_window_s: float = 0.3
    arrive_timeout_s: float = 3.0
    rest_before_leave_s: float = 2.0
    start_tolerance_deg: float = 1.0
    limit_slack_deg: float = 1.0  # readings may lie this far beyond the joint limits
    entry_clamp_deg: float = 0.1  # JS starts at the measured pose clamped by at most this
    feedback_timeout_s: float = 0.1
    parked_deg: float = 0.5  # the other arm must not move more than this
    debounce: int = 3  # consecutive ticks before a gap check fails
    corner_jump_s: float = 0.15
    corner_max_deg: float = 150.0  # sharper corners keep a stop
    dwell_s: float = 0.5  # rest at each stop waypoint
    leave_repeats: int = 4
    leave_spacing_s: float = 0.15  # PiPER's SDK drops a mode frame repeated within 0.1 s
    hold_speed_percent: int = 10  # speed of holds, entry corrections and the final trim
    trim_timeout_s: float = 5.0
    trim_deg: float = 0.3
    capture_settle_s: float = 3.0  # after arriving at a capture stop, at most, to come to rest
    capture_timeout_s: float = 5.0  # for the frames of one capture
    capture_still_deg: float = 0.1  # joint peak to peak while the frames are taken
    capture_tries: int = 5  # a capture during which the arm moved is taken again, this often
    warmup_s: float = 1.0  # after entering the stream, hold the entry pose this long, steadily
    warmup_timeout_s: float = 5.0  # ...within this, or stop: the link never ran steadily

    def __post_init__(self) -> None:
        checks = {
            "speed_percent": 0.0 < self.speed_percent <= 100.0,
            "rate_hz": 10.0 <= self.rate_hz <= 200.0,
            "max_step_deg": 0.0 < self.max_step_deg <= 2.0,
            "max_gap_s": 1.5 / self.rate_hz <= self.max_gap_s <= 0.5,
            "tube_deg": 0.0 < self.tube_deg <= 5.0,
            "lag_deg": 0.0 < self.lag_deg <= 6.0,
            "arrive_deg": 0.0 < self.arrive_deg <= self.lag_deg,
            "rest_deg": 0.0 < self.rest_deg <= 0.2,
            "entry_clamp_deg": 0.0 < self.entry_clamp_deg <= self.max_step_deg,
            "feedback_timeout_s": 0.0 < self.feedback_timeout_s <= 0.5,
            "corner_jump_s": 0.0 <= self.corner_jump_s <= 0.5,
            "leave_repeats": 1 <= self.leave_repeats <= 10,
            "leave_spacing_s": self.leave_spacing_s > 0.1,
            "hold_speed_percent": 1 <= self.hold_speed_percent <= 100,
            "capture_settle_s": self.rest_window_s < self.capture_settle_s <= 10.0,
            "capture_timeout_s": 0.5 <= self.capture_timeout_s <= 10.0,
            "capture_still_deg": 0.0 < self.capture_still_deg <= 0.5,
            "capture_tries": 1 <= self.capture_tries <= 5,
            "start_tolerance_deg": 0.0 < self.start_tolerance_deg <= 2.0,
            "warmup_s": 0.0 <= self.warmup_s <= 5.0,
            "warmup_timeout_s": self.warmup_s <= self.warmup_timeout_s <= 30.0,
        }
        bad = [name for name, ok in checks.items() if not ok]
        if bad:
            raise ValueError(f"Motion configuration outside its safe range: {', '.join(bad)}")
        speed = NOMINAL_SPEED_DEG_S * self.speed_percent / 100.0
        if speed / self.rate_hz > self.max_step_deg:
            raise ValueError("At this speed one period exceeds the step bound")

    @property
    def period_s(self) -> float:
        return 1.0 / self.rate_hz

    def joint_limits(self, dof: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Speed (rad/s) and acceleration (rad/s^2) bounds of each of ``dof`` joints at
        ``speed_percent``."""
        f = self.speed_percent / 100.0
        speed = math.radians(NOMINAL_SPEED_DEG_S) * f
        accel = math.radians(NOMINAL_ACCEL_DEG_S2) * f
        return (speed,) * dof, (accel,) * dof


def span_deg(a: Sequence[float], b: Sequence[float]) -> float:
    """Largest joint gap between two poses, in degrees."""
    return max(abs(math.degrees(x - y)) for x, y in zip(a, b, strict=True))


def line_gap_deg(q: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    """Largest joint gap (degrees) from ``q`` to the closest point of the line a-b."""
    d = [y - x for x, y in zip(a, b, strict=True)]
    norm = sum(v * v for v in d)
    t = 0.0
    if norm > 0.0:
        t = sum((x - y) * v for x, y, v in zip(q, a, d, strict=True)) / norm
        t = min(1.0, max(0.0, t))
    return max(abs(math.degrees(x - (y + t * v))) for x, y, v in zip(q, a, d, strict=True))


class Segment:
    """Time law along the straight joint-space line a->b.

    q(t) = a + s(t) (b - a). The phase s rises from 0 to 1 with sinusoidal acceleration ramps,
    ds/dt = r0 + (V - r0) (1 - cos(pi t / T_up)) / 2, an optional cruise at V and the same ramp
    down to r1. Velocity and acceleration are continuous; the acceleration is zero at both ends.
    The path limits come from the most constrained joint: V <= min_j v_j / |d_j| and the peak
    ramp acceleration <= min_j a_j / |d_j|, d = b - a. ``rate_in`` and ``rate_out`` (phase per
    second, default 0: at rest) let a corner be passed moving.
    """

    def __init__(self, a, b, speed, accel, rate_in: float = 0.0, rate_out: float = 0.0):
        self.a, self.b = [float(x) for x in a], [float(x) for x in b]
        if not self.a or len(self.a) != len(self.b) or len(speed) != len(self.a):
            raise ValueError("A segment joins two poses of one arm, with a bound per joint")
        self.delta = [y - x for x, y in zip(self.a, self.b, strict=True)]
        moving = [(abs(d), v, c) for d, v, c in zip(self.delta, speed, accel, strict=True) if d]
        self.rate = self.accel = self.ramp_up = self.ramp_down = self.duration = 0.0
        self.rate_in = self.rate_out = self._up = 0.0
        if not moving:
            if rate_in or rate_out:
                raise ValueError("A segment without motion cannot start or end moving")
            return
        top = min(v / d for d, v, _ in moving)
        accel_s = min(c / d for d, _, c in moving)
        r0, r1 = float(rate_in), float(rate_out)
        if not (0.0 <= r0 <= top * (1 + 1e-9) and 0.0 <= r1 <= top * (1 + 1e-9)):
            raise ValueError("Segment end rates must lie within its speed limit")
        if math.pi * abs(r0 * r0 - r1 * r1) / (4.0 * accel_s) > 1.0 + 1e-9:
            raise ValueError("The segment is too short to change between its end rates")
        peak = min(top, math.sqrt((4.0 * accel_s / math.pi + r0 * r0 + r1 * r1) / 2.0))
        peak = max(peak, r0, r1)
        self.rate, self.accel, self.rate_in, self.rate_out = peak, accel_s, r0, r1
        self.ramp_up = math.pi * (peak - r0) / (2.0 * accel_s)
        self.ramp_down = math.pi * (peak - r1) / (2.0 * accel_s)
        self._up = math.pi * (peak * peak - r0 * r0) / (4.0 * accel_s)
        down = math.pi * (peak * peak - r1 * r1) / (4.0 * accel_s)
        self.duration = self.ramp_up + max(0.0, 1.0 - self._up - down) / peak + self.ramp_down

    @staticmethod
    def _ramp(t: float, r: float, peak: float, length: float) -> tuple[float, float]:
        w = math.pi / length
        return r * t + 0.5 * (peak - r) * (t - math.sin(w * t) / w), r + 0.5 * (peak - r) * (
            1.0 - math.cos(w * t)
        )

    def phase(self, t: float) -> tuple[float, float]:
        """Phase s and its rate at ``t`` seconds after the start (held at the ends)."""
        if t >= self.duration:
            return 1.0, self.rate_out
        if t <= 0.0:
            return 0.0, self.rate_in
        if t < self.ramp_up:
            return self._ramp(t, self.rate_in, self.rate, self.ramp_up)
        if t <= self.duration - self.ramp_down:
            return self._up + self.rate * (t - self.ramp_up), self.rate
        left, rate = self._ramp(self.duration - t, self.rate_out, self.rate, self.ramp_down)
        return min(1.0, 1.0 - left), rate

    def position(self, t: float) -> list[float]:
        s = self.phase(t)[0]
        if s >= 1.0:
            return list(self.b)
        return [x + s * d for x, d in zip(self.a, self.delta, strict=True)]


def corner_rates(points, stops, speed, accel, cfg: MotionConfig) -> list[tuple[float, float]]:
    """Phase rates (start, end) of each move between consecutive ``points``.

    A waypoint that is not a stop and turns by at most ``corner_max_deg`` is passed moving: both
    moves meet there with the same largest-joint speed w, at which each joint's speed changes by
    w |u2_j - u1_j| (u: the move over its largest joint step), at most its acceleration bound
    times ``corner_jump_s``. Every move can still change between its two rates within its length.
    """
    n = len(points) - 1
    steps = [[y - x for x, y in zip(points[i], points[i + 1], strict=True)] for i in range(n)]
    tops = [max(abs(v) for v in d) for d in steps]
    w = [0.0] * (n + 1)  # largest-joint speed at each waypoint (rad/s); 0 at both route ends
    if cfg.corner_jump_s > 0.0:
        for i in range(1, n):
            d1, d2 = steps[i - 1], steps[i]
            if stops[i] or tops[i - 1] == 0.0 or tops[i] == 0.0:
                continue
            cos = sum(x * y for x, y in zip(d1, d2, strict=True)) / (
                math.hypot(*d1) * math.hypot(*d2)
            )
            if math.degrees(math.acos(max(-1.0, min(1.0, cos)))) > cfg.corner_max_deg:
                continue
            speed_here = min(speed)
            for j in range(len(d1)):
                change = abs(d2[j] / tops[i] - d1[j] / tops[i - 1])
                if change > 0.0:
                    speed_here = min(speed_here, accel[j] * cfg.corner_jump_s / change)
            w[i] = speed_here
    for _ in range(3):  # each move must manage the change between its two corner speeds
        for i in range(n):
            if tops[i] == 0.0:
                w[i] = w[i + 1] = 0.0
                continue
            a = min(c / abs(x) for c, x in zip(accel, steps[i], strict=True) if x)
            reach = 4.0 * a / math.pi
            r0, r1 = w[i] / tops[i], w[i + 1] / tops[i]
            if abs(r0 * r0 - r1 * r1) > reach:
                if r0 > r1:
                    w[i] = math.sqrt(r1 * r1 + reach) * tops[i] * (1.0 - 1e-9)
                else:
                    w[i + 1] = math.sqrt(r0 * r0 + reach) * tops[i] * (1.0 - 1e-9)
    return [(w[i] / tops[i], w[i + 1] / tops[i]) if tops[i] else (0.0, 0.0) for i in range(n)]


class TargetHistory:
    """Targets as sent, to look up the one in force when a sample was measured."""

    def __init__(self, maxlen: int = 2048):
        self.items: deque[tuple[float, list[float]]] = deque(maxlen=maxlen)

    def add(self, t: float, q: Sequence[float]) -> None:
        self.items.append((t, list(q)))

    def at(self, t: float) -> list[float] | None:
        for sent, q in reversed(self.items):
            if sent <= t:
                return q
        return None


class RunLog:
    """JSON-lines logs of a run, written by a background thread; the loop only queues rows."""

    FILES = ("ticks", "legs", "events")

    def __init__(self, out: Path):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        self.queue: queue.Queue = queue.Queue()
        self.error: str | None = None
        self.rows = dict.fromkeys(self.FILES, 0)
        self._thread = threading.Thread(target=self._run, name="piper-run-log", daemon=True)
        self._thread.start()

    def put(self, name: str, row: dict) -> None:
        self.queue.put((name, row))

    def _run(self) -> None:
        handles = {}
        try:
            handles = {n: (self.out / f"{n}.jsonl").open("w") for n in self.FILES}
            while True:
                item = self.queue.get()
                if item is None:
                    break
                name, row = item
                handles[name].write(json.dumps(row, allow_nan=False) + "\n")
                self.rows[name] += 1
        except Exception as exc:  # recorded; the run reports the log incomplete
            self.error = repr(exc)
        finally:
            for h in handles.values():
                h.close()

    def close(self, summary: dict) -> dict:
        self.queue.put(None)
        self._thread.join(timeout=30.0)
        complete = not self._thread.is_alive() and self.error is None
        record = {"complete": complete, "rows": dict(self.rows), "error": self.error}
        (self.out / "session.json").write_text(
            json.dumps({**summary, "log": record}, indent=2, allow_nan=False)
        )
        return record


class StoppedError(RuntimeError):
    """The run ended early; the arm was asked to hold its measured pose."""


def load_tour(path: str | Path) -> dict:
    """A `r2s2r.piper_tour/v0` plan, checked for shape: as many finite joint values in every pose
    as the plan's joints (as its start pose in plans that do not list them), capture stops with
    a known kind and an id."""
    plan = json.loads(Path(path).read_text())
    if plan.get("spec") != TOUR_SPEC:
        raise ValueError(f"Not a {TOUR_SPEC} plan: {path}")
    joints = plan.get("joints")
    for side, arm in plan["arms"].items():
        dof = len(joints) if joints else len(arm["start_rad"])
        for q in [arm["start_rad"], *(w["q_rad"] for w in arm["route"])]:
            if (
                not dof
                or len(q) != dof
                or not all(isinstance(x, int | float) and math.isfinite(x) for x in q)
            ):
                raise ValueError(f"The {side} tour has an invalid pose")
        if not arm["route"] or not arm["route"][-1]["stop"]:
            raise ValueError(f"The {side} tour must end at a stop")
        for w in arm["route"]:
            kind = w.get("capture")
            if kind is not None and (kind not in CAPTURE_KINDS or not w["stop"] or not w.get("id")):
                raise ValueError(f"The {side} tour has an invalid capture stop: {w}")
    return plan


def staged(start: Sequence[float], route: list[dict], moves: int | None) -> list[dict]:
    """The first ``moves`` waypoints, then back along the same moves to ``start`` (None: all)."""
    if moves is None or moves >= len(route):
        return route
    if moves < 1:
        raise ValueError("A staged run makes at least one move")
    out = [dict(w) for w in route[:moves]]
    out[-1]["stop"] = True
    back = [
        {"q_rad": w["q_rad"], "kind": "retrace", "stop": False}
        for w in reversed(route[: moves - 1])
    ]
    return out + back + [{"q_rad": list(start), "kind": "home", "stop": True}]


def probe_route(start: Sequence[float], joint: int = 0, amplitude_deg: float = 5.0) -> list[dict]:
    """A minimal JS probe: one joint out and back on both sides of ``start``, then ``start``."""
    plus, minus = list(start), list(start)
    plus[joint] += math.radians(amplitude_deg)
    minus[joint] -= math.radians(amplitude_deg)
    return [
        {"q_rad": plus, "kind": "probe", "stop": True},
        {"q_rad": minus, "kind": "probe", "stop": True},
        {"q_rad": list(start), "kind": "home", "stop": True},
    ]


def continuous_route(
    start: Sequence[float], route: list[dict], joint: int = 0, amplitude_deg: float = 5.0
) -> list[dict]:
    """A J1 probe at ``start`` immediately followed by ``route``, for one supervised run."""
    return probe_route(start, joint=joint, amplitude_deg=amplitude_deg) + [dict(w) for w in route]


def home_route(
    current: Sequence[float], home: Sequence[float], max_span_deg: float = 15.0
) -> tuple[list[float], list[dict]]:
    """One bounded move from the measured pose ``current`` back to ``home``.

    Refuses offsets larger than ``max_span_deg`` so homing is only used for small start-pose
    drifts unless the operator explicitly raises the limit after checking physical clearance.
    """
    if len(current) != len(home) or not current:
        raise ValueError("home_route needs matching non-empty joint vectors")
    if max_span_deg <= 0.0 or not math.isfinite(max_span_deg):
        raise ValueError("max_span_deg must be positive and finite")
    cur = [float(x) for x in current]
    dst = [float(x) for x in home]
    if not all(math.isfinite(x) for x in (*cur, *dst)):
        raise ValueError("home_route poses must be finite")
    gap = span_deg(cur, dst)
    if gap > max_span_deg:
        raise ValueError(
            f"Arm is {gap:.2f} deg from home (limit {max_span_deg:.2f} deg); move closer "
            "manually or raise --max-offset-deg after checking physical clearance"
        )
    return cur, [{"q_rad": dst, "kind": "home", "stop": True}]


def retreat_route(stopped_at: dict, held: Sequence[float]) -> tuple[list[float], list[dict]]:
    """From the held pose back along a stopped run's moves to its start.

    The arm holds on (within the route tube of) the interrupted move, so the straight line from
    the held pose to that move's start stays in its tube; then each earlier waypoint follows in
    reverse, ending at the run's start pose as a stop.
    """
    points, leg = stopped_at["points"], stopped_at.get("leg")
    if not leg:
        raise ValueError(
            f"The run stopped in phase {stopped_at.get('phase')!r}: no move to retrace"
        )
    back = [list(points[k]) for k in range(leg - 1, -1, -1)]
    route = [{"q_rad": q, "kind": "retrace", "stop": False} for q in back[:-1]]
    route.append({"q_rad": back[-1], "kind": "home", "stop": True})
    return [float(x) for x in held], route


class Executor:
    """Drives one arm at a time through its tour while the other one stays parked."""

    def __init__(
        self,
        arms: dict[str, StreamingArm],
        cfg: MotionConfig,
        log: RunLog,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], object] = time.sleep,
        stop_file: Path | None = None,
        on_motion: Callable[[str], object] | None = None,
        capture: Capturer | None = None,
    ):
        self.arms, self.cfg, self.log = arms, cfg, log
        self.clock, self.sleep, self.stop_file = clock, sleep, stop_file
        self.on_motion = on_motion  # called once, before the first target of the run
        self.capture = capture  # takes the frames at capture stops; None: no captures
        self.limits = {side: [tuple(x) for x in arm.limits()] for side, arm in arms.items()}
        self.bounds = {side: cfg.joint_limits(len(lim)) for side, lim in self.limits.items()}
        self.history = TargetHistory()
        self.recent: dict[str, deque] = {side: deque(maxlen=400) for side in arms}
        self.reason: str | None = None
        self.hold: dict | None = None
        self.streaming: str | None = None  # the arm in streaming position control
        self.active: str | None = None
        self.parked: dict[str, list[float]] = {}
        self.controlled: set[str] = set()  # arms this run took into position control
        self.segments: list[tuple[list[float], list[float]]] = []
        self.last_target: list[float] | None = None
        self.where: dict | None = None  # the arm being driven, its waypoints and its move
        self.strikes: dict[str, int] = {}
        self.peak = {"lag": 0.0, "lead": 0.0, "tube": 0.0}
        self.ticks = self.late_ticks = self.targets = 0
        self.captures = {"taken": 0, "skipped": 0, "retried": 0}
        self.worst_gap_s = 0.0
        self._due: float | None = None
        self._last_tick: float | None = None
        self._moved = False
        self._warming = False  # holding the entry pose: a stall of the link is a hiccup
        self._hiccup: str | None = None
        self.warm_ups: list[dict] = []

    # -- the loop ---------------------------------------------------------------------------
    def tick(self, side: str, target: Sequence[float] | None = None) -> JointSample:
        """Wait for the next period; read and check both arms; then send ``target`` if given."""
        period = self.cfg.period_s
        now = self.clock()
        if self._due is None:
            self._due = now
        if now < self._due:
            self.sleep(self._due - now)
            now = self.clock()
        elif now - self._due > 0.5 * period:  # late: shift the schedule, never burst
            self.late_ticks += 1
            self._due = now
        self._due += period
        if self._last_tick is not None:
            gap = now - self._last_tick
            self.worst_gap_s = max(self.worst_gap_s, gap)
            if gap > self.cfg.max_gap_s and self.streaming is not None:
                self.problem(f"control loop paused for {gap:.3f} s")
        self._last_tick = now
        self.ticks += 1
        samples = {s: arm.read() for s, arm in self.arms.items()}
        for s, sample in samples.items():
            if sample is not None:
                self.recent[s].append(sample)
        self.check(now, samples)
        if target is not None:
            self.send(side, target, samples[side], now)
        self.log.put(
            "ticks",
            {
                "t": round(now, 6),
                "arm": side,
                "target": None if target is None else [round(x, 7) for x in target],
                "q": {
                    s: None if x is None else [round(v, 7) for v in x.q] for s, x in samples.items()
                },
                "t_q": {s: None if x is None else round(x.t, 6) for s, x in samples.items()},
            },
        )
        return samples[side]

    def strike(self, key: str, bad: bool, message: str) -> None:
        count = self.strikes.get(key, 0) + 1 if bad else 0
        self.strikes[key] = count
        if count >= self.cfg.debounce:
            self.fail(message)

    def check(self, now: float, samples: dict[str, JointSample | None]) -> None:
        cfg = self.cfg
        if self.stop_file is not None and self.stop_file.exists():
            self.fail("stop file present")
        slack = math.radians(cfg.limit_slack_deg)
        for side, sample in samples.items():
            if sample is None:
                self.fail(f"{side}: no joint feedback")
            age = now - sample.t
            if age > cfg.feedback_timeout_s:
                self.problem(f"{side}: joint feedback {age:.3f} s old")
            if sample.fault is not None:
                self.fail(f"{side}: {sample.fault}")
            if side in self.controlled and not sample.controlled:
                self.fail(f"{side}: left position control ({sample.status})")
            if len(sample.q) != len(self.limits[side]):
                self.fail(f"{side}: {len(sample.q)} joint readings for {len(self.limits[side])}")
            for j, (x, (lo, hi)) in enumerate(zip(sample.q, self.limits[side], strict=True), 1):
                if not lo - slack <= x <= hi + slack:
                    self.fail(f"{side}: J{j} beyond its joint limit")
            problem = self.arms[side].comm_problem()
            if isinstance(problem, CommandDelay):
                self.problem(f"{side}: {problem}")
            elif problem is not None:
                self.fail(f"{side}: {problem}")
            if side in self.parked:
                moved = span_deg(sample.q, self.parked[side])
                self.strike(
                    f"parked-{side}",
                    moved > cfg.parked_deg,
                    f"parked {side} arm moved {moved:.2f} deg",
                )
        side = self.active
        if side is None or samples.get(side) is None:
            return
        sample = samples[side]
        if self.segments:
            gap = min(line_gap_deg(sample.q, a, b) for a, b in self.segments)
            self.peak["tube"] = max(self.peak["tube"], gap)
            self.strike("tube", gap > cfg.tube_deg, f"{side} arm {gap:.2f} deg off its route")
        if self.streaming == side:
            target = self.history.at(sample.t)
            if target is not None:
                lag = span_deg(sample.q, target)
                self.peak["lag"] = max(self.peak["lag"], lag)
                self.strike(
                    "lag", lag > cfg.lag_deg, f"{side} arm trails its target by {lag:.2f} deg"
                )

    def send(self, side: str, target: Sequence[float], sample: JointSample, now: float) -> None:
        if self.streaming != side:
            raise RuntimeError(f"The {side} arm is not streaming")
        q = self.clamped(side, target)
        if span_deg(q, target) > 1e-3:
            self.fail(f"{side}: target beyond the joint limits")
        if (
            self.last_target is not None
            and span_deg(q, self.last_target) > self.cfg.max_step_deg + 1e-9
        ):
            self.fail(f"{side}: target more than one step from the last one")
        lead = span_deg(q, sample.q)
        self.peak["lead"] = max(self.peak["lead"], lead)
        if lead > self.cfg.lag_deg:
            self.fail(f"{side}: target {lead:.2f} deg from the measured pose; not sent")
        if not self._moved:
            self._moved = True
            if self.on_motion is not None:
                self.on_motion(side)
        self.arms[side].send_stream(q)
        self.last_target = q
        self.history.add(now, q)
        self.targets += 1

    def clamped(self, side: str, q: Sequence[float]) -> list[float]:
        return [min(hi, max(lo, x)) for x, (lo, hi) in zip(q, self.limits[side], strict=True)]

    # -- stopping ---------------------------------------------------------------------------
    def problem(self, reason: str) -> None:
        """A stall of the process: a stop, but only a hiccup while warming up (``warm_up``)."""
        if self._warming:
            self._hiccup = self._hiccup or reason
            return
        self.fail(reason)

    def fail(self, reason: str) -> None:
        self.stop(reason)
        raise StoppedError(reason)

    def stop(self, reason: str) -> None:
        """Stop once: no more targets; the moving arm holds its measured pose."""
        if self.reason is not None:
            return
        self.reason = reason
        side = self.streaming or self.active
        if side is None:
            self.hold = {"action": "none", "reason": "no arm was moving"}
            return
        q, why = self.hold_pose(side)
        record = {"arm": side, "q": q, "pose": why, "t": self.clock()}
        try:
            if self.streaming == side:
                record["leaves"] = self.leave(side, q, "stop")
            else:
                self.arms[side].hold(q)
                record["action"] = "hold"
        except BaseException as exc:  # recorded: the stop path never raises
            record["error"] = repr(exc)
        record.setdefault("action", "leave_stream")
        self.hold = record
        self.log.put("events", {"event": "stop", "reason": reason, **record})

    def hold_pose(self, side: str) -> tuple[list[float], str]:
        """The measured pose (clamped to the limits) if fresh and plausible, else the last target."""
        recent = self.recent[side]
        if recent:
            sample = recent[-1]
            fresh = self.clock() - sample.t <= self.cfg.feedback_timeout_s
            slack = math.radians(self.cfg.limit_slack_deg)
            inside = len(sample.q) == len(self.limits[side]) and all(
                lo - slack <= x <= hi + slack
                for x, (lo, hi) in zip(sample.q, self.limits[side], strict=True)
            )
            near = (
                self.last_target is None
                or span_deg(sample.q, self.last_target) <= 3 * self.cfg.lag_deg
            )
            if fresh and inside and near:
                return self.clamped(side, sample.q), "measured"
        if self.last_target is not None:
            return list(self.last_target), "last_target"
        return list(recent[-1].q) if recent else [0.0] * len(self.limits[side]), "stale"

    def leave(self, side: str, q: Sequence[float], why: str) -> list[float]:
        """Leave streaming for the arm's hold of ``q``, the leave sent leave_repeats times."""
        sent = []
        for k in range(self.cfg.leave_repeats):
            if k:
                self.sleep(self.cfg.leave_spacing_s)
            self.arms[side].leave_stream(list(q))
            sent.append(round(self.clock(), 6))
        self.streaming = None
        self._due = self._last_tick = None  # the leave's pauses are not a stalled loop
        self.log.put(
            "events",
            {"event": "leave_stream", "arm": side, "why": why, "q": list(q), "sent": sent},
        )
        return sent

    # -- waiting ----------------------------------------------------------------------------
    def at_rest(self, side: str, since: float) -> bool:
        window = [s for s in self.recent[side] if s.t >= self.clock() - self.cfg.rest_window_s]
        if (
            len(window) < 3
            or window[0].t < since
            or window[-1].t - window[0].t < 0.8 * self.cfg.rest_window_s
        ):
            return False
        return all(
            math.degrees(max(s.q[j] for s in window) - min(s.q[j] for s in window))
            <= self.cfg.rest_deg
            for j in range(len(window[0].q))
        )

    def wait(
        self, side: str, ready: Callable[[JointSample], bool], timeout: float, what: str
    ) -> JointSample:
        end = self.clock() + timeout
        while True:
            sample = self.tick(side)
            if ready(sample):
                return sample
            if self.clock() > end:
                self.fail(f"{side}: {what} not done within {timeout:.1f} s")

    def arrive(self, side: str, end: Sequence[float], since: float) -> str:
        """Wait until the arm is near ``end``, or at rest within the lag bound; returns which."""
        cfg = self.cfg

        def ready(sample: JointSample) -> bool:
            gap = span_deg(sample.q, end)
            return gap <= cfg.arrive_deg or (gap <= cfg.lag_deg and self.at_rest(side, since))

        sample = self.wait(side, ready, cfg.arrive_timeout_s, "arrival")
        return "near" if span_deg(sample.q, end) <= cfg.arrive_deg else "at_rest"

    # -- captures ---------------------------------------------------------------------------
    def capture_at(self, side: str, stop: dict, since: float) -> dict:
        """At a capture stop the arm has just arrived at (its move's last target went out at
        ``since``): wait until it is at rest, take the frames of every camera while the loop runs
        on, and record the capture only if the arm stayed at rest meanwhile. The arm gets
        ``capture_settle_s`` from now to come to rest, however long its arrival took.

        In JS mode a resting arm still settles by a small step now and then. A capture during
        which it moved is therefore taken again once it rests again, ``capture_tries`` times in
        all, before the stop is given up."""
        cfg = self.cfg
        for attempt in range(1, cfg.capture_tries + 1):
            give_up = self.clock() + cfg.capture_settle_s
            while not self.at_rest(side, since):
                if self.clock() > give_up:
                    return self._skip(side, None, stop, "not at rest")
                self.tick(side)
            label = self.capture.begin(side, stop)
            began = self.clock()
            window: list[JointSample] = []
            result = None
            while result is None:
                window.append(self.tick(side))
                result = self.capture.poll()
                if result is None and self.clock() - began > cfg.capture_timeout_s:
                    result = {"error": f"no frames within {cfg.capture_timeout_s:.1f} s"}
            if "error" in result:
                return self._skip(side, label, stop, str(result["error"]))
            joints = range(len(window[0].q))
            spread = max(
                math.degrees(max(s.q[j] for s in window) - min(s.q[j] for s in window))
                for j in joints
            )
            if spread <= cfg.capture_still_deg:
                break
            reason = f"moved {spread:.3f} deg during the capture"
            if attempt == cfg.capture_tries:
                return self._skip(side, label, stop, reason)
            self.capture.discard(label, stop, reason, again=True)
            self.captures["retried"] += 1
            event = {"event": "capture_retry", "arm": side, "label": label, "id": stop["id"]}
            self.log.put("events", {**event, "reason": reason})
        q = [sum(s.q[j] for s in window) / len(window) for j in joints]
        extra = {
            "q_spread_deg": round(spread, 4),
            "q_samples": len(window),
            "t": [round(began, 6), round(self.clock(), 6)],
            "attempts": attempt,
        }
        self.capture.commit(label, side, stop, q, result["frames"], extra)
        self.captures["taken"] += 1
        event = {"event": "capture", "arm": side, "label": label, "id": stop["id"]}
        self.log.put("events", {**event, "kind": stop["capture"], **extra})
        return {"label": label, "kind": stop["capture"], "q_spread_deg": extra["q_spread_deg"]}

    def _skip(self, side: str, label: str | None, stop: dict, reason: str) -> dict:
        self.capture.discard(label, stop, reason)
        self.captures["skipped"] += 1
        event = {"event": "capture_skipped", "arm": side, "label": label, "id": stop["id"]}
        self.log.put("events", {**event, "reason": reason})
        return {"skipped": reason, "id": stop["id"]}

    # -- one arm ----------------------------------------------------------------------------
    def drive(self, side: str, start: Sequence[float], route: list[dict]) -> dict:
        cfg = self.cfg
        arm = self.arms[side]
        dof = len(self.limits[side])
        if len(start) != dof:
            raise ValueError(f"The {side} tour has {len(start)} joints; the arm has {dof}")
        peer = next((s for s in self.arms if s != side), None)
        first = self.tick(side)
        off = span_deg(first.q, start)
        if off > cfg.start_tolerance_deg:
            raise ValueError(f"The {side} arm is {off:.2f} deg from the start of its tour")
        self.parked.pop(side, None)  # parked while the other arm ran
        if peer is not None:
            self.parked[peer] = list(self.recent[peer][-1].q)
        self.active = side
        arm.take_control(cfg.hold_speed_percent)  # holds its current target: nothing moves
        # Taking control may take a while (a station node prepares and authorizes first): a
        # handover, like the leave's pauses, not a stalled loop or a late tick.
        self._due = self._last_tick = None
        self.wait(side, lambda s: s.controlled, 1.0, "switch to position control")
        self.controlled.add(side)
        points = [list(start)] + [list(w["q_rad"]) for w in route]
        self.where = {"arm": side, "points": points, "leg": None, "phase": "entry"}
        for q in points[1:]:
            if self.clamped(side, q) != q:
                raise ValueError(f"The {side} tour leaves the arm's joint limits")
        stops = [True] + [bool(w["stop"]) for w in route]
        speed, accel = self.bounds[side]
        rates = corner_rates(points, stops, speed, accel, cfg)
        self.enter(side)
        legs = []
        carry = 0.0
        moving_in = False
        for i, (r0, r1) in enumerate(rates):
            self.where.update(leg=i + 1, phase="move")
            a, b = points[i], points[i + 1]
            leg = self.stream(side, i + 1, a, b, r0 if moving_in else 0.0, r1, carry)
            carry, moving_in = leg.pop("_carry"), r1 > 0.0
            leg.update(kind=route[i]["kind"])
            if stops[i + 1]:
                since = self.clock()
                leg["arrival"] = self.arrive(side, b, since)
                leg["rest_deg"] = [
                    round(math.degrees(x - y), 3)
                    for x, y in zip(self.recent[side][-1].q, b, strict=True)
                ]
                if self.capture is not None and route[i].get("capture"):
                    self.where.update(phase="capture")
                    leg["capture"] = self.capture_at(side, route[i], since)
                elif i + 1 < len(points) - 1:
                    end = self.clock() + cfg.dwell_s
                    while self.clock() < end:
                        self.tick(side)
            legs.append(leg)
            self.log.put("legs", {"arm": side, **leg})
        self.where.update(leg=None, phase="leave")
        end = self.clock() + cfg.rest_before_leave_s
        since = self.clock()
        while self.clock() < end and not self.at_rest(side, since):
            self.tick(side)
        q = self.hold_pose(side)[0]
        self.leave(side, q, "end")
        trim = self.trim(side, points[-1])
        self.segments = []
        self.parked[side] = list(self.recent[side][-1].q)
        self.active = None
        self.where = None
        return {"arm": side, "legs": len(legs), "trim": trim}

    def enter(self, side: str) -> None:
        """Streaming, holding the measured pose; a pose beyond the limits is first pulled in by
        the arm's own hold."""
        cfg = self.cfg
        arm = self.arms[side]
        sample = self.tick(side)
        q = self.clamped(side, sample.q)
        if span_deg(q, sample.q) > cfg.entry_clamp_deg:
            arm.hold(q)
            self.log.put(
                "events",
                {
                    "event": "entry_correction",
                    "arm": side,
                    "q": q,
                    "beyond_deg": round(span_deg(q, sample.q), 3),
                },
            )
            since = self.clock()
            sample = self.wait(
                side,
                lambda s: span_deg(s.q, q) <= cfg.trim_deg and self.at_rest(side, since),
                cfg.trim_timeout_s,
                "entry correction",
            )
            q = self.clamped(side, sample.q)
            if span_deg(q, sample.q) > cfg.entry_clamp_deg:
                self.fail(f"{side}: the arm stays beyond its joint limits")
        self.streaming = side
        self.last_target = q
        arm.enter_stream(q)
        self.history.add(self.clock(), q)
        self.log.put("events", {"event": "enter_stream", "arm": side, "q": q, "t": self.clock()})
        self.warm_up(side, q)

    def warm_up(self, side: str, q: list[float]) -> None:
        """Hold the entry pose until the link has run steadily for ``warmup_s``.

        A fresh station link has stalled once, early: the whole client process stopped for about
        a third of a second, 0.35 to 0.5 s after its first target (a ROS 2 publish measured as
        long as the pause; three runs in a dozen on 2026-12-05). A hold rides that out where a
        move has to stop. While warming up, only a stall of the process (a paused loop, stale
        feedback, a late target) is a hiccup that starts the steady time again; every other
        check stops the run as always, and so does a link that never runs steadily."""
        cfg = self.cfg
        if cfg.warmup_s <= 0.0:
            return
        start = steady = self.clock()
        hiccups: list[dict] = []
        self._warming = True
        try:
            while True:
                self.tick(side, q)
                now = self.clock()
                if self._hiccup is not None:
                    hiccups.append({"t": round(now - start, 3), "why": self._hiccup})
                    self._hiccup = None
                    steady = now
                elif now - steady >= cfg.warmup_s:
                    break
                if now - start > cfg.warmup_timeout_s:
                    self.fail(
                        f"{side}: the station link did not run steadily for {cfg.warmup_s} s "
                        f"within {cfg.warmup_timeout_s} s ({len(hiccups)} hiccups)"
                    )
        finally:
            self._warming = False
            elapsed = round(self.clock() - start, 3)
            if self._hiccup is not None:
                hiccups.append({"t": elapsed, "why": self._hiccup})
                self._hiccup = None
            record = {"event": "warm_up", "arm": side, "s": elapsed, "hiccups": hiccups}
            self.warm_ups.append(record)
            self.log.put("events", record)

    def stream(self, side, index, a, b, rate_in, rate_out, carry) -> dict:
        """Stream one move; with ``rate_out`` stop one tick short of its end and return how far
        into the next move that tick falls (``_carry``)."""
        origin = list(a) if rate_in > 0.0 else list(self.last_target)
        speed, accel = self.bounds[side]
        seg = Segment(origin, b, speed, accel, rate_in, rate_out)
        previous = self.segments[-1:] if rate_in > 0.0 else []
        self.segments = [(origin, list(b)), *previous]
        started = self.clock()
        tau = carry if rate_in > 0.0 else 0.0
        sent = 0
        grace_until = started + 1.0
        while True:
            if rate_out > 0.0 and tau >= seg.duration:
                carry = tau - seg.duration
                break
            if previous and self.clock() > grace_until:
                self.segments = [(origin, list(b))]
                previous = []
            self.tick(side, seg.position(tau))
            sent += 1
            if tau >= seg.duration:
                carry = 0.0
                break
            tau += self.cfg.period_s
        self.segments = [(origin, list(b))]
        return {
            "leg": index,
            "from": [round(x, 6) for x in origin],
            "to": [round(x, 6) for x in b],
            "planned_s": round(seg.duration, 4),
            "targets": sent,
            "corner_deg_s": [
                round(math.degrees(rate_in * max(map(abs, seg.delta), default=0.0)), 3),
                round(math.degrees(rate_out * max(map(abs, seg.delta), default=0.0)), 3),
            ],
            "_carry": carry,
        }

    def trim(self, side: str, q: Sequence[float]) -> dict:
        """After streaming: one hold target, the tour's last pose, to rest on it exactly."""
        cfg = self.cfg
        self.arms[side].hold(list(q))
        self.segments = [(list(self.recent[side][-1].q), list(q))]
        since = self.clock()
        end = since + cfg.trim_timeout_s
        while self.clock() < end:
            sample = self.tick(side)
            if span_deg(sample.q, q) <= cfg.trim_deg and self.at_rest(side, since):
                break
        residual = span_deg(self.recent[side][-1].q, q)
        return {"residual_deg": round(residual, 3), "within": residual <= cfg.trim_deg}

    # -- a run ------------------------------------------------------------------------------
    def run(
        self,
        plan: dict | None,
        sides: Sequence[str],
        moves: int | None = None,
        probe: bool = False,
        routes: dict | None = None,
        continuous: bool = False,
    ) -> dict:
        """Drive each arm of ``sides`` in turn; returns the run summary. ``routes`` ({arm:
        (start, waypoints)}) replaces the plan's, as for a retreat (``retreat_route``) or a home
        move (``home_route``)."""
        started = self.clock()
        arms_done = []
        result = "completed"
        try:
            for side in sides:
                if routes is not None:
                    start, route = routes[side]
                else:
                    start = plan["arms"][side]["start_rad"]
                    if probe:
                        route = probe_route(start)
                    elif continuous:
                        route = continuous_route(start, plan["arms"][side]["route"])
                    else:
                        route = staged(start, plan["arms"][side]["route"], moves)
                arms_done.append(self.drive(side, start, route))
        except StoppedError:
            result = "stopped"
        except KeyboardInterrupt:
            self.stop("operator interrupt")
            result = "stopped"
        except Exception as exc:
            self.stop(f"error: {exc!r}")
            result = "stopped" if self.targets else "refused"
            if not self.targets:
                self.hold = self.hold or {"action": "none"}
        return {
            "spec": RUN_SPEC,
            "result": result,
            "reason": self.reason,
            "hold": self.hold,
            "arms": arms_done,
            "sides": list(sides),
            "moves": moves,
            "probe": probe,
            "continuous": continuous,
            "retreat": routes is not None,
            "stopped_at": None if result == "completed" else self.where,
            "config": asdict(self.cfg),
            "started": started,
            "ended": self.clock(),
            "ticks": self.ticks,
            "targets": self.targets,
            "late_ticks": self.late_ticks,
            "worst_gap_s": round(self.worst_gap_s, 4),
            "warm_ups": self.warm_ups,
            "peak_deg": {k: round(v, 3) for k, v in self.peak.items()},
            "captures": None if self.capture is None else dict(self.captures),
        }
