"""JS tour execution on simulated arms and a simulated clock: time law, corners, safety, holds."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys

import pytest

from r2s2r.hardware.arm import CommandDelay
from r2s2r.hardware.sim_arm import PIPER_LIMITS, FakeClock, SimArm
from r2s2r.real2sim.capture import js_motion as jm

pytestmark = pytest.mark.fast

D = math.radians
HOME = [0.0] * 6
LIFT = [0.0, D(35), D(-20), 0.0, 0.0, 0.0]
V1 = [D(20), D(60), D(-50), D(10), D(30), D(20)]
V2 = [D(-15), D(55), D(-45), D(-20), D(20), D(-30)]
SPEED, ACCEL = jm.MotionConfig().joint_limits(6)


def route():
    return [
        {"q_rad": LIFT, "kind": "lift", "stop": False},
        {"q_rad": V1, "kind": "view", "stop": True},
        {"q_rad": V2, "kind": "view", "stop": True},
        {"q_rad": LIFT, "kind": "lift", "stop": False},
        {"q_rad": HOME, "kind": "home", "stop": True},
    ]


def plan():
    return {
        "spec": jm.TOUR_SPEC,
        "arms": {s: {"start_rad": HOME, "route": route()} for s in ("left", "right")},
    }


def run(tmp_path, cfg=None, sides=("left",), arms=None, clock=None, **kw):
    clock = clock or FakeClock()
    arms = arms or {s: SimArm(clock) for s in ("left", "right")}
    log = jm.RunLog(tmp_path / "run")
    executor = jm.Executor(
        arms, cfg or jm.MotionConfig(), log, clock=clock, sleep=clock.sleep, **kw
    )
    summary = executor.run(plan(), list(sides))
    record = log.close(summary)
    return summary, arms, record, tmp_path / "run"


def rows(folder, name):
    return [json.loads(x) for x in (folder / f"{name}.jsonl").read_text().splitlines()]


# -- time law --------------------------------------------------------------------------------
@pytest.mark.parametrize("r0, r1", [(0.0, 0.0), (0.05, 0.0), (0.0, 0.05), (0.05, 0.08)])
def test_the_time_law_is_continuous_within_limits_and_ends_exactly(r0, r1):
    seg = jm.Segment(LIFT, V1, SPEED, ACCEL, r0, r1)
    assert seg.phase(0.0) == (0.0, r0) and seg.phase(seg.duration) == (1.0, r1)
    assert seg.position(seg.duration) == V1 and seg.position(0.0) == pytest.approx(LIFT)
    dt = 1e-3
    samples = [seg.phase(k * dt) for k in range(int(seg.duration / dt) + 2)]
    s = [x[0] for x in samples]
    v = [x[1] for x in samples]
    assert all(y >= x - 1e-12 for x, y in itertools.pairwise(s))
    assert max(abs(y - x) for x, y in itertools.pairwise(v)) <= seg.accel * dt * 1.001  # C1 rate
    top = min(sp / abs(b - a) for a, b, sp in zip(LIFT, V1, SPEED, strict=True) if b != a)
    assert max(v) <= top * (1 + 1e-9)


def test_rest_to_rest_duration_and_refusals():
    seg = jm.Segment(HOME, LIFT, SPEED, ACCEL)
    # 35 deg at 9 deg/s with 0.785 s ramps: cruise distance over speed plus one ramp time
    assert seg.duration == pytest.approx(35 / 9 + math.pi * 9 / (2 * 18), rel=1e-6)
    with pytest.raises(ValueError, match="speed limit"):
        jm.Segment(HOME, LIFT, SPEED, ACCEL, rate_in=10.0)
    with pytest.raises(ValueError, match="too short"):
        short = [x + D(0.5) for x in V1]  # top rate 18/s; from 15/s it cannot stop in 0.5 deg
        jm.Segment(V1, short, SPEED, ACCEL, rate_in=15.0)
    with pytest.raises(ValueError, match="without motion"):
        jm.Segment(V1, V1, SPEED, ACCEL, rate_out=0.1)


def test_corners_move_at_open_turns_and_stop_at_stops_and_reversals():
    cfg = jm.MotionConfig()
    points = [HOME, LIFT, V1, LIFT, HOME]
    rates = jm.corner_rates(points, [True, False, True, False, True], SPEED, ACCEL, cfg)
    assert rates[0][1] > 0.0 and rates[1][0] > 0.0  # the lift is passed moving
    assert rates[1][1] == 0.0 and rates[2][0] == 0.0  # V1 is a stop
    # Both moves meet the corner at the same largest-joint speed, within the jump bound.
    top0 = max(abs(b - a) for a, b in zip(HOME, LIFT, strict=True))
    top1 = max(abs(b - a) for a, b in zip(LIFT, V1, strict=True))
    assert rates[0][1] * top0 == pytest.approx(rates[1][0] * top1)
    v0 = [rates[0][1] * (b - a) for a, b in zip(HOME, LIFT, strict=True)]
    v1 = [rates[1][0] * (b - a) for a, b in zip(LIFT, V1, strict=True)]
    assert max(abs(y - x) for x, y in zip(v0, v1, strict=True)) <= ACCEL[0] * cfg.corner_jump_s * (
        1 + 1e-6
    )
    back = jm.corner_rates([HOME, LIFT, HOME], [True, False, True], SPEED, ACCEL, cfg)
    assert back == [(0.0, 0.0), (0.0, 0.0)]  # a reversal keeps a stop
    off = jm.corner_rates(
        points, [True, False, True, False, True], SPEED, ACCEL, jm.MotionConfig(corner_jump_s=0.0)
    )
    assert all(r == (0.0, 0.0) for r in off)


# -- a whole run -----------------------------------------------------------------------------
def test_a_tour_runs_in_js_end_to_end_and_ends_trimmed_at_home(tmp_path):
    summary, arms, record, _ = run(tmp_path, sides=("left", "right"))
    assert summary["result"] == "completed", summary["reason"]
    assert record["complete"] and summary["late_ticks"] == 0
    assert summary["worst_gap_s"] == pytest.approx(0.01)
    for side in ("left", "right"):
        arm = arms[side]
        kinds = [k for _, k, _ in arm.log]
        assert kinds[0] == "control" and kinds[1] == "enter"
        assert kinds.count("enter") == 1 and kinds.count("leave") == 4
        assert kinds[-1] == "hold" and "hold" not in kinds[:-1]  # only the trim
        leaves = [t for t, _ in arm.commands("leave")]
        assert min(b - a for a, b in itertools.pairwise(leaves)) >= 0.15 - 1e-9
        assert jm.span_deg(arm.read().q, HOME) <= 0.3
    trims = [a["trim"] for a in summary["arms"]]
    assert all(t["within"] for t in trims)


def test_targets_stay_on_their_lines_within_limits_and_one_step_apart(tmp_path):
    summary, arms, _, out = run(tmp_path)
    assert summary["result"] == "completed", summary["reason"]
    sent = [q for _, q in arms["left"].commands("stream")]
    steps = [jm.span_deg(a, b) for a, b in itertools.pairwise(sent)]
    assert max(steps) <= jm.MotionConfig().max_step_deg + 1e-9
    for leg in rows(out, "legs"):
        assert leg["planned_s"] > 0
    lines = [(HOME, LIFT), (LIFT, V1), (V1, V2), (V2, LIFT), (LIFT, HOME)]
    for q in sent:
        assert min(jm.line_gap_deg(q, a, b) for a, b in lines) < 1e-6
    for q in sent:
        assert all(lo <= x <= hi for x, (lo, hi) in zip(q, arms["left"].limits(), strict=True))


def test_the_lift_corner_is_passed_moving_without_a_short_tick(tmp_path):
    _, arms, _, out = run(tmp_path)
    legs = rows(out, "legs")
    assert legs[0]["corner_deg_s"][1] > 0.0 and "arrival" not in legs[0]
    sent = [q for _, q in arms["left"].commands("stream")]
    n = legs[0]["targets"]  # the last target of the lift move, then the first of the next
    around = [jm.span_deg(a, b) for a, b in itertools.pairwise(sent[n - 3 : n + 3])]
    assert min(around) > 0.5 * max(around)
    assert legs[1]["arrival"] == "near" and legs[1]["corner_deg_s"][0] > 0.0


# -- JS behaviour of the real arm ------------------------------------------------------------
def test_gravity_droop_within_the_lag_bound_arrives_once_at_rest(tmp_path):
    clock = FakeClock()
    quick_j5 = (0.10, 0.10, 0.10, 0.12, 0.05, 0.12)  # droop plus lag stays inside the guard
    left = SimArm(clock, droop_deg=(0, 0, 0, 0, 1.8, 0), tau_s=quick_j5)
    arms = {"left": left, "right": SimArm(clock)}
    summary, _, _, out = run(tmp_path, arms=arms, clock=clock)
    assert summary["result"] == "completed", summary["reason"]
    arrivals = [leg.get("arrival") for leg in rows(out, "legs") if "arrival" in leg]
    assert "at_rest" in arrivals


def test_a_droop_beyond_the_lag_bound_stops_and_holds(tmp_path):
    clock = FakeClock()
    arms = {"left": SimArm(clock, droop_deg=(0, 0, 0, 0, 3.6, 0)), "right": SimArm(clock)}
    summary, arms, _, _ = run(tmp_path, arms=arms, clock=clock)
    assert summary["result"] == "stopped"
    assert summary["hold"]["action"] == "leave_stream" and len(summary["hold"]["leaves"]) == 4


def test_home_beyond_a_limit_is_pulled_in_by_movej_before_js(tmp_path):
    clock = FakeClock()
    beyond = [0.0, D(-0.6), D(0.4), 0.0, 0.0, 0.0]  # J2 and J3 read past their limits
    arms = {"left": SimArm(clock, beyond), "right": SimArm(clock)}
    summary, arms, _, out = run(tmp_path, arms=arms, clock=clock)
    assert summary["result"] == "completed", summary["reason"]
    kinds = [k for _, k, _ in arms["left"].log]
    assert kinds[:3] == ["control", "hold", "enter"]
    entry = next(e for e in rows(out, "events") if e["event"] == "entry_correction")
    assert entry["beyond_deg"] == pytest.approx(0.6, abs=0.01)


# -- safety ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ({"stale_after": 3.0}, "feedback"),
        ({"error_after": 3.0}, "error code"),
        ({"comm_fail_after": 3.0}, "dropped"),
        # A push of a joint the move leaves still: off the route, or the next target too far.
        ({"push": (1_000_004.0, 4, 4.0)}, ("off its route", "from the measured pose")),
    ],
)
def test_faults_stop_the_stream_and_hold_in_place(tmp_path, fault, reason):
    clock = FakeClock()
    arms = {"left": SimArm(clock, **fault), "right": SimArm(clock)}
    summary, arms, _, _ = run(tmp_path, arms=arms, clock=clock)
    reasons = reason if isinstance(reason, tuple) else (reason,)
    assert summary["result"] == "stopped" and any(r in summary["reason"] for r in reasons)
    kinds = [k for _, k, _ in arms["left"].log]
    stop_at = kinds.index("leave")
    assert kinds[stop_at:] == ["leave"] * 4  # nothing but the leaves after the stop
    assert all(k != "stream" for k in kinds[stop_at:])


def test_the_parked_arm_moving_stops_the_run(tmp_path):
    clock = FakeClock()
    arms = {"left": SimArm(clock), "right": SimArm(clock, push=(1_000_004.0, 0, 1.0))}
    summary, *_ = run(tmp_path, arms=arms, clock=clock)
    assert summary["result"] == "stopped" and "parked right arm moved" in summary["reason"]


def test_a_stalled_control_loop_stops_the_stream(tmp_path):
    clock = FakeClock()

    class Stalling(SimArm):
        def send_stream(self, q):
            super().send_stream(q)
            if len(self.commands("stream")) == 200:
                clock.t += 0.3  # the host paused the loop

    arms = {"left": Stalling(clock), "right": SimArm(clock)}
    summary, *_ = run(tmp_path, arms=arms, clock=clock)
    assert summary["result"] == "stopped" and "paused" in summary["reason"]


def test_taking_control_is_a_handover_not_a_stalled_loop(tmp_path):
    clock = FakeClock()

    class SlowHandover(SimArm):
        def take_control(self, hold_speed_percent):
            super().take_control(hold_speed_percent)
            clock.t += 0.3  # a station node preparing and authorizing first

    arms = {"left": SlowHandover(clock), "right": SimArm(clock)}
    summary, *_ = run(tmp_path, arms=arms, clock=clock)
    assert summary["result"] == "completed", summary["reason"]
    assert summary["late_ticks"] == 0
    assert summary["worst_gap_s"] == pytest.approx(0.01)


def test_a_stall_while_warming_up_is_ridden_out_holding_the_entry_pose(tmp_path):
    clock = FakeClock()
    warmup_s = jm.MotionConfig().warmup_s

    class EarlyStall(SimArm):
        def send_stream(self, q):
            super().send_stream(q)
            if len(self.commands("stream")) == 40:
                clock.t += 0.33  # a fresh station link stalls once, early

    arms = {"left": EarlyStall(clock), "right": SimArm(clock)}
    summary, arms, _, out = run(tmp_path, arms=arms, clock=clock)
    assert summary["result"] == "completed", summary["reason"]
    first = summary["warm_ups"][0]
    assert first["arm"] == "left" and len(first["hiccups"]) == 1
    assert "paused" in first["hiccups"][0]["why"]
    assert first["s"] >= warmup_s + first["hiccups"][0]["t"] - 1e-9  # steady for warmup_s after it
    held = arms["left"].commands("stream")[: int(warmup_s * 100)]
    assert all(q == list(HOME) for _, q in held)  # nothing moved while warming up
    assert [e["event"] for e in rows(out, "events")].count("warm_up") == len(summary["warm_ups"])


@pytest.mark.parametrize(
    "fault",
    ["CAN send failed", "can0 tx_dropped rose by 1", "publish failed", "2 targets clipped"],
)
def test_a_sticky_fault_stops_warmup_before_the_next_target(tmp_path, fault):
    clock = FakeClock()

    class FaultyLink(SimArm):
        def comm_problem(self):
            if self.commands("stream"):
                return fault
            return None

    arms = {"left": FaultyLink(clock), "right": SimArm(clock)}
    summary, _, _, out = run(tmp_path, arms=arms, clock=clock)
    assert summary["result"] == "stopped"
    assert summary["reason"] == f"left: {fault}"
    assert len(arms["left"].commands("stream")) == 1
    assert arms["left"].commands("leave")
    assert summary["warm_ups"][0]["hiccups"] == []
    assert summary["warm_ups"] == [e for e in rows(out, "events") if e["event"] == "warm_up"]


def test_a_late_command_restarts_warmup_then_recovers(tmp_path):
    clock = FakeClock()

    class LateOnce(SimArm):
        def comm_problem(self):
            if len(self.commands("stream")) == 1:
                return CommandDelay("targets not sent for 0.120 s")
            return None

    arms = {"left": LateOnce(clock), "right": SimArm(clock)}
    summary, *_ = run(tmp_path, arms=arms, clock=clock)
    assert summary["result"] == "completed"
    assert summary["warm_ups"][0]["hiccups"][0]["why"] == "left: targets not sent for 0.120 s"


def test_a_link_that_never_runs_steadily_stops_while_warming_up(tmp_path):
    clock = FakeClock()

    class Stuttering(SimArm):
        def send_stream(self, q):
            super().send_stream(q)
            if len(self.commands("stream")) % 50 == 0:
                clock.t += 0.2  # every half second: never a steady second

    arms = {"left": Stuttering(clock), "right": SimArm(clock)}
    summary, arms, _, out = run(tmp_path, arms=arms, clock=clock)
    assert summary["result"] == "stopped" and "did not run steadily" in summary["reason"]
    assert summary["warm_ups"] == [e for e in rows(out, "events") if e["event"] == "warm_up"]
    hiccups = summary["warm_ups"][0]["hiccups"]
    assert hiccups and all("control loop paused" in hiccup["why"] for hiccup in hiccups)
    assert all(q == list(HOME) for _, q in arms["left"].commands("stream"))
    assert arms["left"].commands("leave")  # and left the stream, holding where it was


def test_without_a_warm_up_an_early_stall_stops_the_stream(tmp_path):
    clock = FakeClock()

    class EarlyStall(SimArm):
        def send_stream(self, q):
            super().send_stream(q)
            if len(self.commands("stream")) == 40:
                clock.t += 0.33

    arms = {"left": EarlyStall(clock), "right": SimArm(clock)}
    cfg = jm.MotionConfig(warmup_s=0.0)
    summary, *_ = run(tmp_path, cfg=cfg, arms=arms, clock=clock)
    assert summary["result"] == "stopped" and "paused" in summary["reason"]
    assert summary["warm_ups"] == []


def test_a_stop_file_holds_the_arm(tmp_path):
    clock = FakeClock()
    stop = tmp_path / "STOP"

    class Touching(SimArm):
        def send_stream(self, q):
            super().send_stream(q)
            if len(self.commands("stream")) == 300:
                stop.touch()

    arms = {"left": Touching(clock), "right": SimArm(clock)}
    summary, *_ = run(tmp_path, arms=arms, clock=clock, stop_file=stop)
    assert summary["result"] == "stopped" and summary["reason"] == "stop file present"


def test_an_arm_off_its_start_is_refused_before_any_command(tmp_path):
    clock = FakeClock()
    arms = {"left": SimArm(clock, [D(1.5)] + [0.0] * 5), "right": SimArm(clock)}
    summary, arms, _, _ = run(tmp_path, arms=arms, clock=clock)
    assert summary["result"] == "refused" and "from the start" in summary["reason"]
    assert arms["left"].log == [] and arms["right"].log == []


def test_a_wider_start_tolerance_runs_from_where_the_arm_rests(tmp_path):
    clock = FakeClock()
    arms = {"left": SimArm(clock, [0.0] * 4 + [D(1.5), 0.0]), "right": SimArm(clock)}
    cfg = jm.MotionConfig(start_tolerance_deg=2.0)
    summary, *_ = run(tmp_path, cfg=cfg, arms=arms, clock=clock)
    assert summary["result"] == "completed", summary["reason"]
    with pytest.raises(ValueError, match="start_tolerance_deg"):
        jm.MotionConfig(start_tolerance_deg=2.5)


def test_staged_runs_go_out_and_back_and_the_probe_is_tiny():
    out = jm.staged(HOME, route(), 2)
    assert [w["kind"] for w in out] == ["lift", "view", "retrace", "home"]
    assert out[1]["stop"] and not out[2]["stop"] and out[-1]["q_rad"] == HOME
    probe = jm.probe_route(HOME)
    assert [round(math.degrees(w["q_rad"][0]), 6) for w in probe] == [5.0, -5.0, 0.0]
    assert all(w["q_rad"][1:] == HOME[1:] for w in probe)


def test_a_stopped_run_retreats_from_its_held_pose_along_its_moves_to_home(tmp_path):
    clock = FakeClock()
    stop = tmp_path / "STOP"

    class Touching(SimArm):
        def send_stream(self, q):
            super().send_stream(q)
            if len(self.commands("stream")) == 800:  # inside the second move (lift to V1)
                stop.touch()

    arms = {"left": Touching(clock), "right": SimArm(clock)}
    summary, arms, _, _ = run(tmp_path, arms=arms, clock=clock, stop_file=stop)
    where, held = summary["stopped_at"], summary["hold"]["q"]
    assert summary["result"] == "stopped" and where["arm"] == "left" and where["leg"] == 2
    start, back = jm.retreat_route(where, held)
    assert [w["kind"] for w in back] == ["retrace", "home"] and back[0]["q_rad"] == LIFT
    stop.unlink()
    clock2 = FakeClock(clock.t)
    arms2 = {"left": SimArm(clock2, held), "right": SimArm(clock2)}
    log = jm.RunLog(tmp_path / "retreat")
    retreat = jm.Executor(arms2, jm.MotionConfig(), log, clock=clock2, sleep=clock2.sleep).run(
        None, ["left"], routes={"left": (start, back)}
    )
    log.close(retreat)
    assert retreat["result"] == "completed", retreat["reason"]
    assert retreat["retreat"] and jm.span_deg(arms2["left"].read().q, HOME) <= 0.3
    with pytest.raises(ValueError, match="no move to retrace"):
        jm.retreat_route({"points": [HOME], "leg": None, "phase": "leave"}, HOME)


# -- any number of joints, no vendor code ----------------------------------------------------
def test_a_seven_joint_arm_runs_its_tour_and_a_joint_count_mismatch_is_refused(tmp_path):
    limits = [*PIPER_LIMITS, (-1.0, 1.0)]
    route7 = [{**w, "q_rad": [*w["q_rad"], 0.2 if w["kind"] == "view" else 0.0]} for w in route()]
    plan7 = {"spec": jm.TOUR_SPEC, "arms": {"left": {"start_rad": [0.0] * 7, "route": route7}}}
    clock = FakeClock()
    arms = {s: SimArm(clock, [0.0] * 7, limits=limits) for s in ("left", "right")}
    log = jm.RunLog(tmp_path / "seven")
    summary = jm.Executor(arms, jm.MotionConfig(), log, clock=clock, sleep=clock.sleep).run(
        plan7, ["left"]
    )
    log.close(summary)
    assert summary["result"] == "completed", summary["reason"]
    sent = [q for _, q in arms["left"].commands("stream")]
    assert all(len(q) == 7 for q in sent) and max(q[6] for q in sent) == pytest.approx(0.2)
    clock = FakeClock()
    arms = {s: SimArm(clock, [0.0] * 7, limits=limits) for s in ("left", "right")}
    log = jm.RunLog(tmp_path / "mismatch")
    refused = jm.Executor(arms, jm.MotionConfig(), log, clock=clock, sleep=clock.sleep).run(
        plan(), ["left"]
    )
    log.close(refused)
    assert refused["result"] == "refused" and "6 joints; the arm has 7" in refused["reason"]
    assert arms["left"].log == []  # nothing was sent


def test_tours_are_checked_for_their_joints_and_capture_stops(tmp_path):
    path = tmp_path / "plan.json"
    good = {**plan(), "joints": [f"joint{j}" for j in range(1, 7)]}
    good["arms"]["left"]["route"][1].update(id="L-V01", capture="holdout")
    path.write_text(json.dumps(good))
    assert jm.load_tour(path)["arms"]["left"]["route"][1]["capture"] == "holdout"
    for change, message in (
        (lambda p: p["joints"].append("joint7"), "invalid pose"),
        (lambda p: p["arms"]["left"]["route"][1].update(capture="calib"), "capture stop"),
        (lambda p: p["arms"]["left"]["route"][1].pop("id"), "capture stop"),
        (lambda p: p["arms"]["left"]["route"][0].update(capture="fit", id="x"), "capture stop"),
    ):
        bad = json.loads(json.dumps(good))
        change(bad)
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=message):
            jm.load_tour(path)
    staged = jm.staged(HOME, good["arms"]["left"]["route"], 3)
    assert all("capture" not in w for w in staged if w["kind"] == "retrace")


def test_the_executor_needs_no_vendor_driver_sdk_or_camera_library():
    probe = (
        "import sys\n"
        "import r2s2r.real2sim.capture.js_motion, r2s2r.real2sim.capture.capture\n"
        "import r2s2r.hardware.sim_arm, r2s2r.real2sim.capture.sim_cameras\n"
        "names = ('pyAgxArm', 'r2s2r.hardware.piper', 'cv2', 'pyrealsense2')\n"
        "print(','.join(n for n in names if n in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_home_route_and_continuous_route_and_named_config_errors(tmp_path):
    # Named field errors from MotionConfig.__post_init__
    with pytest.raises(ValueError, match=r"outside its safe range.*speed_percent"):
        jm.MotionConfig(speed_percent=0.0)
    with pytest.raises(ValueError, match=r"outside its safe range.*capture_tries"):
        jm.MotionConfig(capture_tries=0)

    # home_route: within max_span_deg succeeds; beyond raises ValueError
    off = [D(8.0), D(-4.0), 0.0, 0.0, 0.0, 0.0]
    start, back = jm.home_route(off, HOME, max_span_deg=15.0)
    assert (
        start == off and len(back) == 1 and back[0]["kind"] == "home" and back[0]["q_rad"] == HOME
    )
    with pytest.raises(ValueError, match=r"20\.00 deg from home \(limit 15\.00 deg\)"):
        jm.home_route([D(20.0)] + [0.0] * 5, HOME, max_span_deg=15.0)

    # continuous_route prepends the +-5 deg J1 probe onto the tour
    cont = jm.continuous_route(HOME, route())
    assert [w["kind"] for w in cont[:3]] == ["probe", "probe", "home"]
    assert [w["kind"] for w in cont[3:]] == [w["kind"] for w in route()]

    # Executor executes continuous mode cleanly end to end
    clock = FakeClock()
    arms = {s: SimArm(clock) for s in ("left", "right")}
    log = jm.RunLog(tmp_path / "cont")
    summary = jm.Executor(arms, jm.MotionConfig(), log, clock=clock, sleep=clock.sleep).run(
        plan(), ["left"], continuous=True
    )
    log.close(summary)
    assert summary["result"] == "completed", summary["reason"]
    assert summary["continuous"] is True
    assert len(rows(tmp_path / "cont", "legs")) == 3 + len(route())
