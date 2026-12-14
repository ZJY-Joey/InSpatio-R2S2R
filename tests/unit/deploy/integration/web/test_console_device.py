"""The web console distinguishes observation from hardware motion capability."""

import json
from types import SimpleNamespace

import pytest

from r2s2r.deploy.runtime.app.handlers.device import update_collection_follow, update_device_home
from r2s2r.deploy.runtime.app.state import SessionMode, SessionStatus
from r2s2r.deploy.station import run as app


def test_device_profile_rejects_unverified_motion_before_enqueue(console):
    reason = "Piper motion has not passed verification."
    console.config.transport.real_commands_disabled_reason = reason
    console.config.transport.device_status_topic = "/inspatio/piper/status"
    console.config.console.initial_tab = "device"

    config = console.get("/api/config").json
    assert config["initial_tab"] == "device"
    assert config["device_enabled"]
    assert "real" not in config["modes"]
    assert not config["manual_capable"]

    for path, body in (
        ("/api/select_mode", {"mode": "real"}),
        ("/api/collect_home", {}),
        ("/api/init_move", {}),
        ("/api/manual_send", {}),
        ("/api/reset", {}),
    ):
        response = console.post(path, body)
        assert (response.status, response.json["error"]) == (409, reason)

    console.session.mode = SessionMode.REAL
    for path in ("/api/run", "/api/setup", "/api/warmup", "/api/eval_start"):
        assert console.post(path).status == 409
    assert console.runtime.current_clip_id is None
    assert not console.session.manual_publish_active

    commands = console.runtime.command_queue
    assert commands is not None and commands.empty()
    commands.put("web:select_mode:step")
    console.pump()
    assert console.session.mode == SessionMode.REAL
    assert console.status()["last_error"] == reason
    assert console.do("/api/tab_switch", {"tab": "device"}).status == 200
    assert console.do("/api/select_mode", {"mode": "sim"}).status == 200
    assert console.session.mode == SessionMode.SIM


@pytest.fixture
def home_adapter(console, monkeypatch):
    console.config.transport.device_cycle = True
    console.config.transport.device_service_namespace = "/test/device"
    console.config.transport.real_commands_disabled_reason = "Generic motion locked"
    report = dict(phase="following", operations=["home_all", "stop"])
    calls = []

    def op(name):
        calls.append(name)
        if name == "stop":
            if report.get("reject_stop"):
                raise RuntimeError("stop rejected")
            return json.dumps(dict(phase="connected", hold=dict(state="requested", started_ns=41)))
        assert name == "home_all"
        return json.dumps(dict(phase="homing", home=dict(id=42, state="homing")))

    monkeypatch.setattr(
        console.runtime.transport,
        "device_status",
        lambda: {
            "connection": "live",
            "report": report,
        },
        raising=False,
    )
    monkeypatch.setattr(console.runtime.transport, "device_operation", op, raising=False)
    return report, calls


@pytest.mark.parametrize(
    ("intent", "handler"), [("accept", "collect_stop"), ("cancel", "collect_cancel")]
)
def test_explicit_collection_end_waits_for_current_home_feedback(
    console, home_adapter, monkeypatch, intent, handler
):
    report, calls = home_adapter
    console.session.mode = SessionMode.COLLECT
    console.session.status = SessionStatus.RUNNING
    console.runtime.collection_teleop_armed = True
    episode = SimpleNamespace(has_active_episode=True)
    console.runtime.episode_logger = episode

    def close_episode(*_):
        calls.append(intent)
        episode.has_active_episode = False

    def stop_input(*_):
        calls.append("input off")
        assert not console.runtime.collection_teleop_armed

    monkeypatch.setattr(app, handler, close_episode)
    monkeypatch.setattr(app, "collect_stop_teleop", stop_input)
    for _ in range(2):
        assert console.do("/api/operator_action", {"intent": intent}).status == 200
    assert calls == [intent, "input off", "stop"]
    assert console.runtime.device_home_cycle["state"] == "stopping"

    report.update(phase="connected", hold=dict(state="feedback_stable", started_ns=40))
    update_device_home(console.runtime)
    assert calls[-1] == "stop"
    report["hold"]["started_ns"] = 41
    update_device_home(console.runtime)
    assert calls[-1] == "home_all"
    assert console.runtime.device_home_cycle["state"] == "homing"
    assert console.do("/api/operator_action", {"intent": "start"}).status == 200
    assert "before starting a recording" in console.session.last_error

    report["home"] = dict(id=39, state="confirmed")
    update_device_home(console.runtime)
    assert console.runtime.device_home_cycle["state"] == "homing"
    report["home"] = dict(id=42, state="completed", reason="both followers verified at home")
    update_device_home(console.runtime)
    assert console.runtime.device_home_cycle == {
        "state": "completed",
        "reason": "both followers verified at home",
    }
    assert calls == [intent, "input off", "stop", "home_all"]
    assert not console.runtime.collection_teleop_armed
    console.runtime.episode_logger = None


@pytest.mark.parametrize("fault", ["freeze", "input", "adapter", "motion_off", "tab_switch"])
def test_collection_never_homes_after_cleanup_failure_or_plain_stop(
    console, home_adapter, monkeypatch, fault
):
    report, calls = home_adapter
    console.session.mode = SessionMode.COLLECT
    console.session.status = SessionStatus.RUNNING
    console.runtime.collection_teleop_active = True
    console.runtime.episode_logger = episode = SimpleNamespace(has_active_episode=True)

    def freeze(*_):
        if fault == "freeze":
            raise RuntimeError("freeze failed")
        episode.has_active_episode = False

    def stop_input(*_):
        if fault == "input":
            raise RuntimeError("cleanup failed")

    report["reject_stop"] = fault == "adapter"
    monkeypatch.setattr(app, "collect_stop", freeze)
    monkeypatch.setattr(app, "collect_stop_teleop", stop_input)
    if fault == "motion_off":
        assert console.do("/api/collect_arm", {"enabled": False}).status == 200
        assert console.runtime.device_home_cycle is None
    elif fault == "tab_switch":
        monkeypatch.setattr(app, "end_episode", lambda *_: None)
        assert console.do("/api/tab_switch", {"tab": "device"}).status == 200
        assert console.runtime.device_home_cycle is None
    else:
        assert console.do("/api/collect_stop").status == 200
        assert console.runtime.device_home_cycle["state"] == "failed"
    assert calls == ["stop"]
    console.runtime.episode_logger = None


def test_cancel_pending_auto_home_never_starts_move(console, home_adapter):
    report, calls = home_adapter
    app.request_home_after_episode(console.runtime)
    assert console.runtime.device_home_cycle["state"] == "stopping"
    assert console.do("/api/collect_home_stop").status == 200
    assert console.runtime.device_home_cycle["state"] == "stopped"
    report.update(phase="connected", hold=dict(state="feedback_stable", started_ns=41))
    update_device_home(console.runtime)
    assert calls == ["stop"]


@pytest.mark.parametrize("phase", ["following", "homing"])
def test_global_stop_blocks_pending_home_and_requires_explicit_prepare(
    console, home_adapter, monkeypatch, phase
):
    report, calls = home_adapter
    app.request_home_after_episode(console.runtime)
    assert console.runtime.device_home_cycle["state"] == "stopping"
    report["phase"] = phase

    def operation(name):
        calls.append(name)
        if name == "prepare":
            return json.dumps(dict(phase="preparing"))
        assert name == "stop_motion"
        return json.dumps(dict(phase="connected", hold=dict(state="requested", started_ns=44)))

    monkeypatch.setattr(console.runtime.transport, "device_operation", operation)
    console.runtime.collection_teleop_armed = True
    response = console.post("/api/device_stop")
    assert response.status == 200 and response.json["hold"]["state"] == "requested"
    assert not console.runtime.collection_teleop_armed
    assert console.runtime.device_home_cycle["state"] == "stopped"
    assert console.status()["device_stop_latched"]
    report.update(phase="connected", hold=dict(state="feedback_stable", started_ns=41))
    update_device_home(console.runtime)
    app.request_home_after_episode(console.runtime)
    assert console.post("/api/collect_home").status == 409
    assert console.post("/api/device_operation", {"operation": "start"}).status == 409
    assert calls == ["stop", "stop_motion"]
    assert console.post("/api/device_operation", {"operation": "prepare"}).status == 200
    assert not console.status()["device_stop_latched"]


def test_global_stop_keeps_auto_home_locked_when_ack_fails(console, home_adapter, monkeypatch):
    report, calls = home_adapter
    app.request_home_after_episode(console.runtime)

    def stop(name):
        calls.append(name)
        raise RuntimeError("service not reachable")

    monkeypatch.setattr(console.runtime.transport, "device_operation", stop)
    response = console.post("/api/device_stop")
    assert response.status == 409 and response.json["error"] == "service not reachable"
    report.update(phase="connected", hold=dict(state="feedback_stable", started_ns=41))
    update_device_home(console.runtime)
    assert console.runtime.device_stop_latched
    assert calls == ["stop", "stop_motion"]


@pytest.mark.parametrize("path", ["/api/collect_home", "/api/device_operation"])
def test_device_and_collect_share_homing_and_capability_gate(console, home_adapter, path):
    report, calls = home_adapter
    report.update(phase="connected", operations=[])
    assert console.do(path, {"operation": "home_all"}).status == 409
    assert calls == []
    report["operations"] = ["home_all", "stop"]
    assert console.do(path, {"operation": "home_all"}).status == 200
    assert calls == ["home_all"]
    assert console.status()["device_home_cycle"]["state"] == "homing"
    assert console.do(path, {"operation": "home_all"}).status == 200
    assert calls == ["home_all"]


def test_global_home_rejects_busy_or_stale_device(console, home_adapter, monkeypatch):
    report, calls = home_adapter
    path = "/api/collect_home"
    assert console.post(path).json["error"] == "Stop following before homing"
    report.update(phase="connected", hold=dict(state="requested"))
    assert console.post(path).json["error"] == "Device not ready for homing"

    report["hold"]["state"] = "feedback_stable"
    console.runtime.collection_teleop_armed = True
    blocked = "Stop the active operation before homing"
    assert console.status()["device_home_block_reason"] == blocked
    console.runtime.collection_teleop_armed = False
    console.runtime.episode_logger = SimpleNamespace(has_active_episode=True)
    for route in (path, "/api/device_operation"):
        response = console.post(route, {"operation": "home_all"})
        assert response.status == 409
        assert response.json["error"] == blocked
    console.runtime.episode_logger = None

    monkeypatch.setattr(
        console.runtime.transport,
        "device_status",
        lambda: {"connection": "stale", "report": report},
    )
    assert console.post(path).json["error"] == "No live device status"
    assert console.runtime.command_queue.empty()
    assert calls == []


def test_teaching_record_requires_live_follow_capability(console, home_adapter, monkeypatch):
    report, _ = home_adapter
    console.session.mode = SessionMode.COLLECT
    console.session.status = SessionStatus.READY
    console.runtime.collection_teleop_armed = True
    starts = []
    monkeypatch.setattr(app, "collect_start", lambda *_: starts.append(True))

    teach = ["start", "stop"]
    teach_and_home = [*teach, "home_all"]
    confirmed = dict(id=42, state="confirmed")
    for phase, operations, home, expected in (
        (
            "connected",
            ["connect", "disconnect"],
            None,
            "Leader following is unavailable on this adapter",
        ),
        (
            "following",
            teach,
            None,
            "Recording requires HOME ALL, which is unavailable on this adapter",
        ),
        ("following", teach_and_home, None, "Complete HOME ALL before starting a recording"),
        ("ready", teach_and_home, confirmed, "Turn on MOTION to start following before recording"),
        ("following", teach_and_home, dict(id=42, state="completed"), ""),
    ):
        report.update(phase=phase, operations=operations, home=home)
        assert console.status()["device_collection_block_reason"] == expected
        console.do("/api/operator_action", {"intent": "start"})
        if expected:
            assert console.session.last_error == expected
            assert not starts
    assert starts == [True]

    # The adapter can still report following during the stop round trip.
    console.runtime.device_stop_latched = True
    expected = "Global stop is latched; prepare and start following in Device"
    assert console.status()["device_collection_block_reason"] == expected
    console.do("/api/operator_action", {"intent": "start"})
    assert console.session.last_error == expected
    assert starts == [True]


@pytest.fixture
def teaching_adapter(console, home_adapter, monkeypatch):
    report, calls = home_adapter
    report.update(
        phase="connected",
        monotonic_ns=1,
        operations=["prepare", "start", "stop", "stop_motion", "home_all"],
        home=dict(id=42, state="completed"),
    )

    def op(name, *, before_send=None):
        if before_send:
            before_send()
        calls.append(name)
        if name == "prepare":
            return json.dumps(dict(phase="preparing"))
        if name == "start":
            if report.get("reject_start"):
                raise RuntimeError("follower status changed")
            report.update(phase="following", monotonic_ns=3)
            return json.dumps(dict(phase="following"))
        assert name in {"stop", "stop_motion"}
        report.update(phase="connected", hold=dict(state="requested", started_ns=44))
        return json.dumps(report)

    monkeypatch.setattr(console.runtime.transport, "device_operation", op)
    monkeypatch.setattr(console.runtime.transport, "supports_collection", lambda: True)
    return report, calls


def test_collect_motion_starts_without_recording(console, teaching_adapter):
    report, calls = teaching_adapter
    assert console.do("/api/collect_arm", {"enabled": True}).status == 200
    assert console.status()["device_follow_pending"]
    update_collection_follow(console.config, console.runtime, console.session)
    assert calls == ["prepare"]
    assert not console.status()["collection_teleop_armed"]

    report.update(phase="ready", monotonic_ns=2)
    update_collection_follow(console.config, console.runtime, console.session)
    assert calls == ["prepare", "start"]
    assert console.status()["collection_teleop_armed"]
    assert not console.status()["device_follow_pending"]
    assert console.session.status is SessionStatus.READY
    assert not console.status()["device_collection_block_reason"]

    console.do("/api/collect_arm", {"enabled": False})
    assert calls == ["prepare", "start", "stop"]
    assert not console.status()["collection_teleop_armed"]
    assert console.runtime.device_home_cycle is None


@pytest.mark.parametrize("cancel", ["lock", "switch_tab", "global_stop"])
def test_collect_motion_prepare_can_be_cancelled(console, teaching_adapter, cancel):
    report, calls = teaching_adapter
    console.do("/api/collect_arm", {"enabled": True})
    if cancel == "lock":
        console.do("/api/collect_arm", {"enabled": False})
    elif cancel == "switch_tab":
        console.do("/api/tab_switch", {"tab": "debug"})
    else:
        assert console.post("/api/device_stop").status == 200
    report.update(phase="ready", monotonic_ns=2)
    update_collection_follow(console.config, console.runtime, console.session)
    assert calls == ["prepare", "stop_motion" if cancel == "global_stop" else "stop"]
    assert not console.status()["device_follow_pending"]
    assert not console.status()["collection_teleop_armed"]


def test_collect_motion_reports_start_rejection_and_releases_input(console, teaching_adapter):
    report, calls = teaching_adapter
    report.update(phase="not_ready", reason="old failure", reject_start=True)
    console.do("/api/collect_arm", {"enabled": True})
    update_collection_follow(console.config, console.runtime, console.session)
    assert console.status()["device_follow_pending"]
    report.update(phase="ready", monotonic_ns=2)
    update_collection_follow(console.config, console.runtime, console.session)
    assert calls == ["prepare", "start", "stop"]
    assert "follower status changed" in console.session.last_error
    assert not console.status()["device_follow_pending"]
    assert not console.runtime.collection_teleop_active


@pytest.fixture
def station_adapter(console, monkeypatch):
    """One adapter offering both leader following and policy control."""
    console.config.transport.device_cycle = True
    console.config.transport.device_service_namespace = "/test/device"
    report = dict(
        phase="ready",
        operations=["prepare", "start", "start_command", "stop", "stop_motion", "home_all"],
        home=dict(state="completed"),
    )
    calls = []

    def op(name, **_):
        calls.append(name)
        if name in ("stop", "stop_motion"):
            report.update(phase="connected", source=None)
            return json.dumps(dict(phase="connected", hold=dict(state="requested", started_ns=7)))
        return json.dumps(dict(phase=report["phase"]))

    monkeypatch.setattr(
        console.runtime.transport,
        "device_status",
        lambda: {"connection": "live", "report": report, "stop_available": True},
        raising=False,
    )
    monkeypatch.setattr(console.runtime.transport, "device_operation", op, raising=False)
    return report, calls


def test_real_policy_run_requires_the_adapter_to_follow_policy_commands(console, station_adapter):
    from r2s2r.deploy.runtime.app.handlers.device import policy_run_block_reason

    report, _ = station_adapter
    session = console.session
    session.mode = SessionMode.REAL
    for phase, source in (("ready", None), ("following", "leader")):
        report.update(phase=phase, source=source)
        reason = policy_run_block_reason(console.config, console.runtime, session, "web:run")
        assert reason == "Press POLICY CONTROL in Device before a REAL run"
    report.update(phase="following", source="command")
    assert policy_run_block_reason(console.config, console.runtime, session, "web:run") == ""
    # Setup only publishes the home pose; the adapter ignores it without authorization.
    report.update(phase="ready", source=None)
    assert policy_run_block_reason(console.config, console.runtime, session, "web:setup") == ""
    session.mode = SessionMode.SIM
    assert policy_run_block_reason(console.config, console.runtime, session, "web:run") == ""

    session.mode = SessionMode.REAL
    console.runtime.command_queue.put("web:run")
    console.pump()
    assert console.status()["last_error"] == "Press POLICY CONTROL in Device before a REAL run"


def test_a_real_run_stops_when_the_adapter_leaves_command_following():
    from r2s2r.deploy.runtime.app.handlers.device import policy_control_lost_reason
    from r2s2r.deploy.runtime.app.state import SessionState
    from r2s2r.deploy.runtime.config import ConfigDict

    config = ConfigDict(transport=ConfigDict(device_cycle=True))
    session = SessionState(mode=SessionMode.REAL)
    following = {"phase": "following", "source": "command"}
    assert policy_control_lost_reason(config, session, following) == ""
    revoked = {"phase": "connected", "last_follow_fault": "left_follower lags 12 deg"}
    assert policy_control_lost_reason(config, session, revoked) == (
        "The adapter stopped following policy commands (left_follower lags 12 deg); "
        "press POLICY CONTROL again"
    )
    # No live status at all (stale or lost) also ends the run.
    assert policy_control_lost_reason(config, session, {})
    # SIM runs and robots without a device adapter never depend on it.
    assert policy_control_lost_reason(config, SessionState(mode=SessionMode.SIM), {}) == ""
    assert policy_control_lost_reason(ConfigDict(), session, {}) == ""


def test_collection_refuses_while_the_adapter_follows_policy_commands(console, station_adapter):
    from r2s2r.deploy.runtime.app.handlers.device import device_collection_block_reason

    report, _ = station_adapter
    report.update(phase="following", source="command")
    assert device_collection_block_reason(console.runtime, report) == (
        "Policy control is active; stop it in Device before collecting"
    )
    report.update(source="leader")
    assert device_collection_block_reason(console.runtime, report) == ""


def test_device_page_cannot_stop_a_following_session_that_collect_owns(console, station_adapter):
    report, calls = station_adapter
    report.update(phase="following", source="leader")
    console.runtime.collection_teleop_armed = True
    for operation in ("stop", "disconnect", "start_command"):
        response = console.post("/api/device_operation", {"operation": operation})
        assert (response.status, response.json["error"]) == (
            409,
            "Turn MOTION off in Collect first",
        )
    assert calls == []


def test_global_stop_also_halts_a_running_policy_run(console, station_adapter):
    report, calls = station_adapter
    report.update(phase="following", source="command")
    console.session.status = SessionStatus.RUNNING
    assert console.post("/api/device_stop").status == 200
    assert calls == ["stop_motion"]
    assert console.runtime.device_stop_latched
    assert console.runtime.command_queue.get_nowait() == "web:halt"


@pytest.mark.parametrize(
    ("tab", "revoked"),
    [("debug", False), ("eval", False), ("device", False), ("collect", True), ("manual", True)],
)
def test_tabs_that_drive_the_arms_otherwise_revoke_policy_control(
    console, station_adapter, tab, revoked
):
    report, calls = station_adapter
    report.update(phase="following", source="command")
    assert console.do("/api/tab_switch", {"tab": tab}).status == 200
    assert ("stop" in calls) is revoked


def test_station_console_opens_real_and_explains_why_manual_send_is_unavailable(console):
    reason = "manual joint control is not wired yet"
    console.config.console.default_mode = "real"
    console.config.console.manual_unavailable_reason = reason
    config = console.get("/api/config").json
    assert config["default_mode"] == "real"
    assert config["manual_unavailable_reason"] == reason and not config["manual_capable"]
    response = console.post("/api/manual_send")
    assert (response.status, response.json["error"]) == (409, reason)
    status = console.get("/api/status").json
    assert status["server_started"] == console.get("/api/status").json["server_started"]
