# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""InSpatio-side control of a device adapter: status, stop latch, homing and following.

The adapter (a separate hardware node) owns the arms. InSpatio only reads its status
report and calls its services through ``transport.device_operation``; the wire
contract is in ``transport/device_contract.py`` and ``docs/deploy/device-adapter.md``.

All InSpatio-side device state lives in five ``RuntimeState.device_*`` fields and is
changed only in this module. Every change and every adapter request is logged
with the ``[DEVICE]`` prefix, so ``grep -F '[DEVICE]'`` on the InSpatio log gives
the full sequence of what was asked, what the adapter answered and why a
request was refused.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable

from r2s2r.deploy.runtime.app.handlers.recording import collect_stop_teleop
from r2s2r.deploy.runtime.app.handlers.teleop import activate_teleop
from r2s2r.deploy.runtime.app.state import (
    DeviceFollowRequest,
    RuntimeState,
    SessionMode,
    SessionState,
    SessionStatus,
)
from r2s2r.deploy.runtime.config import ConfigDict

logger = logging.getLogger(__name__)

_PENDING = {"stopping", "homing"}
_COMPLETE = {"confirmed", "completed"}


# Verbs that execute a policy on the arms in REAL/STEP mode (DEBUG and EVAL).
_POLICY_RUN_VERBS = frozenset({"s", "step", "run", "start", "step_infer"})


def device_cycle_enabled(config: ConfigDict) -> bool:
    """True when arm motion goes through the adapter (``transport.device_cycle``).

    Collect MOTION starts leader following, END/CANCEL home the arms, and a REAL
    policy run requires the adapter to be following policy commands.
    """
    return bool((config.get("transport") or {}).get("device_cycle"))


def following_source(report: dict) -> str:
    """ "leader", "command" or "" when the adapter is not following."""
    if report.get("phase") != "following":
        return ""
    return str(report.get("source") or "leader")


def policy_run_block_reason(
    config: ConfigDict, runtime: RuntimeState, session: SessionState, command: str
) -> str:
    """Why a policy-executing command may not run now ("" when it may)."""
    verb = command.removeprefix("web:").partition(":")[0].strip().lower()
    if verb not in _POLICY_RUN_VERBS:
        return ""
    eval_mode = str((config.get("eval") or {}).get("cli_mode") or "")
    real = session.mode in (SessionMode.REAL, SessionMode.STEP) or (
        verb == "start" and eval_mode in ("real", "step")
    )
    if not real:
        return ""
    if runtime.device_stop_latched:
        return "Global stop is latched; PREPARE and POLICY CONTROL in Device first"
    if following_source(device_report(runtime)) != "command":
        return "Press POLICY CONTROL in Device before a REAL run"
    return ""


def policy_control_lost_reason(config: ConfigDict, session: SessionState, report: dict) -> str:
    """Why a running REAL policy must stop: the adapter left command following ("" if not).

    The adapter revokes following on its own after a tracking fault or a stale status;
    from then on it ignores InSpatio's targets, so the run would only record a fiction.
    """
    if session.mode is not SessionMode.REAL or not device_cycle_enabled(config):
        return ""
    if following_source(report) == "command":
        return ""
    fault = report.get("last_follow_fault")
    detail = f" ({fault})" if fault else ""
    return f"The adapter stopped following policy commands{detail}; press POLICY CONTROL again"


def _refuse(session: SessionState, reason: str) -> None:
    session.last_error = reason
    logger.warning("[DEVICE] refused: %s", reason)


def home_busy(runtime: RuntimeState) -> bool:
    return (getattr(runtime, "device_home_cycle", None) or {}).get("state") in _PENDING


def device_report(runtime: RuntimeState) -> dict:
    reader = getattr(runtime.transport, "device_status", None)
    status = (reader() if reader else None) or {}
    return (status.get("report") or {}) if status.get("connection") == "live" else {}


def device_collection_block_reason(
    runtime: RuntimeState, report: dict, *, for_follow: bool = False
) -> str:
    if runtime.device_stop_latched:
        return "Global stop is latched; prepare and start following in Device"
    if home_busy(runtime) or report.get("phase") == "homing":
        return "Wait for homing to finish before starting a recording"
    if not report:
        return "No live device status"
    if following_source(report) == "command":
        return "Policy control is active; stop it in Device before collecting"
    operations = report.get("operations", ())
    if "start" not in operations:
        return "Leader following is unavailable on this adapter"
    if "home_all" not in operations:
        return "Recording requires HOME ALL, which is unavailable on this adapter"
    cycle = getattr(runtime, "device_home_cycle", None) or {}
    if (
        cycle.get("state") in {"failed", "stopped", "unavailable"}
        or (report.get("home") or {}).get("state") not in _COMPLETE
    ):
        return "Complete HOME ALL before starting a recording"
    if not for_follow and runtime.device_follow_pending is not None:
        return "Waiting for the adapter to start following"
    if not for_follow and report.get("phase") != "following":
        return "Turn on MOTION to start following before recording"
    return ""


def request_device_operation(
    runtime: RuntimeState, name: str, *, before_send: Callable[[], None] | None = None
) -> dict:
    request = getattr(runtime.transport, "device_operation", None)
    if request is None or name not in device_report(runtime).get("operations", ()):
        raise RuntimeError(f"{name} is unavailable for the connected adapter")
    logger.info("[DEVICE] request %s", name)
    try:
        response = request(name, before_send=before_send) if before_send else request(name)
    except RuntimeError as error:
        logger.warning("[DEVICE] request %s failed: %s", name, error)
        raise
    try:
        ack = json.loads(response)
    except ValueError as error:
        raise RuntimeError(f"{name} returned no structured acknowledgement") from error
    if not isinstance(ack, dict):
        raise RuntimeError(f"{name} returned an invalid acknowledgement")
    logger.info("[DEVICE] request %s acknowledged: phase=%s", name, ack.get("phase"))
    return ack


def latch_device_stop(runtime: RuntimeState) -> None:
    """Record a global stop. The caller holds ``runtime.device_stop_lock``."""
    runtime.device_stop_generation += 1
    runtime.device_stop_latched = True
    runtime.collection_teleop_armed = False
    logger.warning("[DEVICE] global stop latched (generation %d)", runtime.device_stop_generation)


def clear_device_stop(runtime: RuntimeState, generation: int) -> None:
    """Release the stop latch after PREPARE unless another stop arrived since ``generation``."""
    with runtime.device_stop_lock:
        if generation != runtime.device_stop_generation:
            return
        if runtime.device_stop_latched:
            logger.info("[DEVICE] global stop cleared by PREPARE")
        runtime.device_stop_latched = False


def set_follow_pending(
    runtime: RuntimeState, request: DeviceFollowRequest | None, why: str
) -> None:
    if (getattr(runtime, "device_follow_pending", None) is None) != (request is None):
        logger.info("[DEVICE] follow startup %s: %s", "pending" if request else "cleared", why)
    runtime.device_follow_pending = request


def set_home_result(runtime: RuntimeState, state: str, reason: str, **details) -> None:
    previous = (getattr(runtime, "device_home_cycle", None) or {}).get("state", "idle")
    runtime.device_home_cycle = dict(state=state, reason=reason, **details)
    log = logger.warning if state in {"failed", "unavailable"} else logger.info
    log("[DEVICE] home %s -> %s: %s", previous, state, reason or "-")


def _request_home(runtime: RuntimeState) -> None:
    if runtime.device_stop_latched:
        return
    ack = request_device_operation(runtime, "home_all")
    if runtime.device_stop_latched:
        return  # The global stop owns the outcome of an in-flight HOME request.
    home = ack.get("home") or {}
    if ack.get("phase") != "homing" or home.get("state") != "homing" or home.get("id") is None:
        raise RuntimeError("adapter did not identify the homing job; check Device status")
    set_home_result(
        runtime, "homing", ack.get("reason", ""), id=home["id"], deadline=time.monotonic() + 45
    )


def manual_home_block_reason(runtime: RuntimeState, session: SessionState, report: dict) -> str:
    if runtime.device_stop_latched:
        return "Global stop is latched; prepare explicitly in Device"
    if not report:
        return "No live device status"
    if "home_all" not in report.get("operations", ()):
        return "HOME ALL is unavailable on this adapter"
    phase = report.get("phase")
    if phase == "following":
        return "Stop following before homing"
    if phase not in {"connected", "ready", "not_ready", "fault"} or (
        (report.get("hold") or {}).get("state") in {"requested", "failed"}
    ):
        return "Device not ready for homing"
    if (
        session.status is SessionStatus.RUNNING
        or bool(getattr(runtime.episode_logger, "has_active_episode", False))
        or runtime.device_follow_pending is not None
        or runtime.collection_teleop_armed
        or runtime.collection_teleop_active
        or bool(getattr(getattr(runtime, "teleop_execution", None), "active", False))
        or bool(getattr(runtime, "setup_stage", ""))
        or bool(getattr(runtime, "rollout_intervention_active", False))
        or session.manual_publish_active
    ):
        return "Stop the active operation before homing"
    return ""


def request_manual_home(runtime: RuntimeState, session: SessionState) -> None:
    report = device_report(runtime)
    if home_busy(runtime) or report.get("phase") == "homing":
        return
    if reason := manual_home_block_reason(runtime, session, report):
        _refuse(session, reason)
        return
    try:
        _request_home(runtime)
        session.last_error = ""
    except RuntimeError as error:
        set_home_result(runtime, "failed", str(error))


def stop_policy_control(runtime: RuntimeState, why: str) -> None:
    """Revoke a policy-command session, e.g. when the operator leaves DEBUG/EVAL."""
    if runtime.device_stop_latched or following_source(device_report(runtime)) != "command":
        return
    logger.info("[DEVICE] revoking policy control: %s", why)
    stop_device_follow(runtime, requested=True)


def stop_device_follow(runtime: RuntimeState, *, requested: bool = False) -> dict:
    """Revoke adapter following without disabling motors."""
    report = device_report(runtime)
    if not requested and report.get("phase") != "following":
        return report
    ack = request_device_operation(runtime, "stop")
    if ack.get("phase") != "connected":
        raise RuntimeError("adapter did not confirm following stopped")
    return ack


def request_home_after_episode(runtime: RuntimeState) -> None:
    if runtime.device_stop_latched:
        return
    try:
        report = stop_device_follow(runtime)
        if "home_all" not in device_report(runtime).get("operations", ()):
            set_home_result(runtime, "unavailable", "HOME ALL is unavailable on this adapter")
            return
        hold = report.get("hold") or {}
        if report.get("phase") not in {"connected", "ready"} or hold.get("state") == "failed":
            raise RuntimeError(report.get("reason") or "device is not ready for homing")
        if hold.get("state") == "requested":
            if not hold.get("started_ns"):
                raise RuntimeError("adapter did not identify the pending hold")
            set_home_result(
                runtime,
                "stopping",
                "Waiting for stable hold feedback",
                id=hold["started_ns"],
                deadline=time.monotonic() + 5,
            )
        else:
            _request_home(runtime)
    except RuntimeError as error:
        set_home_result(runtime, "failed", f"Automatic homing did not start: {error}")


def update_device_home(runtime: RuntimeState) -> None:
    if runtime.device_stop_latched:
        return
    cycle = getattr(runtime, "device_home_cycle", None)
    if not cycle or cycle["state"] not in _PENDING:
        return
    report = device_report(runtime)
    phase = report.get("phase")
    try:
        if time.monotonic() >= cycle["deadline"]:
            raise RuntimeError("feedback timed out; check Device status before retrying")
        if cycle["state"] == "stopping":
            hold = report.get("hold") or {}
            if hold.get("started_ns") == cycle["id"]:
                if phase == "connected" and hold.get("state") == "feedback_stable":
                    _request_home(runtime)
                elif hold.get("state") == "failed":
                    raise RuntimeError(hold.get("reason") or "hold feedback did not become stable")
        else:
            home = report.get("home") or {}
            if home.get("id") == cycle["id"]:
                state = home.get("state")
                if state in _COMPLETE or state in {"stopped", "failed"}:
                    set_home_result(runtime, state, home.get("reason", ""))
                    return
                reason = report.get("reason")
                if reason and reason != cycle["reason"]:
                    runtime.device_home_cycle = dict(cycle, reason=reason)
                    logger.info("[DEVICE] home %s: %s", cycle["state"], reason)
        if phase in {"fault", "disconnected"}:
            raise RuntimeError(report.get("reason") or f"device {phase}")
    except RuntimeError as error:
        set_home_result(runtime, "failed", str(error))


def cancel_device_home(runtime: RuntimeState) -> None:
    try:
        cycle = getattr(runtime, "device_home_cycle", None) or {}
        if cycle.get("state") == "homing" or device_report(runtime).get("phase") == "homing":
            ack = request_device_operation(runtime, "stop")
            if ack.get("phase") != "connected":
                raise RuntimeError("adapter did not confirm homing stopped")
        if home_busy(runtime):
            set_home_result(runtime, "stopped", "Homing stopped by operator")
    except RuntimeError as error:
        # A failed stop does not prove the job ended. Keep tracking that job.
        if home_busy(runtime):
            runtime.device_home_cycle = dict(cycle, reason=f"Stop request failed: {error}")
            logger.warning("[DEVICE] home %s: stop request failed: %s", cycle.get("state"), error)


def _check_follow_request(runtime: RuntimeState, generation: int) -> None:
    if runtime.device_stop_latched or generation != runtime.device_stop_generation:
        raise RuntimeError("Global stop interrupted following startup")
    if runtime.console_ctx is not None and runtime.console_ctx.active_tab != "collect":
        raise RuntimeError("Left Collect before following started")


def request_collection_follow(runtime: RuntimeState, session: SessionState) -> None:
    if runtime.device_follow_pending is not None:
        return
    report = device_report(runtime)
    phase = report.get("phase")
    teleop_on = runtime.collection_teleop_armed and runtime.collection_teleop_active
    if teleop_on and phase == "following":
        return
    if session.status is SessionStatus.RUNNING or bool(
        getattr(runtime.episode_logger, "has_active_episode", False)
    ):
        _refuse(session, "End or cancel the current recording before restarting MOTION")
        return
    if reason := device_collection_block_reason(runtime, report, for_follow=True):
        _refuse(session, reason)
        return
    if (report.get("hold") or {}).get("state") == "requested":
        _refuse(session, "Wait for stable hold feedback before turning on MOTION")
        return
    if not {"prepare", "start", "stop"}.issubset(report.get("operations", ())):
        _refuse(session, "Collect MOTION is unavailable on this adapter")
        return

    runtime.collection_teleop_armed = False
    generation = runtime.device_stop_generation
    needs_prepare = phase not in {"following", "ready", "preparing"}
    set_follow_pending(
        runtime,
        DeviceFollowRequest(
            generation, time.monotonic() + 8, report.get("monotonic_ns") if needs_prepare else None
        ),
        f"MOTION on, adapter phase={phase}",
    )
    session.last_error = ""
    if not needs_prepare:
        return
    try:
        ack = request_device_operation(
            runtime, "prepare", before_send=lambda: _check_follow_request(runtime, generation)
        )
        if ack.get("phase") != "preparing":
            raise RuntimeError("adapter did not acknowledge preparation")
    except RuntimeError as error:
        set_follow_pending(runtime, None, "prepare failed")
        _refuse(session, f"Could not prepare following: {error}")


def update_collection_follow(
    config: ConfigDict, runtime: RuntimeState, session: SessionState
) -> None:
    pending = runtime.device_follow_pending
    if pending is None:
        return
    generation = pending.stop_generation
    if runtime.device_stop_latched or generation != runtime.device_stop_generation:
        set_follow_pending(runtime, None, "global stop")
        return
    if runtime.console_ctx is not None and runtime.console_ctx.active_tab != "collect":
        return  # The queued tab switch owns the stop and cleanup.

    report = device_report(runtime)
    phase = report.get("phase")
    error = ""
    start_attempted = False
    try:
        if time.monotonic() >= pending.deadline:
            raise RuntimeError(report.get("reason") or "timed out waiting for adapter readiness")
        before = pending.previous_status_ns
        if before is not None and report.get("monotonic_ns") == before:
            return  # The readiness report must advance past the pre-PREPARE snapshot.
        if phase in {"fault", "not_ready", "disconnected", "homing"}:
            raise RuntimeError(report.get("reason") or f"adapter is {phase}")
        if phase not in {"ready", "following"}:
            return
        runtime.collection_teleop_armed = True
        if not activate_teleop(config, runtime, session):
            raise RuntimeError(session.last_error or "could not enable collection input")
        _check_follow_request(runtime, generation)
        if phase == "ready":
            start_attempted = True
            ack = request_device_operation(
                runtime, "start", before_send=lambda: _check_follow_request(runtime, generation)
            )
            if ack.get("phase") != "following":
                raise RuntimeError("adapter did not confirm following")
        _check_follow_request(runtime, generation)
    except RuntimeError as exc:
        error = f"Could not start following: {exc}"
        runtime.collection_teleop_armed = False
        if not runtime.device_stop_latched and (
            phase in {"preparing", "ready", "following"} or start_attempted
        ):
            try:
                stop_device_follow(runtime, requested=True)
            except RuntimeError as stop_error:
                error += f". Stop failed: {stop_error}"
        if runtime.collection_teleop_active:
            try:
                collect_stop_teleop(config, runtime, session)
            except Exception as cleanup_error:
                error += f". Input cleanup failed: {cleanup_error}"
    set_follow_pending(runtime, None, error or "adapter is following")
    session.last_error = error
    if error:
        logger.warning("[DEVICE] %s", error)
