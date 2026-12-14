# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Admission rules shared by the HTTP console and command queue."""

from r2s2r.deploy.runtime.app.handlers.device import device_cycle_enabled
from r2s2r.deploy.runtime.app.state import SessionMode
from r2s2r.deploy.runtime.config import ConfigDict

_MOTION_COMMANDS = frozenset(
    {
        "collect_home",
        "gripper",
        "init_move",
        "init_gripper",
        "manual_home",
        "manual_send",
        "rl_setup",
        "step_commit",
    }
)
_MODE_COMMANDS = frozenset(
    {"s", "step", "run", "setup", "start", "warmup", "reset", "console_reset", "step_infer"}
)
_REAL_MODES = frozenset({SessionMode.REAL, SessionMode.STEP, SessionMode.MANUAL})


def command_disabled_reason(config: ConfigDict, mode: SessionMode, command: str) -> str | None:
    manual = (config.get("console") or {}).get("manual_unavailable_reason")
    if manual and command.removeprefix("web:").partition(":")[0].strip().lower() == "manual_send":
        return str(manual)
    reason = (config.get("transport") or {}).get("real_commands_disabled_reason")
    if not reason:
        return None
    verb, _, arg = command.removeprefix("web:").partition(":")
    verb, arg = verb.strip().lower(), arg.strip()
    if verb == "collect_home" and device_cycle_enabled(config):
        # This profile uses the device operation capability, never generic run_reset.
        return None
    eval_mode = (config.get("eval") or {}).get("cli_mode")
    if (
        verb in _MOTION_COMMANDS
        or (verb in _MODE_COMMANDS and mode in _REAL_MODES)
        or (verb in {"reset", "console_reset"} and mode is not SessionMode.SIM)
        or (verb in {"start", "reset", "warmup"} and eval_mode in _REAL_MODES)
        or (verb == "select_mode" and arg in {"real", "step"})
    ):
        return str(reason)
    return None
