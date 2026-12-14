# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Validated configuration and read-only USB-CAN identity resolution."""

from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from r2s2r.hardware.piper._can_lock import DEFAULT_LOCK_PATH

ROLES = ("left_leader", "left_follower", "right_leader", "right_follower")
SIDES = ("left", "right")
FOLLOWER_ROLES = ("left_follower", "right_follower")
# Serials in the tracked templates start with this; a station's *.local.yaml holds the real ones.
PLACEHOLDER_PREFIX = "REPLACE_ME_"


def prefer_local(path: Path) -> Path:
    """``name.local.yaml`` next to ``name.yaml`` when it exists (the station's own, untracked
    file), else ``path`` itself."""
    local = path.with_name(f"{path.stem}.local{path.suffix}")
    return local if local.is_file() else path


@dataclass(frozen=True)
class Settings:
    # USB serial of each arm's CAN adapter (four_arm.local.yaml). Roles never fall back to canX.
    adapters: dict[str, str]
    # A station with the two follower arms only (no leader arms): adapters lists just the
    # followers. It connects, runs policy control (start_command) and stops; leader teaching
    # and HOME ALL, which need the leaders, are refused.
    followers_only: bool = False
    namespace: str = "/inspatio/piper"
    # The CAN lock shared with the direct drivers (_can_lock.py); keep the default so both
    # take the same file.
    lock_path: str = DEFAULT_LOCK_PATH

    # --- Hardware write switches. Read-only telemetry needs none of them; enable
    # them only in the station file (four_arm.local.yaml).
    hardware_follow_enabled: bool = False
    hardware_hold_enabled: bool = False
    hardware_home_enabled: bool = False

    # --- Feedback freshness
    feedback_timeout_s: float = 0.5  # a role older than this is "stale"
    prepare_timeout_s: float = 3.0  # PREPARE gives up after this
    source_max_age_s: float = 0.05  # oldest leader/policy target that may start a batch
    parent_timeout_s: float = 0.5  # CAN owner faults when the ROS node stops beating

    # --- Following (leader teaching and policy commands)
    follow_command_hz: float = 100.0  # CAN batch rate per side, 100..200
    follow_joint_speed_rad_s: float = 0.2  # software ramp for leader teaching, <= 1.5
    command_joint_speed_rad_s: float = 0.3  # software ramp for policy commands, <= 1.5
    follow_motor_speed_pct: int = 10  # MOVE_J speed byte, 10 or 30
    # High-follow (MIT) mode: the follower tracks each target directly. Ordinary
    # position-speed mode replans every target and made collection stutter.
    # Homing and takeover always use ordinary low-speed mode.
    follow_high_follow: bool = True
    # Send the calibrated handle opening directly instead of ramping it at 20 mm/s.
    follow_gripper_direct: bool = False
    # An active side keeps tracking its last leader target this long (None: source age).
    follow_target_max_age_s: float | None = None
    leader_pause_s: float = 0.5  # no input for this long: hold the side at its pose
    initial_pose_threshold_deg: float = 5.0  # a side joins only this close to its target
    send_timeout_s: float = 0.005
    # Leader handle closed/open readings in micrometres, left then right (measured on the station).
    handle_endpoints_um: tuple[tuple[int, int], ...] = ((-4700, 100700), (-1000, 103800))
    gripper_max_m: float = 0.1  # gripper feedback range
    # Widest gripper opening, used alike by HOME ALL, teaching (leader handle fully
    # open) and policy commands; InSpatio's Setup pose follows it (station_check.py).
    # The default is the full travel. A model trained on data that starts narrower (for
    # example the 90 mm teaching data) needs that value in four_arm.local.yaml.
    gripper_open_max_m: float = 0.1

    # --- Publishing
    publish_hz: float = 200.0  # measured state and accepted targets (JointState topics)
    status_hz: float = 30.0  # JSON status report

    # --- Homing and hold
    hold_feedback_max_age_s: float = 0.1
    hold_stable_s: float = 0.5
    hold_verify_timeout_s: float = 2.0
    hold_tolerance_deg: float = 0.5
    # Joint travel, millidegrees: the piper_sdk table, which equals the limits read
    # from both followers' firmware on 2026-11-25 except joint 6 (firmware +/-180).
    # Targets and feedback past a limit are used at the limit (position.py).
    joint_limits_mdeg: tuple = (
        (-150000, 150000),
        (0, 180000),
        (-170000, 0),
        (-100000, 100000),
        (-70000, 70000),
        (-120000, 120000),
    )

    def __post_init__(self) -> None:
        if type(self.followers_only) is not bool:
            raise ValueError("followers_only must be a boolean")
        roles = self.roles
        if not isinstance(self.adapters, dict) or set(self.adapters) != set(roles):
            raise ValueError(f"adapters must contain exactly {roles}")
        if any(not isinstance(s, str) or not s.strip() for s in self.adapters.values()):
            raise ValueError("adapter USB serials must be nonempty strings")
        if len(set(self.adapters.values())) != len(roles):
            raise ValueError("each arm requires a distinct USB-CAN adapter serial")
        if self.followers_only and self.hardware_home_enabled:
            raise ValueError("hardware_home_enabled needs the leader arms; not with followers_only")
        for key in (
            "feedback_timeout_s",
            "prepare_timeout_s",
            "source_max_age_s",
            "send_timeout_s",
            "initial_pose_threshold_deg",
            "gripper_max_m",
            "leader_pause_s",
            "follow_joint_speed_rad_s",
            "command_joint_speed_rad_s",
            "follow_command_hz",
            "publish_hz",
            "status_hz",
            "parent_timeout_s",
            "hold_feedback_max_age_s",
            "hold_stable_s",
            "hold_verify_timeout_s",
            "hold_tolerance_deg",
        ):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f"{key} must be a finite positive number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be a finite positive number")
        if self.source_max_age_s > 0.05 or self.send_timeout_s > 0.01:
            raise ValueError("CAN source age/send budgets cannot exceed 50/10 ms")
        if self.initial_pose_threshold_deg > 5:
            raise ValueError("initial joint pose gate cannot exceed 5 degrees")
        if not self.source_max_age_s < self.leader_pause_s <= 0.5:
            raise ValueError("leader pause must exceed the source age budget and be at most 0.5 s")
        target_age = self.follow_target_max_age_s
        if target_age is not None and (
            isinstance(target_age, bool)
            or not isinstance(target_age, (float, int))
            or not self.source_max_age_s <= target_age <= min(0.15, self.leader_pause_s)
        ):
            raise ValueError(
                "follow_target_max_age_s must be between source age and leader pause, at most 150 ms"
            )
        if self.follow_joint_speed_rad_s > 1.5:
            raise ValueError("follow_joint_speed_rad_s cannot exceed 1.5")
        if self.command_joint_speed_rad_s > 1.5:
            raise ValueError("command_joint_speed_rad_s cannot exceed 1.5")
        if type(self.follow_motor_speed_pct) is not int or self.follow_motor_speed_pct not in (
            10,
            30,
        ):
            raise ValueError("follow_motor_speed_pct must be 10 or 30")
        if type(self.follow_gripper_direct) is not bool:
            raise ValueError("follow_gripper_direct must be a boolean")
        if type(self.follow_high_follow) is not bool:
            raise ValueError("follow_high_follow must be a boolean")
        if self.publish_hz > 500 or not 1 <= self.status_hz <= min(50, self.publish_hz):
            raise ValueError("publish_hz is at most 500; status_hz is 1..50 and at most publish_hz")
        if not 100 <= self.follow_command_hz <= 200:
            raise ValueError("follow_command_hz must be between 100 and 200 Hz")
        if not 1e-6 <= self.gripper_max_m <= 0.1:
            raise ValueError("gripper_max_m must be within 0.000001..0.1 m")
        if (
            not isinstance(self.handle_endpoints_um, (tuple, list))
            or len(self.handle_endpoints_um) != len(SIDES)
            or not all(
                isinstance(pair, (tuple, list))
                and len(pair) == 2
                and all(type(v) is int for v in pair)
                and -20_000 <= pair[0] <= 20_000
                and 50_000 <= pair[1] - pair[0] <= 150_000
                for pair in self.handle_endpoints_um
            )
        ):
            raise ValueError("handle_endpoints_um requires valid left/right closed-open pairs")
        if not isinstance(self.hardware_follow_enabled, bool):
            raise ValueError("hardware_follow_enabled must be a boolean")
        if not isinstance(self.hardware_hold_enabled, bool):
            raise ValueError("hardware_hold_enabled must be a boolean")
        if not isinstance(self.hardware_home_enabled, bool):
            raise ValueError("hardware_home_enabled must be a boolean")
        if (
            isinstance(self.gripper_open_max_m, bool)
            or not isinstance(self.gripper_open_max_m, (int, float))
            or not 0 < self.gripper_open_max_m <= self.gripper_max_m
        ):
            raise ValueError("gripper_open_max_m must be within 0..gripper_max_m")
        if self.hardware_home_enabled and (
            not self.hardware_follow_enabled or not self.hardware_hold_enabled
        ):
            raise ValueError("hardware home requires follow and hold")
        if self.hold_feedback_max_age_s > 0.1 or self.hold_tolerance_deg > 1:
            raise ValueError("hold feedback age/tolerance cannot exceed 100 ms/1 degree")
        if self.hold_verify_timeout_s <= self.hold_stable_s:
            raise ValueError("hold verification timeout must exceed the stable interval")
        if (
            not isinstance(self.joint_limits_mdeg, (tuple, list))
            or len(self.joint_limits_mdeg) != 6
        ):
            raise ValueError("joint_limits_mdeg must contain six lower/upper pairs")
        for bounds in self.joint_limits_mdeg:
            if (
                not isinstance(bounds, (tuple, list))
                or len(bounds) != 2
                or any(type(v) is not int for v in bounds)
                or not -360000 <= bounds[0] < bounds[1] <= 360000
            ):
                raise ValueError(
                    "joint limits must be ordered integer millidegrees within +/-360000"
                )
        if not re.fullmatch(r"(?:/[A-Za-z_][A-Za-z0-9_]*)+", self.namespace):
            raise ValueError("namespace must be an absolute ROS namespace without trailing slash")
        if not self.lock_path.strip():
            raise ValueError("lock_path cannot be empty")

    @property
    def roles(self) -> tuple[str, ...]:
        """The arms this station has: all four, or the two followers (followers_only)."""
        return FOLLOWER_ROLES if self.followers_only else ROLES

    @property
    def command_open_max_um(self) -> int:
        """Widest follower opening any source may command, in micrometres."""
        return round(self.gripper_open_max_m * 1e6)

    @property
    def follow_target_age_ns(self) -> int:
        return round((self.follow_target_max_age_s or self.source_max_age_s) * 1e9)

    @property
    def follow_command_period_ns(self) -> int:
        return math.ceil(1e9 / self.follow_command_hz)


def load_settings(path: str | Path) -> Settings:
    """Load settings. ``extends: other.yaml`` (relative to this file) supplies the
    values this file does not set, so a station file lists only its differences."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: Piper settings must be a YAML mapping")
    if base := raw.pop("extends", None):
        parent = yaml.safe_load((path.parent / str(base)).read_text())
        if not isinstance(parent, dict) or "extends" in parent:
            raise ValueError(f"{path}: extends must name a plain settings file")
        raw = {**parent, **raw}
    try:
        return Settings(**raw)
    except TypeError as error:  # An unknown or missing key; name the file.
        raise ValueError(f"{path}: {error}") from error


def discover_adapters(root: Path = Path("/sys/class/net")) -> dict[str, str]:
    """No sockets, link reconfiguration, sudo, or device commands."""
    found = {}
    for path in sorted(root.iterdir()):
        if not path.name.startswith("can") or not path.name[3:].isdigit():
            continue
        result = subprocess.run(
            ["udevadm", "info", "--query=property", "--path", str(path)],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        for line in result.stdout.splitlines():
            if line.startswith("ID_SERIAL_SHORT="):
                found[path.name] = line.split("=", 1)[1].strip()
    return found


def resolve_adapters(settings: Settings, found: dict[str, str]) -> dict[str, str]:
    resolved = {}
    for role, serial in settings.adapters.items():
        matches = [port for port, observed in found.items() if observed == serial]
        if len(matches) != 1:
            hint = ""
            if serial.startswith(PLACEHOLDER_PREFIX):
                hint = (
                    " (the template's placeholder: set the adapter serials in four_arm.local.yaml)"
                )
            raise ValueError(
                f"{role}: USB serial {serial!r} matches {matches}; no canX fallback{hint}"
            )
        resolved[role] = matches[0]
    return resolved
