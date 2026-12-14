"""The PiPER JS driver against a stand-in for pyAgxArm (no hardware, no CAN)."""

from __future__ import annotations

import sys
import time
import types
from types import SimpleNamespace

import pytest

from r2s2r.hardware.piper import _can_lock
from r2s2r.hardware.piper.direct import js_arm

pytestmark = pytest.mark.fast

FORBIDDEN = ("electronic_emergency_stop", "reset", "enable", "disable")
FIRMWARE_REPLIES: dict = {}
DRIVES: dict = {}
LIMITS = {f"joint{j}": [-1.0, 1.0] for j in range(1, 7)}


class FakeRobot:
    def __init__(self, config, log):
        self.config, self.log = config, log
        self.comm_error = None
        self.monotonic = False

    def __getattr__(self, name):
        if name in FORBIDDEN:
            raise AssertionError(f"{name} must never be called")
        raise AttributeError(name)

    def connect(self):
        self.log.append(("connect", self.config["firmeware_version"]))

    def disconnect(self):
        self.log.append(("disconnect",))

    def get_firmware(self, timeout=1.0, min_interval=1.0):
        self.queries = getattr(self, "queries", 0) + 1
        if FIRMWARE_REPLIES.get("missed", 0) >= self.queries:
            return None
        return None if FIRMWARE_REPLIES.get("never") else {"software_version": "S-V1.9-0"}

    def get_driver_states(self, j):
        if DRIVES.get(j) == "silent":
            return None
        status = SimpleNamespace(
            driver_enable_status=DRIVES.get(j) != "off", collision_status=DRIVES.get(j) == "hit"
        )
        return SimpleNamespace(
            msg=SimpleNamespace(foc_status=status), timestamp=time.time(), hz=10.0
        )

    def set_auto_set_motion_mode_enabled(self, on):
        self.log.append(("auto_mode", on))

    def set_joint_limits_enabled(self, on):
        self.log.append(("sdk_limits", on))

    def get_joint_angles(self):
        t = time.monotonic() if self.monotonic else time.time()
        return SimpleNamespace(msg=[0.0] * 6, timestamp=t, hz=200.0)

    def get_arm_status(self):
        status = SimpleNamespace(ctrl_mode=1, mode_feedback=1, arm_status=0, err_code=0)
        t = time.monotonic() if self.monotonic else time.time()
        return SimpleNamespace(msg=status, timestamp=t, hz=200.0)

    def get_comm_error(self):
        return self.comm_error

    def set_speed_percent(self, p):
        self.log.append(("speed", p))

    def set_motion_mode(self, mode):
        self.log.append(("mode", mode))

    def move_js(self, q):
        self.log.append(("js", list(q)))

    def move_j(self, q):
        self.log.append(("j", list(q)))


@pytest.fixture(autouse=True)
def private_can_lock(monkeypatch, tmp_path):
    """Each test takes the shared CAN lock in its own folder, never the station's."""
    monkeypatch.setattr(_can_lock, "DEFAULT_LOCK_PATH", str(tmp_path / "piper.lock"))


@pytest.fixture()
def fake_sdk(monkeypatch):
    log: list = []
    robots: list = []

    def create_agx_arm_config(robot, firmeware_version, channel, interface, local_loopback):
        assert local_loopback is True  # the independent CAN log sees the commands
        return {"robot": robot, "firmeware_version": firmeware_version, "joint_limits": LIMITS}

    class AgxArmFactory:
        @staticmethod
        def create_arm(config):
            robots.append(FakeRobot(config, log))
            return robots[-1]

    module = types.ModuleType("pyAgxArm")
    module.create_agx_arm_config = create_agx_arm_config
    module.AgxArmFactory = AgxArmFactory
    module.ArmModel = SimpleNamespace(PIPER="piper")
    module.resolve_firmware_profile = lambda robot, version: "v189"
    monkeypatch.setitem(sys.modules, "pyAgxArm", module)
    return log, robots


def test_connect_resolves_the_firmware_profile_and_sends_no_motion(fake_sdk):
    log, _ = fake_sdk
    arm = js_arm.PiperJsArm("can9")
    info = arm.connect()
    assert info["profile"] == "v189" and arm.limits() == [(-1.0, 1.0)] * 6
    assert [x[0] for x in log] == ["connect", "disconnect", "connect", "auto_mode", "sdk_limits"]
    assert ("auto_mode", False) in log and ("sdk_limits", True) in log
    assert info["timestamp_clock"] == "wall"
    sample = arm.read()
    assert sample.q == (0.0,) * 6 and sample.controlled and sample.fault is None
    assert sample.status == {"ctrl_mode": 1, "mode": 1, "arm_status": 0, "err_code": 0}


def test_mode_frames_come_first_and_a_swallowed_send_error_is_reported(fake_sdk):
    log, robots = fake_sdk
    arm = js_arm.PiperJsArm("can9")
    arm.connect()
    log.clear()
    arm.enter_stream([0.1] * 6)
    arm.send_stream([0.2] * 6)
    arm.leave_stream([0.2] * 6)
    assert log == [
        ("mode", "js"),
        ("js", [0.1] * 6),
        ("js", [0.2] * 6),
        ("mode", "j"),
        ("j", [0.2] * 6),
    ]
    assert arm.comm_problem() is None
    robots[-1].comm_error = OSError(105, "No buffer space available")
    arm.send_stream([0.2] * 6)
    assert "CAN send failed" in arm.comm_problem()


def test_monotonic_feedback_times_become_wall_clock(fake_sdk):
    _ = fake_sdk
    arm = js_arm.PiperJsArm("can9")
    original = js_arm.PiperJsArm._find_clock_offset

    def connect_monotonic(self, wait_s=1.0):
        self.robot.monotonic = True
        return original(self, wait_s)

    js_arm.PiperJsArm._find_clock_offset = connect_monotonic
    try:
        info = arm.connect()
    finally:
        js_arm.PiperJsArm._find_clock_offset = original
    assert info["timestamp_clock"] == "monotonic"
    assert abs(arm.read().t - time.time()) < 1.0


def test_the_driver_has_no_emergency_stop_reset_enable_or_disable():
    assert not any(hasattr(js_arm.PiperJsArm, name) for name in FORBIDDEN)


def test_a_missed_firmware_reply_is_asked_again_and_unknown_firmware_blocks_motion(
    fake_sdk, monkeypatch
):
    _ = fake_sdk
    monkeypatch.setitem(FIRMWARE_REPLIES, "missed", 2)
    arm = js_arm.PiperJsArm("can9")
    assert arm.connect()["profile"] == "v189"  # the third query answered
    monkeypatch.setitem(FIRMWARE_REPLIES, "never", True)
    silent = js_arm.PiperJsArm("can8")
    assert silent.connect()["profile"] is None
    assert any("firmware unknown" in r for r in silent.motion_ready())
    assert arm.motion_ready() == []


def test_drives_not_enabled_silent_or_faulty_block_motion(fake_sdk, monkeypatch):
    arm = js_arm.PiperJsArm("can9")
    arm.connect()
    monkeypatch.setitem(DRIVES, 2, "off")
    monkeypatch.setitem(DRIVES, 4, "hit")
    monkeypatch.setitem(DRIVES, 6, "silent")
    drives = arm.drives(wait_s=0.0)
    assert drives[1] == {"enabled": False, "faults": []} and drives[5] is None
    reasons = arm.motion_ready(drives)
    assert any("J2: drive not enabled" in r for r in reasons)
    assert any("J4: drive faults ['collision_status']" in r for r in reasons)
    assert any("J6: no drive state" in r for r in reasons)
