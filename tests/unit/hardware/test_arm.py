"""The arm driver interface: the reference driver and the simulated arm both implement it."""

from __future__ import annotations

import pytest

from r2s2r.hardware.arm import JointSample, StreamingArm
from r2s2r.hardware.piper.direct.js_arm import PiperJsArm
from r2s2r.hardware.sim_arm import FakeClock, SimArm

pytestmark = pytest.mark.fast

FORBIDDEN = ("electronic_emergency_stop", "emergency_stop", "reset", "enable", "disable")


def test_the_piper_driver_and_the_simulated_arm_are_streaming_arms():
    assert isinstance(PiperJsArm("can9"), StreamingArm)  # nothing is opened before connect()
    assert isinstance(SimArm(FakeClock()), StreamingArm)


def test_the_interface_offers_no_emergency_stop_reset_enable_or_disable():
    members = set(dir(StreamingArm))
    assert not any(name in members for name in FORBIDDEN)


def test_a_sample_reports_control_and_faults_with_driver_status_for_the_logs():
    sample = JointSample(t=1.0, q=(0.0, 0.1))
    assert sample.controlled and sample.fault is None and sample.status == {}
    arm = SimArm(FakeClock(), [0.0] * 7, limits=[(-1.0, 1.0)] * 7)
    reading = arm.read()
    assert len(reading.q) == 7 and not reading.controlled  # standby until take_control
    arm.take_control(10)
    assert arm.read().controlled and arm.read().status == {"mode": "hold"}
