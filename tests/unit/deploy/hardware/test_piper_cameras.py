"""Fixed RGB sensor settings for the Piper D435 publisher; no camera is opened."""

from __future__ import annotations

import types
from pathlib import Path

import pytest
import yaml

from r2s2r.hardware.piper.ros2.cameras import DEFAULT_BINDINGS, apply_color_controls

OPTIONS = types.SimpleNamespace(
    enable_auto_exposure="ae",
    exposure="exp",
    gain="gain",
    enable_auto_white_balance="awb",
    white_balance="wb",
)
RANGES = {
    "ae": (0, 1, 1),
    "exp": (1, 10000, 1),
    "gain": (0, 128, 1),
    "awb": (0, 1, 1),
    "wb": (2800, 6500, 10),
}


class Sensor:
    def __init__(self, *, stuck=()):
        self.values, self.order, self.stuck = {}, [], set(stuck)

    def supports(self, option):
        return option in RANGES

    def get_option_range(self, option):
        low, high, step = RANGES[option]
        return types.SimpleNamespace(min=low, max=high, step=step)

    def set_option(self, option, value):
        self.order.append(option)
        if option not in self.stuck:
            self.values[option] = value

    def get_option(self, option):
        return self.values.get(option, 1.0)


def test_checked_in_color_controls_disable_auto_modes_before_manual_values():
    bindings = yaml.safe_load(Path(DEFAULT_BINDINGS).read_text())
    sensor = Sensor()
    applied = apply_color_controls(
        sensor,
        bindings["color_controls"],
        OPTIONS,
        bindings["requested_streams"]["fps"],
        bindings["light_flicker_hz"],
    )
    assert sensor.order == ["ae", "exp", "gain"]  # White balance stays automatic.
    assert applied == {"enable_auto_exposure": 0, "exposure": 200, "gain": 64}


def test_fixed_exposure_must_span_whole_lighting_periods():
    with pytest.raises(ValueError, match="15.0 ms is not a whole multiple of the 10.0 ms"):
        apply_color_controls(Sensor(), {"exposure": 150}, OPTIONS, 30, 100)
    with pytest.raises(ValueError, match="5.0 ms is not a whole multiple"):
        apply_color_controls(Sensor(), {"exposure": 50}, OPTIONS, 30, 100)
    assert apply_color_controls(Sensor(), {"exposure": 100}, OPTIONS, 30, 100) == {"exposure": 100}


@pytest.mark.parametrize(
    "controls,fps,stuck,error",
    [
        ({}, 30, (), "at least one option"),
        ({"focus": 1}, 30, (), "color_controls.focus: not supported"),
        ({"gain": 200}, 30, (), "color_controls.gain: 200 outside 0..128"),
        ({"gain": True}, 30, (), "must be a number"),
        ({"exposure": 400}, 30, (), "40.0 ms does not fit a 30 Hz frame"),
        ({"exposure": 200}, 60, (), "20.0 ms does not fit a 60 Hz frame"),
        ({"exposure": 156}, 30, ("exp",), "wrote 156, sensor reports 1.0"),
    ],
)
def test_color_controls_reject_instead_of_clamping(controls, fps, stuck, error):
    with pytest.raises((ValueError, RuntimeError), match=error):
        apply_color_controls(Sensor(stuck=stuck), controls, OPTIONS, fps)
