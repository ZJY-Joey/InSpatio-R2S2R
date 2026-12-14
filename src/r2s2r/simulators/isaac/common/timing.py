"""Conversion and validation between the control, physics and in-row interpolation frequencies.
Does not depend on the simulator."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Timing:
    control_hz: int  # rate of one row (one action, one data frame)
    physics_hz: int  # physics step rate
    interp_hz: int  # rate of linear interpolation of joint targets within one row

    @property
    def physics_dt(self) -> float:
        return 1.0 / self.physics_hz

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def decimation(self) -> int:
        """Physics steps per row."""
        return self.physics_hz // self.control_hz

    @property
    def interp_steps(self) -> int:
        """Interpolated sub-targets per row."""
        return self.interp_hz // self.control_hz

    @property
    def physics_per_interp(self) -> int:
        """Physics steps each interpolated sub-target is held."""
        return self.physics_hz // self.interp_hz

    def fraction(self, physics_step: int) -> float:
        """Fraction of the way from the previous row's target to this row's target at which the
        physics_step-th physics step (0-based) within a row is executed."""
        return (
            min(self.interp_steps - 1, physics_step // self.physics_per_interp) + 1
        ) / self.interp_steps


def resolve_timing(control_hz: int, physics_hz: int, interp_hz: int) -> Timing:
    for name, value in (
        ("control_hz", control_hz),
        ("physics_hz", physics_hz),
        ("interp_hz", interp_hz),
    ):
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if physics_hz % control_hz:
        raise ValueError(
            f"physics_hz={physics_hz} is not an integer multiple of control_hz={control_hz}; "
            "physics steps per row is not an integer. Valid physics_hz include e.g. "
            f"{control_hz * 10}, {control_hz * 20}"
        )
    if interp_hz % control_hz:
        raise ValueError(
            f"interp_hz={interp_hz} is not an integer multiple of control_hz={control_hz}"
        )
    if physics_hz % interp_hz:
        raise ValueError(
            f"physics_hz={physics_hz} is not an integer multiple of interp_hz={interp_hz}"
        )
    return Timing(control_hz, physics_hz, interp_hz)
