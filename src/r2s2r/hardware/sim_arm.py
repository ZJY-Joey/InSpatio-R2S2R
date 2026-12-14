"""A simulated arm for dry runs and tests: no hardware, and time only from a clock.

``FakeClock`` is a clock whose ``sleep`` advances it; with it a whole tour runs at once and gives
the same result on any host. ``SimArm`` implements `r2s2r.hardware.arm.StreamingArm` for any
number of joints (PiPER's six by default): each joint follows its target with a first-order lag
(unequal per joint, like the drives), with the friction deadband and gravity droop of PiPER's JS
mode when asked, and reports 200 Hz feedback at 0.001 deg resolution. It starts in standby and
takes position commands after ``take_control``. Faults can be injected: frozen feedback, an error
code, a push of one joint, dropped commands. It has no emergency stop, reset, enable or disable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from r2s2r.hardware.arm import JointSample

PIPER_LIMITS = (  # rad, the vendor description's joint limits
    (-2.617994, 2.617994),
    (0.0, 3.141593),
    (-2.967060, 0.0),
    (-1.745330, 1.745330),
    (-1.221730, 1.221730),
    (-2.094396, 2.094396),
)
PIPER_TAU_S = (0.10, 0.10, 0.10, 0.12, 0.15, 0.12)


class FakeClock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += max(0.0, dt)


class SimArm:
    def __init__(
        self,
        clock,
        q0: Sequence[float] | None = None,
        *,
        limits=PIPER_LIMITS,
        tau_s: Sequence[float] | None = None,
        hold_tau_s: float = 0.12,
        speed_limit: float = 3.0,
        deadband_deg: Sequence[float] | None = None,
        droop_deg: Sequence[float] | None = None,
        feedback_hz: float = 200.0,
        stale_after: float | None = None,
        error_after: float | None = None,
        push: tuple[float, int, float] | list[tuple[float, int, float]] | None = None,
        comm_fail_after: float | None = None,
    ):
        self.clock = clock
        self._limits = [(float(lo), float(hi)) for lo, hi in limits]
        dof = self.dof = len(self._limits)
        self.q = [float(x) for x in (q0 if q0 is not None else [0.0] * dof)]
        if tau_s is None:
            tau_s = PIPER_TAU_S if dof == len(PIPER_TAU_S) else (0.10,) * dof
        if len(self.q) != dof or len(tau_s) != dof:
            raise ValueError(f"A simulated arm of {dof} joints needs {dof} values per joint")
        self.target = list(self.q)
        self.tau, self.hold_tau, self.vmax = list(tau_s), hold_tau_s, speed_limit
        self.deadband = [math.radians(x) for x in deadband_deg] if deadband_deg else [0.0] * dof
        self.droop = [math.radians(x) for x in droop_deg] if droop_deg else [0.0] * dof
        self.frame_s = 1.0 / feedback_hz
        self.mode = "standby"  # "standby", "hold" or "stream"
        self.t = clock()
        self.started = self.t
        self.frame_t = self.t
        self.frame_q = list(self.q)
        self.stale_after, self.error_after = stale_after, error_after
        self.pushes = [push] if isinstance(push, tuple) else list(push or [])  # (time, joint, deg)
        self.comm_fail_after = comm_fail_after
        self.log: list[tuple[float, str, list[float] | int]] = []

    # -- dynamics ---------------------------------------------------------------------------
    def _advance(self) -> None:
        now = self.clock()
        h = 0.001
        while self.t + h <= now + 1e-12:
            self.t += h
            for j in range(self.dof):
                if self.mode == "stream":
                    err = self.target[j] + self.droop[j] - self.q[j]
                    err = math.copysign(max(0.0, abs(err) - self.deadband[j]), err)
                    tau = self.tau[j]
                elif self.mode == "hold":
                    err, tau = self.target[j] - self.q[j], self.hold_tau
                else:
                    continue
                self.q[j] += max(-self.vmax, min(self.vmax, err / tau)) * h
            for at, joint, deg in self.pushes:
                if at <= self.t < at + h:
                    self.q[joint] += math.radians(deg)
            if self.t - self.frame_t >= self.frame_s - 1e-12:
                frozen = self.stale_after is not None and self.t - self.started >= self.stale_after
                if not frozen:
                    self.frame_t = self.t
                    self.frame_q = [math.radians(round(math.degrees(x), 3)) for x in self.q]

    # -- the StreamingArm interface ---------------------------------------------------------
    def connect(self) -> dict:
        return {"simulated": True, "limits_rad": self.limits()}

    def close(self) -> None:
        pass

    def motion_ready(self) -> list[str]:
        return []

    def read(self) -> JointSample:
        self._advance()
        error = self.error_after is not None and self.t - self.started >= self.error_after
        return JointSample(
            t=self.frame_t,
            q=tuple(self.frame_q),
            controlled=self.mode != "standby",
            fault="error code 1" if error else None,
            status={"mode": self.mode},
        )

    def limits(self) -> list[tuple[float, float]]:
        return list(self._limits)

    def _checked(self, q) -> list[float]:
        q = [float(x) for x in q]
        if len(q) != self.dof or any(
            not lo <= x <= hi for x, (lo, hi) in zip(q, self._limits, strict=True)
        ):
            raise ValueError("Target beyond the joint limits")
        return q

    def _command(self, kind: str, payload) -> None:
        self._advance()
        self.log.append((self.clock(), kind, payload))

    def take_control(self, hold_speed_percent: int) -> None:
        self._command("control", int(hold_speed_percent))
        if self.mode == "standby":
            self.mode, self.target = "hold", list(self.q)

    def enter_stream(self, q) -> None:
        self._command("enter", self._checked(q))
        self.mode, self.target = "stream", self._checked(q)

    def send_stream(self, q) -> None:
        if self.mode != "stream":
            raise RuntimeError("Streamed target outside streaming")
        self._command("stream", self._checked(q))
        self.target = self._checked(q)

    def leave_stream(self, q) -> None:
        self._command("leave", self._checked(q))
        self.mode, self.target = "hold", self._checked(q)

    def hold(self, q) -> None:
        self._command("hold", self._checked(q))
        self.mode, self.target = "hold", self._checked(q)

    def comm_problem(self) -> str | None:
        if self.comm_fail_after is not None and self.clock() - self.started >= self.comm_fail_after:
            return "CAN interface dropped 1 frame"
        return None

    def commands(self, kind: str) -> list:
        return [(t, q) for t, k, q in self.log if k == kind]
