"""The arm driver interface: what the station runtime needs from a robot arm.

The runtime (`r2s2r.real2sim.capture.js_motion`) moves arms only through ``StreamingArm``: it reads
joint feedback, takes the arm into position control at its current target, streams joint
targets at a fixed rate, leaves streaming for a held pose, and holds poses with the arm's own
controller. The runtime decides what is safe; a driver only does I/O. The interface has no
emergency stop, reset, enable or disable: those stay with the operator and the arm's own
controls, and the runtime's answer to any anomaly is to hold the arm where it is.

To drive another arm, implement these methods in `r2s2r.hardware.<robot>`;
`r2s2r.hardware.piper.direct.js_arm` is the reference. The number of joints is ``len(limits())``;
it must equal the number of movable joints of the arm's description (URDF) from its base link to
the wrist camera, which tours are planned with and calibrations are solved with.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class JointSample:
    """One feedback reading of an arm."""

    t: float  # wall-clock seconds (time.time()) at which the joints were measured
    q: tuple[float, ...]  # joint positions from the base outwards: rad (m for prismatic joints)
    controlled: bool = True  # the arm takes position commands from this computer
    fault: str | None = None  # a fault the arm reports; None when it reports none
    status: dict = field(default_factory=dict)  # driver-specific raw status, for the logs


class CommandDelay(str):
    """A command is late but may still be sent. Other communication problems are faults."""


@runtime_checkable
class StreamingArm(Protocol):
    """A position-controlled arm that follows streamed joint targets."""

    def connect(self) -> dict:
        """Open the arm without sending any motion command; returns information for the logs."""

    def close(self) -> None:
        """Release the connection; sends no motion command."""

    def read(self) -> JointSample | None:
        """The newest feedback, or None before any has arrived."""

    def limits(self) -> list[tuple[float, float]]:
        """(lower, upper) of every joint, in the units of ``JointSample.q``."""

    def motion_ready(self) -> list[str]:
        """Why the arm must not be moved now (empty when it may); sends nothing."""

    def take_control(self, hold_speed_percent: int) -> None:
        """Position control holding the current target, so nothing moves; later ``hold`` moves
        run at this percentage of the arm's speed."""

    def enter_stream(self, q: Sequence[float]) -> None:
        """Streaming position control, holding ``q``."""

    def send_stream(self, q: Sequence[float]) -> None:
        """The next streamed target: the arm follows it directly, without planning its own."""

    def leave_stream(self, q: Sequence[float]) -> None:
        """Back to the arm's own planned position control, holding ``q``."""

    def hold(self, q: Sequence[float]) -> None:
        """Move to and hold ``q`` with the arm's own planned position control."""

    def comm_problem(self) -> str | None:
        """A sticky communication fault, a transient CommandDelay, or None when healthy."""
