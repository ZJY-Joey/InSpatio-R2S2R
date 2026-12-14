"""Code-as-policy interfaces: one zero-privilege policy contract for simulation and hardware.

See README.md in this directory for what belongs here.
"""

from r2s2r.policies.code_policy.interfaces import (
    Action,
    CameraFrame,
    EpisodeResult,
    HardwareTransport,
    LazyCameraMap,
    Observation,
    PolicyBase,
    TaskBackend,
)

__all__ = [
    "Action",
    "CameraFrame",
    "EpisodeResult",
    "HardwareTransport",
    "LazyCameraMap",
    "Observation",
    "PolicyBase",
    "TaskBackend",
]
