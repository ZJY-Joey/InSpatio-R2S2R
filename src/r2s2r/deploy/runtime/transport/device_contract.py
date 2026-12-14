# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Wire contract between InSpatio and a device adapter node.

A device adapter is the separate hardware process that owns the arms (for
example ``src/r2s2r/hardware/piper/ros2``). InSpatio never talks to the
hardware itself. It reads one status topic and calls the services below under
``transport.device_service_namespace``. ``docs/deploy/device-adapter.md`` explains the
meaning of each item and how to trace a problem through it.
"""

# InSpatio operation name -> adapter service name, ``std_srvs/Trigger``.
TRIGGER_SERVICES = {
    "connect": "connect",
    "disconnect": "disconnect",
    "check_home": "check_home",
    "prepare": "prepare",
    "stop": "stop",
    "home_all": "home_all",
    "stop_motion": "stop_motion",
}
# Operations that authorize motion call ``std_srvs/SetBool`` with ``data=true``:
# ``start`` follows the leader arms, ``start_command`` follows joint targets that
# InSpatio publishes on each group's ``command_topic`` (policy deployment).
SETBOOL_SERVICES = {"start": "set_following", "start_command": "set_commanding"}

# Operations that never move an arm. InSpatio offers them whenever the adapter lists
# them. Every other operation also needs the simulator backend, or both
# ``stop_motion`` on the adapter and an entry in
# ``transport.device_hardware_operations``.
PASSIVE_OPERATIONS = frozenset({"connect", "disconnect", "check_home", "stop_motion"})

# Keys InSpatio keeps from the adapter's JSON status report (``std_msgs/String``).
STATUS_FIELDS = (
    "backend",  # "sim" or the hardware backend name
    "phase",  # disconnected, connected, preparing, ready, not_ready, following, homing, fault
    "reason",  # human-readable cause of the current phase
    "devices",  # per-role connection and health; a report without this dict is dropped
    "states",  # latest measured joint vector per role
    "teaching_holds",  # per-side provenance of the current teaching hold label
    "targets",  # latest accepted follower target per side
    "operations",  # operation names the adapter currently accepts
    "hold",  # {"state": inactive|requested|feedback_stable|failed, "started_ns", "reason"}
    "home",  # {"state": homing|confirmed|completed|stopped|failed, "id", "reason"}
    "last_follow_fault",  # most recent reason following was revoked
    "source",  # what steers the followers while following: "leader" or "command"
    "command_clipped",  # per side, policy targets projected onto the joint travel
    "monotonic_ns",  # adapter clock of this report; used to detect a fresh report
)

# A report older than this is shown as stale and enables nothing except stop.
STATUS_STALE_AFTER_S = 2.5


def label_origin_is_suspect(origin: str) -> bool:
    """An adapter marks a label it could not verify with an "unverified" origin (red QC)."""
    return origin.startswith("unverified")


def label_origin_is_saturated(origin: str) -> bool:
    """An adapter marks a label that could not follow the operator "saturated" (yellow QC).

    The follower was held back, for example at a joint limit, so the recorded action
    is what was commanded but not what the operator's hand asked for.
    """
    return origin.startswith("saturated")


def collection_label_origin(frame_id: str) -> str:
    """Provenance of a training action sample, from its JointState ``frame_id``.

    An adapter may publish action labels with ``frame_id`` ending in
    ``label.<origin>`` (for example ``label.accepted`` or ``label.paused_hold``).
    Topics without that suffix have no provenance and return "".
    """
    leaf = frame_id.rsplit("/", 1)[-1]
    return leaf.removeprefix("label.") if leaf.startswith("label.") else ""
