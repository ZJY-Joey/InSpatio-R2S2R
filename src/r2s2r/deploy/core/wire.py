# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""The ZMQ wire format between the station client and an execution-layer node.

Observation / action structs plus their msgpack-numpy pack/unpack, and the
control targets an action message can carry. ``r2s2r.deploy.runtime.transport.zmq``
(the client side) and execution-layer nodes such as ``r2s2r.deploy.robots.fake_common``
both import it from here. Only numpy and msgpack-numpy are needed, so it imports
cleanly on hosts without pyzmq.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from r2s2r.deploy.core import msgpack_numpy

_PACKER = msgpack_numpy.Packer()
COLLECTION_START_TARGET = "collect_start"
COLLECTION_STOP_TARGET = "collect_stop"
HIL_START_TARGET = "hil_start"
HIL_STOP_TARGET = "hil_stop"


@dataclasses.dataclass
class WireObservation:
    """One timestamped sensor frame published by an execution-layer node.

    Args:
        t: capture timestamp in seconds (monotonic at the source).
        images: observation_key -> [H, W, 3] uint8 array.
        state: actuator group_name -> joint position array.
        action: optional teleop action aligned with this frame (data-collection
            mode only), used as action_qpos by the collection API.
        eef: optional actuator group_name -> end-effector pose array.
        action_eef: optional teleop end-effector action aligned with this frame.
    """

    t: float
    images: dict[str, np.ndarray]
    state: dict[str, np.ndarray]
    action: np.ndarray | None = None
    eef: dict[str, np.ndarray] | None = None
    action_eef: np.ndarray | None = None
    hil_supported: bool = False
    hil_active: bool = False
    hil_error: str = ""
    operator_event: str = ""
    operator_event_id: int = 0


@dataclasses.dataclass
class WireAction:
    """One action command sent from the client to an execution-layer node.

    Args:
        t: client-side send timestamp in seconds.
        action: flat action vector (joint space, full robot DOF).
        target: "real", "sim", "collect_start", or "collect_stop".
        mode: Optional control mode. Collection start uses the teleop control
            source; HIL start uses the intervention mode.
    """

    t: float
    action: np.ndarray
    target: str = "real"
    mode: str | None = None


def pack_observation(obs: WireObservation) -> bytes:
    """Serialize a WireObservation to msgpack-numpy bytes for the SUB/PUB wire.

    Casts every state/eef/action array to float32 and includes optional fields only
    when present. Image arrays are packed as-is ([H, W, 3] uint8).

    Args:
        obs: the observation frame to encode.

    Returns:
        msgpack-packed payload bytes.
    """
    payload: dict = {
        "t": float(obs.t),
        "images": obs.images,
        "state": {k: np.asarray(v, dtype=np.float32) for k, v in obs.state.items()},
    }
    if obs.action is not None:
        payload["action"] = np.asarray(obs.action, dtype=np.float32)
    if obs.eef is not None:
        payload["eef"] = {k: np.asarray(v, dtype=np.float32) for k, v in obs.eef.items()}
    if obs.action_eef is not None:
        payload["action_eef"] = np.asarray(obs.action_eef, dtype=np.float32)
    payload["hil_supported"] = bool(obs.hil_supported)
    payload["hil_active"] = bool(obs.hil_active)
    if obs.hil_error:
        payload["hil_error"] = str(obs.hil_error)
    if obs.operator_event:
        payload["operator_event"] = str(obs.operator_event)
        payload["operator_event_id"] = int(obs.operator_event_id)
    return _PACKER.pack(payload)


def unpack_observation(payload: bytes) -> WireObservation:
    """Decode msgpack-numpy bytes back into a WireObservation.

    Required fields (t, images, state) are always present; optional fields decode to
    None when absent. Images are restored as uint8 [H, W, 3]; numeric arrays float32.

    Args:
        payload: msgpack-packed observation bytes from pack_observation.

    Returns:
        The reconstructed WireObservation.
    """
    raw = msgpack_numpy.unpackb(payload)
    action = raw.get("action")
    eef = raw.get("eef")
    action_eef = raw.get("action_eef")
    return WireObservation(
        t=float(raw["t"]),
        images={k: np.asarray(v) for k, v in raw["images"].items()},
        state={k: np.asarray(v, dtype=np.float32) for k, v in raw["state"].items()},
        action=None if action is None else np.asarray(action, dtype=np.float32),
        eef=(None if eef is None else {k: np.asarray(v, dtype=np.float32) for k, v in eef.items()}),
        action_eef=None if action_eef is None else np.asarray(action_eef, dtype=np.float32),
        hil_supported=bool(raw.get("hil_supported", False)),
        hil_active=bool(raw.get("hil_active", False)),
        hil_error=str(raw.get("hil_error", "")),
        operator_event=str(raw.get("operator_event", "")),
        operator_event_id=int(raw.get("operator_event_id", 0)),
    )


def pack_action(action: WireAction) -> bytes:
    """Serialize a WireAction (t, float32 action vector, target) to msgpack bytes."""
    payload = {
        "t": float(action.t),
        "action": np.asarray(action.action, dtype=np.float32),
        "target": action.target,
    }
    if action.mode is not None:
        payload["mode"] = action.mode
    return _PACKER.pack(payload)


def unpack_action(payload: bytes) -> WireAction:
    """Decode msgpack bytes into a WireAction (target defaults to "real")."""
    raw = msgpack_numpy.unpackb(payload)
    return WireAction(
        t=float(raw["t"]),
        action=np.asarray(raw["action"], dtype=np.float32),
        target=str(raw.get("target", "real")),
        mode=None if raw.get("mode") is None else str(raw["mode"]),
    )
