"""Provisional registration of a stationary UR arm from an offline RGB/RTDE handoff.

The controller reports base <- tool0 only with a zero active TCP. The hand-eye
input is flange <- color optical. The URDF root and the controller base differ.
All transforms map column vectors, lengths in metres, angles in radians.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.robot_description import MOVABLE, SIMULATION_SPEC, Description
from r2s2r.real2sim.importers.station_rig import CALIBRATION_SPEC, sha256_file


def factory_fk(dh, q) -> np.ndarray:
    """Standard DH, including the large cancelling offsets in the raw factory data."""
    values = np.asarray(dh, float)
    q = np.asarray(q, float)
    if values.shape != (4, 6) or q.shape != (6,) or not np.isfinite([*values, q]).all():
        raise ValueError("Expected four finite DH rows and six joint angles")
    pose = np.eye(4)
    for (zero, a, d, alpha), angle in zip(values.T, q, strict=True):
        c, s = np.cos(angle + zero), np.sin(angle + zero)
        ca, sa = np.cos(alpha), np.sin(alpha)
        pose = pose @ np.array(
            [
                [c, -s * ca, s * sa, a * c],
                [s, c * ca, -c * sa, a * s],
                [0, sa, ca, d],
                [0, 0, 0, 1],
            ]
        )
    return pose


def _rigid(matrix) -> np.ndarray:
    """Remove rounding error from a transcribed rotation, rejecting reflections."""
    pose = np.array(matrix, float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
    ):
        raise ValueError("Expected a finite homogeneous transform")
    u, _, vt = np.linalg.svd(pose[:3, :3])
    if np.linalg.det(u @ vt) < 0 or np.linalg.norm(u @ vt - pose[:3, :3]) > 1e-5:
        raise ValueError("Invalid rotation")
    pose[:3, :3] = u @ vt
    return pose


def difference(first, second) -> dict:
    from scipy.spatial.transform import Rotation

    delta = np.linalg.inv(first) @ second
    return {
        "mm": float(1000 * np.linalg.norm(delta[:3, 3])),
        "deg": float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude())),
    }


def _tilt(pose):
    return float(np.degrees(np.arccos(np.clip(pose[2, 2], -1, 1))))


def _camera(profile, parent, transform):
    lens = profile["intrinsics"]
    return {
        "parent": parent,
        f"T_{parent}_camera": {"matrix": transform.tolist()},
        "intrinsics": {
            "K": profile["K"],
            "D": lens["distortion_coefficients"],
            "width": lens["width"],
            "height": lens["height"],
        },
    }


def register(handoff: Path, urdf: Path, handeye: Path, out: Path) -> dict:
    """Freeze the first observed pose. Report later fits separately, never average them."""
    from scipy.spatial.transform import Rotation

    files = {k: handoff / f"{k}.json" for k in ("parameters", "geometry", "factory_kinematics")}
    data = {k: json.loads(path.read_text(encoding="utf-8")) for k, path in files.items()}
    params, factory = data["parameters"], data["factory_kinematics"]
    kin = params["robot_kinematics"]
    if params["geometry"] != data["geometry"] or kin["DH"] != factory["DH"]:
        raise ValueError("Snapshot and geometry/factory files disagree")
    offsets = [kin["tcp_offset_m_rotvec_rad"], *(s["tcp_offset"] for s in factory["samples"])]
    if np.array(offsets).shape != (len(offsets), 6) or np.any(offsets):
        raise ValueError("A nonzero active TCP needs an explicit tool0 transform")
    model = Description(urdf)
    joints = [j.name for j in model.path_to("tool0") if j.kind in MOVABLE]
    if len(joints) != 6 or model.joints["tool0"].parent != "flange":
        raise ValueError("Expected a six-axis UR description with flange -> tool0")
    carrier = model.joints["flange"].parent
    if any(j.kind != "fixed" for j in model.path_to("tool0", carrier) + model.path_to("base")):
        raise ValueError("End frames and controller base must be rigid")
    root_base = model.pose("base", {}, 1)[0]
    tool_flange = np.linalg.inv(model.joints["tool0"].origin)
    hand = json.loads(handeye.read_text(encoding="utf-8"))
    flange_wrist = _rigid(hand["T_flange_wrist"])
    tool_wrist = tool_flange @ flange_wrist
    carrier_wrist = model.joints["flange"].origin @ flange_wrist
    frames = []
    for obs in params["observations"]:
        state, fit = obs["robot"], obs["estimates_for_this_pose"]
        q = state["actual_q_rad"]
        tcp = factory_fk(factory["DH"], q)
        raw = state["actual_TCP_pose_m_rotvec_rad"]
        rtde = np.eye(4)
        rtde[:3, 3] = raw[:3]
        rtde[:3, :3] = Rotation.from_rotvec(raw[3:]).as_matrix()
        if not (
            np.allclose(tcp, rtde, atol=1e-8, rtol=0)
            and np.allclose(rtde, state["T_base_tcp"], atol=1e-8, rtol=0)
        ):
            raise ValueError(f"{obs['source']}: inconsistent zero-TCP telemetry or DH")
        values = dict(zip(joints, np.asarray(q)[:, None], strict=True))
        nominal = np.linalg.inv(root_base) @ model.pose("tool0", values, 1)[0]
        wrist, front = _rigid(fit["T_table_wrist"]), _rigid(fit["T_table_opst"])
        base = wrist @ np.linalg.inv(tcp @ tool_wrist)
        frames.append(
            {
                "source": obs["source"],
                "frame_pair": state["frame_pair"],
                "q_rad": q,
                "T_table_base": base.tolist(),
                "T_base_opst": (np.linalg.inv(base) @ front).tolist(),
                "T_base_tool0": tcp.tolist(),
                "T_table_opst": front.tolist(),
                "T_table_wrist": wrist.tolist(),
                "T_base_tool0_nominal": nominal.tolist(),
                "base_tilt_deg": _tilt(base),
                "without_tool_flange_tilt_deg": _tilt(wrist @ np.linalg.inv(tcp @ flange_wrist)),
                "factory_vs_rtde": difference(rtde, tcp),
                "nominal_vs_rtde": difference(rtde, nominal),
            }
        )
    anchor = frames[0]
    inputs = {
        k: {"sha256": sha256_file(path)}
        for k, path in {**files, "urdf": urdf, "handeye": handeye}.items()
    }
    provenance = {
        "status": "provisional",
        "source": anchor["source"],
        "inputs": inputs,
        "scope": "Static inspection only. Single pose, no independent base or mount validation.",
    }
    mapping = {"front": "opst_cam", "arm": "wrist_cam"}
    profiles = params["camera_profiles"]
    # R2S2R bases are poses of robot.base_link, not the UR controller's base.
    root = np.array(anchor["T_table_base"]) @ np.linalg.inv(root_base)
    cal = {
        **provenance,
        "spec": CALIBRATION_SPEC,
        "arms": {"arm": {"T_world_base": {"matrix": root.tolist()}, "base_link": model.root}},
        "cameras": {
            "front": _camera(profiles[mapping["front"]], "world", np.array(anchor["T_table_opst"])),
            "arm": _camera(profiles[mapping["arm"]], carrier, carrier_wrist),
        },
    }
    sim = {
        **provenance,
        "spec": SIMULATION_SPEC,
        "cameras": mapping,
        "table": data["geometry"]["table"],
        "robot": {
            "base_link": model.root,
            "gripper": {"tool_link": "tool0", "tool_point_m": [0, 0, 0], "fingers": {}},
            "drives": {"arm": {}},
        },
        "pending": ["grasp center", "finger joints", "drives", "contact parameters"],
    }
    result = {
        **provenance,
        "spec": "ur_snapshot/v0",
        "frames": frames,
        "handeye_source": hand.get("source"),
        "carrier": carrier,
        "joints": joints,
        "T_root_base": root_base.tolist(),
        "T_tool0_flange": tool_flange.tolist(),
        "T_tool0_wrist": tool_wrist.tolist(),
        "T_carrier_wrist": carrier_wrist.tolist(),
        "T_tool0_carrier": (tool_flange @ np.linalg.inv(model.joints["flange"].origin)).tolist(),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, record in (("calibration", cal), ("simulation", sim), ("registration", result)):
        (out / f"{name}.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return result
