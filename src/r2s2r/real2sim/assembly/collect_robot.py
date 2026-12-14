"""The arms of a calibrated station as the robot files of a Stage-2 collection checkout.

A collection checkout (``inspatio.assets/v2``) describes its dual-arm robot with data files that
its code reads directly. This writes those files from a station calibration
(``r2s2r.piper_station_calibration/v0``, rigid model) and the robot description it was solved
with, in the checkout's own layout and names, so that they can replace the checkout's files as
they are. Every link, joint and camera name comes from the checkout's own files:

- ``<kinematics>/<arm>.urdf``: kinematics only, with the robot name, links and joints (names,
  types, order) of the checkout's file for that arm; a chain of fixed joints of the description
  between two of those links becomes one fixed joint; transforms and limits are the description's;
- ``<kinematics>/robot.json``: each arm's base pose and root pose in the robot frame, its joint
  limits and its links at rest in its base frame; joint lists, TCP and opening as the checkout's;
- ``<calibration>/camera_rig.json``: the checkout's cameras, in its schema and order, with this
  calibration's poses, intrinsics and record. The fixed camera is the checkout's camera without a
  ``T_<link>_optical``; an arm's camera is the one with it whose profile paths name that arm's prim;
- ``<calibration>/tool_frames.json``: the checkout's tool frames, checked against the description;
- ``assets/asset_manifest.json``: the checkout's manifest with the digests of those files.

The robot frame is the checkout's: the table plane lies at the scene's ``table_top_z_m``, and in
that plane the right arm's base sits where the checkout has it (its world anchor), with its
heading. Every other pose comes from the calibration. The checkout's robot USD is not written: it
still places the arms and the cameras where the checkout had them, which the report says.
"""

from __future__ import annotations

import copy
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from r2s2r.contracts.collect_assets import MANIFEST_SCHEMA, RobotKinematicsFile
from r2s2r.real2sim.assembly.collect_export import _rotmat_to_quat_xyzw
from r2s2r.real2sim.importers.robot_description import MOVABLE, Description, Joint
from r2s2r.real2sim.importers.station_rig import CALIBRATION_SPEC, sha256_file

ARMS = ("left", "right")
FIXED_CAMERA = "front"  # the calibration's camera on the station; the others are named by arm
URDF_EFFORT, URDF_VELOCITY = "100", "5"  # what the checkout's exporter writes on movable joints
TOOL_TOLERANCE_M = 1e-6
MOUNT_KEY = re.compile(r"^T_(?P<link>\w+)_optical$")  # a camera's pose in a link of an arm
TOOL_KEY = re.compile(r"^translation_in_(?P<link>\w+)_m$")  # a tool frame's offset in a link


def _inv(t: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = t[:3, :3].T
    out[:3, 3] = -t[:3, :3].T @ t[:3, 3]
    return out


def _rpy(rot: np.ndarray) -> list[float]:
    """URDF roll, pitch, yaw of ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    pitch = math.asin(max(-1.0, min(1.0, -float(rot[2, 0]))))
    if math.cos(pitch) > 1e-8:
        return [math.atan2(rot[2, 1], rot[2, 2]), pitch, math.atan2(rot[1, 0], rot[0, 0])]
    return [0.0, pitch, math.atan2(-rot[0, 1], rot[1, 1])]


def _quat_xyzw(rot: np.ndarray) -> list[float]:
    return _rotmat_to_quat_xyzw(rot).tolist()


def _pose7(t: np.ndarray) -> list[float]:
    return [float(v) for v in t[:3, 3]] + _quat_xyzw(t[:3, :3])


def _matrix(record: dict) -> np.ndarray:
    return np.array(record["matrix"], float)


def _newline(template: Path) -> str:
    """The line ending of the checkout's own copy of a file (some are committed with CRLF)."""
    return "\r\n" if template.is_file() and b"\r\n" in template.read_bytes() else "\n"


def _write_json(
    path: Path, data, indent: int, ascii_only: bool = False, newline: str = "\n"
) -> None:
    """As the checkout writes them: robot.json escaped to ASCII with indent 1 (its kinematics
    exporter), every other file UTF-8 with indent 2; each with the checkout's line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=indent, ensure_ascii=ascii_only) + "\n"
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))


@dataclass(frozen=True)
class Layout:
    """One arm as the checkout's kinematics file has it: robot name, links and joints in order."""

    name: str
    links: tuple[str, ...]
    joints: tuple[tuple[str, str, str, str], ...]  # (name, type, parent, child)

    @classmethod
    def load(cls, path: str | Path) -> Layout:
        root = ET.parse(path).getroot()
        joints = tuple(
            (
                j.get("name"),
                j.get("type"),
                j.find("parent").get("link"),
                j.find("child").get("link"),
            )
            for j in root.findall("joint")
        )
        return cls(root.get("name"), tuple(x.get("name") for x in root.findall("link")), joints)

    @property
    def root(self) -> str:
        children = {child for *_, child in self.joints}
        return next(link for link in self.links if link not in children)


class ArmDescription:
    """The checkout's links of one arm at rest (every joint at zero), in its base frame, from the
    robot description; the description's movable joint for each of the checkout's."""

    def __init__(self, urdf: str | Path, layout: Layout):
        name = Path(urdf).name
        self.description, self.layout = Description(urdf), layout
        missing = [link for link in layout.links if link not in self.description.links]
        if missing:
            raise ValueError(
                f"{name}: the checkout's arm has links this description lacks: {missing} "
                "(a flange spacer, for example, is a link of its own)"
            )
        base = self.description.pose(layout.root, {}, 1)[0]
        self.rest = {
            link: _inv(base) @ self.description.pose(link, {}, 1)[0] for link in layout.links
        }
        self.joints: dict[str, Joint] = {}
        for joint, kind, parent, child in layout.joints:
            path = self.description.path_to(child, parent)
            moving = [j for j in path if j.kind in MOVABLE]
            if kind == "fixed":
                if moving:
                    raise ValueError(
                        f"{name}: the checkout's fixed joint {joint} moves here: "
                        f"{[j.name for j in moving]}"
                    )
                continue
            if len(path) != 1 or path[0].name != joint or path[0].kind != kind:
                raise ValueError(
                    f"{name}: expected the {kind} joint {joint} directly between {parent} and "
                    f"{child}, found {[(j.name, j.kind) for j in path]}"
                )
            if path[0].limits is None:
                raise ValueError(f"{name}: joint {joint} has no limits")
            self.joints[joint] = path[0]

    def urdf(self) -> ET.ElementTree:
        robot = ET.Element("robot", name=self.layout.name)
        for link in self.layout.links:
            ET.SubElement(robot, "link", name=link)
        for name, kind, parent, child in self.layout.joints:
            origin = _inv(self.rest[parent]) @ self.rest[child]
            element = ET.SubElement(robot, "joint", name=name, type=kind)
            ET.SubElement(element, "parent", link=parent)
            ET.SubElement(element, "child", link=child)
            ET.SubElement(
                element,
                "origin",
                xyz=" ".join(repr(float(v)) for v in origin[:3, 3]),
                rpy=" ".join(repr(float(v)) for v in _rpy(origin[:3, :3])),
            )
            joint = self.joints.get(name)
            if joint is None:
                continue
            axis = joint.axis / np.linalg.norm(joint.axis)
            ET.SubElement(element, "axis", xyz=" ".join(repr(float(v)) for v in axis))
            lower, upper = joint.limits
            ET.SubElement(
                element,
                "limit",
                lower=repr(float(lower)),
                upper=repr(float(upper)),
                effort=URDF_EFFORT,
                velocity=URDF_VELOCITY,
            )
        ET.indent(robot)
        return ET.ElementTree(robot)


def load_rigid_calibration(path: str | Path, urdf: str | Path) -> dict:
    """A rigid ``calibration.json`` solved with exactly this robot description."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("spec") != CALIBRATION_SPEC:
        raise ValueError(f"{path}: expected spec {CALIBRATION_SPEC}, found {data.get('spec')!r}")
    for arm, record in data["arms"].items():
        if any(record.get("joint_offsets_rad", ())):
            raise ValueError(
                f"{path}: arm {arm} carries joint offsets; only the rigid calibration.json is "
                "exported"
            )
    solved_with = data.get("inputs", {}).get("urdf", {}).get("sha256")
    if solved_with != sha256_file(urdf):
        raise ValueError(
            f"{urdf} is not the robot description this calibration was solved with "
            f"(sha256 {solved_with})"
        )
    for name, camera in data["cameras"].items():
        if any(camera["intrinsics"].get("D", ())):
            raise ValueError(f"{path}: camera {name} has lens distortion, which is not modelled")
    return data


def wrist_link(camera: dict) -> str:
    """The link a calibrated arm camera is on, from its ``T_<link>_camera`` record."""
    keys = [k for k in camera if k.startswith("T_") and k.endswith("_camera")]
    if len(keys) != 1 or keys[0] == "T_world_camera":
        raise ValueError(f"not a camera on an arm: {sorted(camera)}")
    return keys[0][2 : -len("_camera")]


def camera_roles(rig: dict, prims: dict[str, str], links: set[str]) -> dict[str, str]:
    """The checkout's camera for each of the calibration's (the fixed one and each arm's)."""
    out: dict[str, str] = {}
    for name, camera in rig["cameras"].items():
        mounted = [m["link"] for k in camera if (m := MOUNT_KEY.match(k)) and m["link"] in links]
        if not mounted:
            role = FIXED_CAMERA
        else:
            paths = " ".join(
                str(profile.get(key, ""))
                for profile in camera.get("profiles", {}).values()
                for key in ("prim_path", "source_prim_path")
            )
            sides = [arm for arm in ARMS if f"/{prims[arm]}/" in paths]
            if len(sides) != 1:
                raise ValueError(f"camera {name}: its profile paths name no single arm's prim")
            role = sides[0]
        if role in out:
            raise ValueError(f"cameras {out[role]} and {name} both look like the {role} camera")
        out[role] = name
    if set(out) != {FIXED_CAMERA, *ARMS}:
        raise ValueError(
            f"the checkout's cameras {sorted(rig['cameras'])} are not one fixed "
            "camera and one on each arm"
        )
    return out


def anchor(
    world_right_base: np.ndarray,
    robot_right_base: np.ndarray,
    table_top_z_m: float,
    board_thickness_m: float,
) -> tuple[np.ndarray, float]:
    """``T_robot_world`` and its yaw (deg): z stays the table normal, the table top lands on
    ``table_top_z_m``, and the right base's position and heading in the table plane land on the
    checkout's. The calibration world lies on the first board's face, ``board_thickness_m``
    above the table."""

    def heading(t: np.ndarray) -> float:
        return math.atan2(t[1, 0], t[0, 0])

    yaw = heading(robot_right_base) - heading(world_right_base)
    c, s = math.cos(yaw), math.sin(yaw)
    out = np.eye(4)
    out[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    p = out[:3, :3] @ world_right_base[:3, 3]
    out[:3, 3] = [
        robot_right_base[0, 3] - p[0],
        robot_right_base[1, 3] - p[1],
        table_top_z_m + board_thickness_m,
    ]
    return out, math.degrees(yaw)


def _profile(camera: dict, intrinsics: dict, name: str) -> str:
    """Put the calibrated intrinsics into the checkout's profile of the same resolution."""
    size = [int(intrinsics["width"]), int(intrinsics["height"])]
    matches = [k for k, p in camera["profiles"].items() if list(p["resolution_wh"]) == size]
    if len(matches) != 1:
        raise ValueError(f"camera {name}: no single profile of {size[0]}x{size[1]}")
    profile = camera["profiles"][matches[0]]
    profile["K"] = [[float(v) for v in row] for row in intrinsics["K"]]
    profile["D"] = [float(v) for v in intrinsics["D"]]
    profile["source"] = str(intrinsics.get("source", "device factory calibration"))
    return matches[0]


def _report_numbers(report_path: Path) -> dict:
    """Verdict and wrist holdout accuracy of the rigid model, from the solve's report.json."""
    if not report_path.is_file():
        return {}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    accuracy = report.get("models", {}).get("rigid", {}).get("accuracy_mm", {})
    return {
        "verdict": report.get("verdict", {}).get("status"),
        "wrist_holdout_median_mm": {
            arm: accuracy.get(arm, {}).get("holdout", {}).get("median_mm") for arm in ARMS
        },
    }


def export_robot(
    calibration: str | Path,
    urdf: str | Path,
    collect_root: str | Path,
    out: str | Path,
    robot: str = "piper_dual",
    scene: str = "workcell_sh",
    select: bool = False,
) -> dict:
    """Write the checkout's robot files for ``robot`` under ``out`` (at the checkout's relative
    paths) and return what was written, from what, and how the frame was anchored."""
    calibration, urdf = Path(calibration), Path(urdf)
    collect_root, out = Path(collect_root), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    cal = load_rigid_calibration(calibration, urdf)
    manifest_path = collect_root / "assets" / "asset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{manifest_path}: expected schema {MANIFEST_SCHEMA}")
    entry = manifest["robots"][robot]
    kinematics_rel, calibration_rel = Path(entry["kinematics"]), Path(entry["calibration"])
    template_robot = json.loads((collect_root / kinematics_rel / "robot.json").read_text())
    template_rig = json.loads((collect_root / calibration_rel / "camera_rig.json").read_text())
    tool_frames = json.loads((collect_root / calibration_rel / "tool_frames.json").read_text())
    table_top_z = float(manifest["scenes"][scene]["table_top_z_m"])
    arms = {
        side: ArmDescription(
            urdf, Layout.load(collect_root / kinematics_rel / template_robot["arms"][side]["urdf"])
        )
        for side in ARMS
    }

    first_board = next(iter(cal["boards"].values()))
    world_bases = {a: _matrix(cal["arms"][a]["T_world_base"]) for a in ARMS}
    t_robot_world, yaw_deg = anchor(
        world_bases["right"],
        np.array(template_robot["arms"]["right"]["base_pose"], float),
        table_top_z,
        float(first_board.get("thickness_m", 0.0)),
    )
    bases = {a: t_robot_world @ world_bases[a] for a in ARMS}
    front = t_robot_world @ _matrix(cal["cameras"][FIXED_CAMERA]["T_world_camera"])
    board = t_robot_world @ _matrix(first_board["T_world_board"])

    # kinematics: the checkout's joint lists, TCP and opening; the arms from the calibration
    robot_json = {key: value for key, value in template_robot.items() if key != "arms"}
    robot_json["arms"] = {}
    listed_joints = [
        joint for key, names in robot_json.items() if key.endswith("_joints") for joint in names
    ]
    for side, arm in arms.items():
        for joint in listed_joints:
            if joint not in arm.joints:
                raise ValueError(f"the checkout's joint {joint} is not movable in {urdf.name}")
        if robot_json["tcp"]["link"] not in arm.rest:
            raise ValueError(f"the checkout's TCP link {robot_json['tcp']['link']} is unknown")
        robot_json["arms"][side] = {
            "urdf": template_robot["arms"][side]["urdf"],
            "prim": template_robot["arms"][side]["prim"],
            "root_pose": _pose7(bases[side]),
            "base_pose": bases[side].tolist(),
            "joint_limits": {
                name: [float(v) for v in arm.joints[name].limits]
                for name, *_ in arm.layout.joints
                if name in arm.joints
            },
            "usd_link_poses_in_base": {link: arm.rest[link].tolist() for link in arm.layout.links},
        }
    RobotKinematicsFile.model_validate(robot_json)

    # tool frames: the checkout's, where the description puts them where the checkout says
    for side, arm in arms.items():
        for frame, record in tool_frames.items():
            if not isinstance(record, dict):
                continue
            for key, value in record.items():
                match = TOOL_KEY.match(key)
                if match is None:
                    continue
                local = np.append(np.asarray(record["translation_m"], float), 1.0)
                there = _inv(arm.rest[match["link"]]) @ arm.rest[record["parent"]] @ local
                if np.abs(there[:3] - np.asarray(value, float)).max() > TOOL_TOLERANCE_M:
                    raise ValueError(
                        f"tool frame {frame} ({side}): the description puts it at "
                        f"{there[:3].round(6).tolist()} m in {match['link']}, the checkout at "
                        f"{value}"
                    )

    # cameras
    prims = {side: template_robot["arms"][side]["prim"] for side in ARMS}
    roles = camera_roles(
        template_rig, prims, {link for arm in arms.values() for link in arm.layout.links}
    )
    created = str(cal.get("created_utc", ""))
    stamp = created[:10].replace("-", "") or "undated"
    numbers = _report_numbers(calibration.parent / "report.json")
    rms = cal.get("metrics", {}).get("reprojection_rms_px", {})
    source = f"r2s2r piper solve: {calibration.name} sha256 {sha256_file(calibration)}"
    rig = copy.deepcopy(template_rig)
    profiles = {}
    for ours, theirs in roles.items():
        camera = rig["cameras"][theirs]
        for key in [k for k in camera if k.startswith("calibration_") and k.endswith("_rigid")]:
            del camera[key]
        if ours == FIXED_CAMERA:
            pose = front
            for side in ARMS:
                if f"T_{side}base_optical" in camera:
                    camera[f"T_{side}base_optical"] = (_inv(bases[side]) @ front).tolist()
            if "T_board_optical" in camera:
                camera["T_board_optical"] = (_inv(board) @ front).tolist()
            camera["calibration"] = {
                "date": created[:10],
                "method": "r2s2r: fixed ChArUco boards on the table and both arms' wrist tours; "
                "the fixed camera, the arm bases and the hand-eyes fitted (rigid model)",
                "reference": "board layout from the fixed camera; robot frame anchored on this "
                "checkout's right base and table top",
                "T_world_calibration_board": board.tolist(),
                "boards": {
                    name: {k: b[k] for k in ("type", "squares_x", "squares_y", "square_length_m")}
                    for name, b in cal["boards"].items()
                },
                "validation": {
                    "metric": "reprojection RMS px of the fitted and the never-fitted holdout views",
                    "rms_px": rms.get(FIXED_CAMERA),
                },
            }
        else:
            arm = arms[ours]
            link = wrist_link(cal["cameras"][ours])
            hand_eye = arm.rest[link] @ _matrix(cal["cameras"][ours][f"T_{link}_camera"])
            pose = bases[ours] @ hand_eye  # at rest, as the checkout records it
            for key in camera:
                match = MOUNT_KEY.match(key)
                if match is not None and match["link"] in arm.rest:
                    camera[key] = (_inv(arm.rest[match["link"]]) @ hand_eye).tolist()
            camera["calibration_method"] = "rigid_multi_board_hand_eye"
            if "translation_prior" in camera:
                camera["translation_prior"] = "none: estimated from the observations"
        camera["T_world_optical"] = pose.tolist()
        camera["T_optical_world"] = _inv(pose).tolist()
        profiles[theirs] = _profile(camera, cal["cameras"][ours]["intrinsics"], theirs)
        camera["extrinsic_status"] = f"R2S2R_RIGID_MULTI_BOARD_{stamp}"
        record = {"status": f"{created[:10]} r2s2r rigid calibration", "result": source}
        if ours != FIXED_CAMERA:
            record["validation_rms_px"] = (rms.get(ours) or {}).get("holdout")
            accuracy = numbers.get("wrist_holdout_median_mm", {}).get(ours)
            if accuracy is not None:
                record["wrist_holdout_median_mm"] = accuracy
        camera[f"calibration_{stamp}_rigid"] = record
    rig["robot_bases"] = {a: bases[a].tolist() for a in template_rig.get("robot_bases", ARMS)}
    rig["T_model_board"] = board.tolist()
    rig["T_board_model"] = _inv(board).tolist()
    rig["selected_for_current_workspace"] = bool(select)
    rig["status"] = f"R2S2R_RIGID_MULTI_BOARD_{numbers.get('verdict') or 'UNREVIEWED'}"
    rig["source"] = source
    rig["translation_priors_independently_measured"] = False
    rig["joint_bias_applied"] = False
    rig["calibration_limits"] = {
        "world_anchor": "this checkout's right base (position and heading in the table plane) "
        "and table top; everything else from the calibration",
        "board_thickness_m": float(first_board.get("thickness_m", 0.0)),
        "joint_offsets": "none (rigid model); the offset model is a diagnostic only",
        **{k: v for k, v in numbers.items() if k != "verdict"},
    }

    # write
    written = {}
    for side, arm in arms.items():
        rel = kinematics_rel / robot_json["arms"][side]["urdf"]
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        arm.urdf().write(path, encoding="utf-8", xml_declaration=True)
        written[str(rel)] = sha256_file(path)
    for rel, payload in {
        kinematics_rel / "robot.json": (robot_json, 1, True),
        calibration_rel / "camera_rig.json": (rig, 2, False),
        calibration_rel / "tool_frames.json": (tool_frames, 2, False),
    }.items():
        _write_json(out / rel, *payload, newline=_newline(collect_root / rel))
        written[str(rel)] = sha256_file(out / rel)
    new_manifest = copy.deepcopy(manifest)
    listed = set()
    for item in new_manifest.get("files", []):
        if item.get("path") in written:
            item["sha256"] = written[item["path"]]
            listed.add(item["path"])
    _write_json(
        out / "assets" / "asset_manifest.json", new_manifest, 2, newline=_newline(manifest_path)
    )
    return {
        "spec": "r2s2r.collect_robot_export/v0",
        "robot": robot,
        "scene": scene,
        "inputs": {
            "calibration": {"path": str(calibration), "sha256": sha256_file(calibration)},
            "urdf": {"path": str(urdf), "sha256": sha256_file(urdf)},
            "collect_manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        },
        "anchor": {
            "T_robot_world": t_robot_world.tolist(),
            "yaw_deg": round(yaw_deg, 6),
            "table_top_z_m": table_top_z,
        },
        "cameras": roles,
        "profiles": profiles,
        "files": written,
        "manifest_entries_updated": sorted(listed),
        "not_in_manifest": sorted(set(written) - listed),  # the checkout does not list them
        "not_written": "the checkout's robot USD still places the arms and cameras where the "
        "checkout had them; its simulation follows the USD, its planning follows robot.json",
    }
