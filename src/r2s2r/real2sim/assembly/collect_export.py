"""Export Stage-1 real2sim assets into the split robot/scene/object layout used by Stage-2 data
collection (``inspatio.assets/v2`` + ``inspatio.mounts/v1``).

``prepare_export`` runs in pure Python (no Isaac Sim required): it maps the calibrated station and
optional task objects into a repeatable canonical table frame, writes pure-kinematics URDFs,
``kinematics/robot.json``, ``calibration/camera_rig.json``, ``calibration/tool_frames.json``,
``mounts.json``, ``asset_manifest.json`` and an ``export-plan.json`` consumed by OpenUSD.

``author_export`` runs where OpenUSD's Python (``pxr``) is available: it authors independent
``robot.usda`` (``/Robot``) and ``scene.usda`` (``/World``), joins them in
``mount_<robot>.usda``, wraps each object/container as a standalone rigid-body USD, updates the
prim paths discovered on the stage, and writes exact SHA-256 digests into ``asset_manifest.json``.
Camera profile paths address the exported mount; ``collect_paths.json`` also records the frames
relative to the robot root. Composition dependency lists report external layer asset paths.
"""

from __future__ import annotations

import datetime
import json
import shutil
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from r2s2r.contracts.collect_assets import (
    MANIFEST_SCHEMA,
    MOUNTS_SCHEMA,
    ROBOT_ROOT_NAME,
    AssetManifestFile,
    MountsFile,
    RobotKinematicsFile,
)
from r2s2r.real2sim.assembly import station_layer
from r2s2r.real2sim.assembly.world import Task
from r2s2r.real2sim.importers import object_asset
from r2s2r.real2sim.importers.robot_description import MOVABLE, Arm, Description
from r2s2r.real2sim.importers.station_rig import relative, sha256_file
from r2s2r.real2sim.importers.usd_reference import mount_object

DEFAULT_CLIPPING_RANGE_M = [0.02, 20.0]
DEFAULT_FOCAL_LENGTH_MM = 18.0
DEFAULT_SPAWN_CLEARANCE_M = 0.0005
OPTICAL_TO_USD = station_layer.OPTICAL_TO_USD
MOUNTED_ROBOT_PATH = f"/World/{ROBOT_ROOT_NAME}"


def _is_same_or_descendant(path: str, ancestor: str) -> bool:
    return path == ancestor or path.startswith(ancestor + "/")


def _palm_excluded_subtrees(
    palm_path: str,
    finger_paths: Iterable[str],
    tool_path: str | None = None,
    mount_path: str | None = None,
) -> set[str]:
    """Subtree paths under ``palm_path`` excluded from palm convex decomposition.

    Excludes every finger subtree plus any dedicated camera-mount branch strictly below
    ``palm_path`` (walking up from ``mount_path`` while staying off the palm/tool/finger spine).
    """
    excluded = set(finger_paths)
    if not mount_path or not mount_path.startswith(palm_path + "/"):
        return excluded
    keep_targets = [p for p in (*finger_paths, tool_path) if p]
    cur = mount_path
    while True:
        parent = cur.rsplit("/", 1)[0]
        if parent == palm_path or not parent.startswith(palm_path + "/"):
            break
        if any(_is_same_or_descendant(target, parent) for target in keep_targets):
            break
        cur = parent
    if not any(_is_same_or_descendant(target, cur) for target in keep_targets):
        excluded.add(cur)
    return excluded


def _rotmat_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> unit quaternion [qx, qy, qz, qw] (Shepperd's method)."""
    r = np.asarray(rot, float)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    quat = np.array([qx, qy, qz, qw], float)
    quat /= np.linalg.norm(quat)
    if quat[3] < 0.0:
        quat = -quat
    return quat


def _pose7_xyzw(matrix: np.ndarray) -> list[float]:
    """4x4 rigid matrix -> [x, y, z, qx, qy, qz, qw] (Isaac Lab 3.0 convention)."""
    matrix = np.asarray(matrix, float)
    quat = _rotmat_to_quat_xyzw(matrix[:3, :3])
    return [*(float(v) for v in matrix[:3, 3]), *(float(v) for v in quat)]


def _quat_xyzw_to_rotmat(quat) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat)
    norm = float(np.sqrt(x * x + y * y + z * z + w * w))
    if norm <= 1e-12:
        raise ValueError("quaternion norm must be positive")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        float,
    )


def _pose_from_xy_yaw(x: float, y: float, z: float, yaw_deg: float) -> np.ndarray:
    yaw = np.radians(float(yaw_deg))
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    matrix = np.eye(4)
    matrix[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    matrix[:3, 3] = [float(x), float(y), float(z)]
    return matrix


def _pose_from_entry(entry: dict) -> np.ndarray:
    """Parse a 4x4 rigid pose from a registration entry (4x4 matrix, quaternion, or RPY/yaw)."""
    if "matrix" in entry:
        matrix = np.asarray(entry["matrix"], float)
        if matrix.shape != (4, 4):
            raise ValueError(f"pose matrix must be 4x4, got {matrix.shape}")
        return matrix
    if "quat_xyzw" in entry or "quat_wxyz" in entry:
        matrix = np.eye(4)
        matrix[:3, 3] = [float(entry["x"]), float(entry["y"]), float(entry["z"])]
        if "quat_xyzw" in entry:
            matrix[:3, :3] = _quat_xyzw_to_rotmat(entry["quat_xyzw"])
        else:
            w, x, y, z = entry["quat_wxyz"]
            matrix[:3, :3] = _quat_xyzw_to_rotmat((x, y, z, w))
        return matrix
    if "roll_deg" in entry or "pitch_deg" in entry:
        r = float(np.radians(float(entry.get("roll_deg", 0.0))))
        p = float(np.radians(float(entry.get("pitch_deg", 0.0))))
        y = float(np.radians(float(entry.get("yaw_deg", 0.0))))
        rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(r), -np.sin(r)], [0.0, np.sin(r), np.cos(r)]])
        ry = np.array([[np.cos(p), 0.0, np.sin(p)], [0.0, 1.0, 0.0], [-np.sin(p), 0.0, np.cos(p)]])
        rz = np.array([[np.cos(y), -np.sin(y), 0.0], [np.sin(y), np.cos(y), 0.0], [0.0, 0.0, 1.0]])
        matrix = np.eye(4)
        matrix[:3, :3] = rz @ ry @ rx
        matrix[:3, 3] = [float(entry["x"]), float(entry["y"]), float(entry["z"])]
        return matrix
    return _pose_from_xy_yaw(entry["x"], entry["y"], entry["z"], entry.get("yaw_deg", 0.0))


def _collect_settings(record: dict, robot_name: str | None, scene_name: str | None) -> dict:
    cfg = dict(record.get("collect", {}))
    arms = list(record["arms"])
    default_arm_prims = {side: f"{side.capitalize()}Robot" for side in arms}
    arm_prims = {**default_arm_prims, **cfg.get("arm_prims", {})}

    default_cam_names = {}
    for view in record["cameras"].values():
        raw = view["name"]
        default_cam_names[raw] = "top" if view["role"] == "front" else f"{view['arm']}_wrist"
    camera_names = {**default_cam_names, **cfg.get("camera_names", {})}

    walls = {"left": "LeftWall", "back": "Backdrop", **cfg.get("walls", {})}
    return {
        "robot_name": robot_name or cfg.get("robot_name", "station_robot"),
        "scene_name": scene_name or cfg.get("scene_name", "station_scene"),
        "origin_in_bases_m": [float(v) for v in cfg.get("origin_in_bases_m", [0.0, 0.0])],
        "arm_prims": arm_prims,
        "camera_names": camera_names,
        "wrist_camera_mount_link": cfg.get("wrist_camera_mount_link"),
        "head_camera_mount": cfg.get("head_camera_mount", "top_Mount"),
        "head_camera_housing": cfg.get("head_camera_housing", "GlobalD435"),
        "camera_prim_name": cfg.get("camera_prim_name", "Camera_640x480"),
        "walls": walls,
    }


def _arm_kinematics_entry(
    side: str,
    arm_record: dict,
    arm_model: Arm,
    arm_prim: str,
    t_canon_world: np.ndarray,
    kinematics_dir: Path,
) -> dict:
    desc = arm_model.description
    urdf_name = f"{side}.urdf"
    desc.export_kinematics_urdf(
        kinematics_dir / urdf_name,
        robot_name=f"arm_{side}",
        root_link=arm_model.base_link,
    )
    world_from_base = np.asarray(arm_record["world_from_base"], float)
    world_from_root = np.asarray(arm_record["world_from_root"], float)
    canon_from_base = t_canon_world @ world_from_base
    canon_from_root = t_canon_world @ world_from_root

    base_pose_in_root = desc.pose(arm_model.base_link, {}, 1)[0]
    root_from_base_inv = np.linalg.inv(base_pose_in_root)
    links = desc.subtree_links(arm_model.base_link)
    link_poses_in_base = {
        link: (root_from_base_inv @ desc.pose(link, {}, 1)[0]).tolist() for link in links
    }

    limits: dict[str, list[float]] = {}
    for joint in desc.joints.values():
        if joint.kind in MOVABLE and joint.name in arm_model.dof_names:
            if joint.limits is not None:
                limits[joint.name] = [float(joint.limits[0]), float(joint.limits[1])]
            else:
                limits[joint.name] = [-np.pi, np.pi]

    return {
        "urdf": urdf_name,
        "prim": arm_prim,
        "root_pose": _pose7_xyzw(canon_from_root),
        "base_pose": canon_from_base.tolist(),
        "joint_limits": limits,
        "usd_link_poses_in_base": link_poses_in_base,
    }


def _wrist_mount_transform(
    desc: Description, wrist_link: str, mount_link: str | None
) -> tuple[str, np.ndarray]:
    """Return (chosen_mount_link, T_mount_from_wrist) so camera poses stay exact."""
    chosen = mount_link if (mount_link and mount_link in desc.links) else wrist_link
    t_root_wrist = desc.pose(wrist_link, {}, 1)[0]
    t_root_mount = desc.pose(chosen, {}, 1)[0]
    return chosen, np.linalg.inv(t_root_mount) @ t_root_wrist


def _object_manifest_entry(
    name: str,
    item_record: dict,
    rel_usd: str,
    pose_world: np.ndarray,
    t_canon_world: np.ndarray,
    table_top_z_m: float,
) -> tuple[str, dict]:
    extent = np.asarray(item_record["extent_m"], float)
    pose_canon = t_canon_world @ pose_world
    role = item_record.get("role", "object")
    mass_kg = float(item_record["physics"]["mass_kg"])
    if role == "container":
        container = item_record.get("container")
        if container is None:
            half_xy = ((extent[1, :2] - extent[0, :2]) / 2.0 * 0.9).tolist()
            container = {
                "inner_half_extent_m": [float(half_xy[0]), float(half_xy[1])],
                "rim_height_m": float(extent[1, 2] - extent[0, 2]),
                "floor_top_m": float(max(0.0, -extent[0, 2])),
            }
        # Layout and collision checks use symmetric half widths about the container origin.
        # Enclose both sides even when the measured hull is slightly off centre.
        outer_xy = np.abs(extent[:, :2]).max(axis=0)
        inner_xy = np.asarray(container["inner_half_extent_m"], float)
        return "containers", {
            "usd": rel_usd,
            "default_pose": pose_canon.tolist(),
            "inner_half_extent_m": inner_xy.tolist(),
            "outer_half_extent_m": outer_xy.tolist(),
            "wall_thickness_m": float((outer_xy - inner_xy).max()),
            "rim_height_m": float(container["rim_height_m"]),
            "floor_top_m": float(container["floor_top_m"]),
            "mass_kg": mass_kg,
        }
    labels = item_record.get("labels", {})
    return "objects", {
        "usd": rel_usd,
        "label_zh": str(labels.get("zh", name)),
        "label_en": str(labels.get("en", name.replace("_", " "))),
        "mass_kg": mass_kg,
        "bounds_m": extent.tolist(),
        "hull_m": item_record["hull_m"],
        "default_pose": pose_canon.tolist(),
        "collision_matches_release": True,
    }


def _default_resting_pose(item_record: dict, t_canon_world: np.ndarray, index: int) -> np.ndarray:
    """Fallback stable upright pose in world frame when no registered poses.json is given."""
    extent = np.asarray(item_record["extent_m"], float)
    z_canon = -float(extent[0, 2]) + DEFAULT_SPAWN_CLEARANCE_M
    x_canon = -0.20 + 0.15 * index
    pose_canon = _pose_from_xy_yaw(x_canon, 0.0, z_canon, 0.0)
    return np.linalg.inv(t_canon_world) @ pose_canon


def _transform_points_2d(points, t_canon_world: np.ndarray, z: float) -> list[list[float]]:
    pts = np.asarray(points, float).reshape(-1, 2)
    hom = np.c_[pts, np.full(len(pts), float(z)), np.ones(len(pts))]
    out = (hom @ t_canon_world.T)[:, :2]
    return out.tolist()


def _refresh_manifest_files(assets_root: Path, manifest: dict) -> dict:
    """List every file under ``assets_root`` (except ``asset_manifest.json``) with SHA-256."""
    export_root = assets_root.parent
    files = []
    for path in sorted(assets_root.rglob("*")):
        if not path.is_file() or path.name == "asset_manifest.json":
            continue
        files.append(
            {
                "path": path.relative_to(export_root).as_posix(),
                "sha256": sha256_file(path),
            }
        )
    manifest["files"] = files
    validated = AssetManifestFile.model_validate(manifest).model_dump(by_alias=True)
    (assets_root / "asset_manifest.json").write_text(
        json.dumps(validated, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return validated


def prepare_export(
    station: str | Path,
    out_dir: str | Path,
    *,
    task: str | Path | None = None,
    poses: str | Path | None = None,
    robot_name: str | None = None,
    scene_name: str | None = None,
    flatten: bool = True,
) -> dict:
    """Prepare the Stage-2 collect asset tree and OpenUSD authoring plan in pure Python.

    Writes ``kinematics/``, ``calibration/``, ``mounts.json``, ``asset_manifest.json`` and
    ``export-plan.json``. Running ``author_export`` next creates the USD files, syncs any
    stage-discovered prim paths back into the JSON files, and refreshes SHA-256 hashes.
    """
    st = station_layer.Station(station)
    record = st.record
    station_dir = st.path.parent
    out = Path(out_dir)
    assets_root = out / "assets"

    settings = _collect_settings(record, robot_name, scene_name)
    r_name, s_name = settings["robot_name"], settings["scene_name"]
    robot_dir = assets_root / "robots" / r_name
    scene_dir = assets_root / "scenes" / s_name
    kin_dir = robot_dir / "kinematics"
    cal_dir = robot_dir / "calibration"
    tex_dir = scene_dir / "table_textures"
    for folder in (kin_dir, cal_dir, tex_dir):
        folder.mkdir(parents=True, exist_ok=True)

    bases = {
        side: np.asarray(arm["world_from_base"], float) for side, arm in record["arms"].items()
    }
    table_z = float(record["table"]["z_m"])
    t_canon_world = station_layer.canonical_frame(
        bases, table_z=table_z, origin_in_bases_m=tuple(settings["origin_in_bases_m"])
    )

    first_arm = next(iter(record["arms"].values()))
    arm_joints = list(first_arm["joints"])
    finger_joints = list(first_arm["fingers"])
    max_opening = float(first_arm.get("max_opening_m", 0.1))
    tcp_link = str(first_arm["tool_link"])
    tcp_offset = [float(v) for v in first_arm.get("tcp_point_m", first_arm["tool_point_m"])]

    arms_kin = {}
    arms_plan = {}
    robot_bases_canon = {}
    mount_links: dict[str, tuple[str, np.ndarray]] = {}
    for side, arm_record in record["arms"].items():
        arm_model = st.arms[side]
        arm_prim = settings["arm_prims"][side]
        arms_kin[side] = _arm_kinematics_entry(
            side, arm_record, arm_model, arm_prim, t_canon_world, kin_dir
        )
        robot_bases_canon[side] = arms_kin[side]["base_pose"]
        chosen_mount, t_mount_wrist = _wrist_mount_transform(
            arm_model.description, arm_record["wrist_link"], settings["wrist_camera_mount_link"]
        )
        mount_links[side] = (chosen_mount, t_mount_wrist)
        arms_plan[side] = {
            "prim": arm_prim,
            "usd": relative(station_dir / arm_record["usd"], out),
            "base_link": arm_record["base_link"],
            "wrist_link": arm_record["wrist_link"],
            "tool_link": arm_record["tool_link"],
            "camera_mount_link": chosen_mount,
            "finger_links": list(arm_record["finger_links"]),
            "palm_link": arm_record.get("palm_link", arm_record["tool_link"]),
            "palm_decomposition": arm_record.get("palm_decomposition"),
            "finger_contact": arm_record.get("finger_contact"),
            "world_from_root": (
                t_canon_world @ np.asarray(arm_record["world_from_root"], float)
            ).tolist(),
            "drives": arm_record["drives"],
        }

    robot_contract = RobotKinematicsFile.from_parts(
        arm_joints=arm_joints,
        finger_joints=finger_joints,
        max_opening_m=max_opening,
        tcp={
            "name": "JawTipMidpoint",
            "link": tcp_link,
            "offset_m": tcp_offset,
            "axes": "z approach, y gripper closing",
        },
        arms=arms_kin,
    )
    (kin_dir / "robot.json").write_text(
        json.dumps(robot_contract.model_dump(by_alias=True), indent=1) + "\n", encoding="utf-8"
    )

    # Cameras: head camera in canonical frame, wrist cameras attached under chosen mount link.
    cameras_rig = {}
    cameras_plan = {}
    camera_rigs_table = {}
    cam_prim_name = settings["camera_prim_name"]
    for ds_key, view in record["cameras"].items():
        raw_name = view["name"]
        col_name = settings["camera_names"][raw_name]
        kmat = np.asarray(view["K"], float)
        width, height = int(view["size"][0]), int(view["size"][1])
        pose = np.asarray(view["pose"], float)
        if view["role"] == "front":
            t_canon_opt = t_canon_world @ pose
            frame_rel = f"{settings['head_camera_mount']}/OpticalFrame/{cam_prim_name}"
            move_rel = [settings["head_camera_mount"], settings["head_camera_housing"]]
            cameras_rig[col_name] = {
                "T_world_optical": t_canon_opt.tolist(),
                "T_optical_world": np.linalg.inv(t_canon_opt).tolist(),
                "profiles": {
                    "vga": {
                        "prim_path": f"{MOUNTED_ROBOT_PATH}/{frame_rel}",
                        "resolution_wh": [width, height],
                        "K": kmat.tolist(),
                        "D": [0.0, 0.0, 0.0, 0.0, 0.0],
                        "source": "calibrated station record",
                        "focal_length_mm": DEFAULT_FOCAL_LENGTH_MM,
                        "render_clipping_range_m": list(DEFAULT_CLIPPING_RANGE_M),
                    }
                },
            }
            cameras_plan[col_name] = {
                "role": "head",
                "dataset_key": ds_key,
                "arm": None,
                "mount_prim": settings["head_camera_mount"],
                "housing_prim": settings["head_camera_housing"],
                "camera_prim_name": cam_prim_name,
                "K": kmat.tolist(),
                "size": [width, height],
                "pose_optical": t_canon_opt.tolist(),
            }
            camera_rigs_table[col_name] = {"role": "head", "frame": frame_rel, "move": move_rel}
        else:
            side = view["arm"]
            arm_model = st.arms[side]
            arm_prim = settings["arm_prims"][side]
            chosen_mount, t_mount_wrist = mount_links[side]
            t_mount_opt = t_mount_wrist @ pose
            t_world_opt_home = (
                arm_model.link(view["link"], np.zeros((1, len(arm_joints) + 1)))[0] @ pose
            )
            t_canon_opt_home = t_canon_world @ t_world_opt_home
            frame_rel = f"{arm_prim}/{chosen_mount}/SensorRig/OpticalFrame/{cam_prim_name}"
            move_rel = [
                f"{arm_prim}/{chosen_mount}/SensorRig",
                f"{arm_prim}/{chosen_mount}/Housing",
            ]
            wrist_key = f"T_{view['link']}_optical"
            cameras_rig[col_name] = {
                "T_world_optical": t_canon_opt_home.tolist(),
                "T_optical_world": np.linalg.inv(t_canon_opt_home).tolist(),
                wrist_key: pose.tolist(),
                "profiles": {
                    "vga": {
                        "prim_path": f"{MOUNTED_ROBOT_PATH}/{frame_rel}",
                        "resolution_wh": [width, height],
                        "K": kmat.tolist(),
                        "D": [0.0, 0.0, 0.0, 0.0, 0.0],
                        "source": "calibrated station record",
                        "focal_length_mm": DEFAULT_FOCAL_LENGTH_MM,
                        "render_clipping_range_m": list(DEFAULT_CLIPPING_RANGE_M),
                    }
                },
            }
            cameras_plan[col_name] = {
                "role": "wrist",
                "dataset_key": ds_key,
                "arm": side,
                "arm_prim": arm_prim,
                "mount_link": chosen_mount,
                "camera_prim_name": cam_prim_name,
                "K": kmat.tolist(),
                "size": [width, height],
                "pose_optical_in_mount": t_mount_opt.tolist(),
            }
            camera_rigs_table[col_name] = {"role": "wrist", "frame": frame_rel, "move": move_rel}

    camera_rig_json = {
        "default_profile": "vga",
        "cameras": cameras_rig,
        "conventions": (
            "column vectors; T_A_B maps B to A; USD row matrix = transpose(T); "
            "T_world_USD_camera = T_world_optical @ diag(1,-1,-1,1)"
        ),
        "robot_bases": robot_bases_canon,
        "source": record.get("source", {}),
    }
    (cal_dir / "camera_rig.json").write_text(
        json.dumps(camera_rig_json, indent=1) + "\n", encoding="utf-8"
    )

    first_model = next(iter(st.arms.values()))
    wrist_link = first_arm["wrist_link"]
    t_wrist_tool = (
        np.linalg.inv(first_model.description.pose(wrist_link, {}, 1)[0])
        @ first_model.description.pose(tcp_link, {}, 1)[0]
    )
    tcp_in_wrist = (
        t_wrist_tool[:3, :3] @ np.asarray(tcp_offset, float) + t_wrist_tool[:3, 3]
    ).tolist()
    tool_frames_json = {
        "schema_version": 2,
        "default_frame": "Flange",
        "grasp_frame": "JawTipMidpoint",
        "transform_convention": (
            "Column vectors; T_A_B maps coordinates in B into A. "
            "Translations are meters; quaternion order is wxyz."
        ),
        "Flange": {
            "relative_prim_path": wrist_link,
            "parent": wrist_link,
            "translation_m": [0.0, 0.0, 0.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "status": "active",
        },
        "JawTipMidpoint": {
            "parent": tcp_link,
            "relative_prim_path": f"{tcp_link}/JawTipMidpoint",
            "translation_m": tcp_offset,
            f"translation_in_{wrist_link}_m": [float(v) for v in tcp_in_wrist],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "status": "active",
        },
        "gripper_opening_convention": "total_opening_m = finger0 - finger1",
    }
    (cal_dir / "tool_frames.json").write_text(
        json.dumps(tool_frames_json, indent=1) + "\n", encoding="utf-8"
    )

    # Scene geometry in canonical frame (table top at z = 0).
    table_corners_canon = _transform_points_2d(record["table"]["corners_m"], t_canon_world, table_z)
    tc = np.asarray(table_corners_canon, float)
    slab = float(record["table"]["thickness_m"])
    table_bounds_m = [
        [float(tc[:, 0].min()), float(tc[:, 1].min()), -slab],
        [float(tc[:, 0].max()), float(tc[:, 1].max()), 0.0],
    ]
    copied_texture = None
    src_tex = record["table"].get("texture")
    catalog_materials: dict[str, dict] = {}
    if src_tex:
        tex_src_path = (station_dir / src_tex).resolve()
        if tex_src_path.is_file():
            dst_tex = scene_dir / tex_src_path.name
            shutil.copy2(tex_src_path, dst_tex)
            copied_texture = f"./{dst_tex.name}"
            shutil.copy2(tex_src_path, tex_dir / "calibrated_table.png")
            catalog_materials["calibrated_table"] = {
                "file": "calibrated_table.png",
                "roughness": 0.55,
            }
    (tex_dir / "catalog.json").write_text(
        json.dumps({"materials": catalog_materials}, indent=1) + "\n", encoding="utf-8"
    )

    panels_canon = [
        {
            "foot_m": _transform_points_2d(panel["foot_m"], t_canon_world, table_z),
            "height_m": float(panel["height_m"]),
            "rgb": [float(c) for c in panel["rgb"]],
            **({"name": panel["name"]} if "name" in panel else {}),
        }
        for panel in record["surroundings"].get("panels", [])
    ]

    walls = settings["walls"]
    wall_panels, _, _ = _assign_wall_panels(panels_canon, table_bounds_m, walls)
    # The wall face towards the table is the largest x / smallest y of the authored quad.
    left_wall_x = max(x for x, _ in wall_panels[walls["left"]]["foot_m"])
    backdrop_y = min(y for _, y in wall_panels[walls["back"]]["foot_m"])

    mount_filename = f"mount_{r_name}.usda"
    no_collision_initial = [
        ["Table", f"{settings['arm_prims'][side]}/{arm_record['base_link']}"]
        for side, arm_record in record["arms"].items()
    ]
    mounts_contract = MountsFile.model_validate(
        {
            "schema": MOUNTS_SCHEMA,
            "frames": {
                "scene": "Canonical scene frame (/World): z up, table top at z = 0.0 m.",
                "robot": (
                    f"Robot frame (/{ROBOT_ROOT_NAME}): "
                    "aligned with scene frame when T_scene_robot is identity."
                ),
            },
            "robots": {
                r_name: {
                    "usd": mount_filename,
                    "T_scene_robot": np.eye(4).tolist(),
                    "no_collision": no_collision_initial,
                    "date": datetime.date.today().isoformat(),
                    "source": "Exported by r2s2r world export in canonical bases-aligned table frame.",
                }
            },
        }
    )
    (scene_dir / "mounts.json").write_text(
        json.dumps(mounts_contract.model_dump(by_alias=True), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )

    # Objects and containers (optional).
    objects_manifest: dict[str, dict] = {}
    containers_manifest: dict[str, dict] = {}
    objects_plan: dict[str, dict] = {}
    if task is not None:
        loaded_task = Task(task)
        registered = json.loads(Path(poses).read_text(encoding="utf-8")) if poses else None
        for idx, (obj_name, item) in enumerate(loaded_task.objects.items()):
            role = item.record.get("role", "object")
            if registered and obj_name in registered.get("objects", {}):
                fpose = registered["objects"][obj_name]["final"]
                pose_world = _pose_from_entry(fpose)
                pose_source = "registered"
            else:
                pose_world = _default_resting_pose(item.record, t_canon_world, idx)
                pose_source = "default_fallback"
            rel_sub = (
                f"assets/objects/{obj_name}/model.usda"
                if role == "container"
                else f"assets/objects/products/{obj_name}/model.usda"
            )
            bucket, entry = _object_manifest_entry(
                obj_name, item.record, rel_sub, pose_world, t_canon_world, 0.0
            )
            entry["physics"] = item.record["physics"]
            entry["source"] = item.record["source"]
            if bucket == "containers":
                containers_manifest[obj_name] = entry
            else:
                objects_manifest[obj_name] = entry
            objects_plan[obj_name] = {
                "role": role,
                "source_usd": relative(item.folder / item.record["usd"], out),
                "out_usd": rel_sub,
                "pose_source": pose_source,
                "physics": item.record["physics"],
                "collider_mode": item.record.get(
                    "collider_mode",
                    "convexDecomposition" if role == "container" else "convexHull",
                ),
            }

    for alias, target in record.get("collect", {}).get("constructor_aliases", {}).items():
        if (
            target not in objects_manifest
            or alias in objects_manifest
            or alias in containers_manifest
        ):
            raise ValueError(f"invalid constructor-only asset alias {alias!r} -> {target!r}")
        objects_manifest[alias] = {
            **objects_manifest[target],
            "constructor_only": True,
            "alias_of": target,
        }

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "provenance": {
            "source": "Generated by r2s2r world export from calibrated Stage-1 station and assets.",
            "station_source": record.get("source", {}),
        },
        "scenes": {
            s_name: {
                "usd": f"assets/scenes/{s_name}/scene.usda",
                "mounts": f"assets/scenes/{s_name}/mounts.json",
                "table_top_z_m": 0.0,
                "table_bounds_m": table_bounds_m,
                "left_wall_x_m": left_wall_x,
                "backdrop_y_m": backdrop_y,
                "table_textures": f"assets/scenes/{s_name}/table_textures",
            }
        },
        "robots": {
            r_name: {
                "usd": f"assets/robots/{r_name}/robot.usda",
                "kinematics": f"assets/robots/{r_name}/kinematics",
                "calibration": f"assets/robots/{r_name}/calibration",
            }
        },
        "objects": objects_manifest,
        "containers": containers_manifest,
        "files": [],
    }
    _refresh_manifest_files(assets_root, manifest)

    plan = {
        "visual_fixtures": record.get("visual_fixtures", []),
        "robot_name": r_name,
        "scene_name": s_name,
        "flatten": bool(flatten),
        "T_canonical_world": t_canon_world.tolist(),
        "robot_usd": f"assets/robots/{r_name}/robot.usda",
        "scene_usd": f"assets/scenes/{s_name}/scene.usda",
        "mount_usd": f"assets/scenes/{s_name}/{mount_filename}",
        "mounts_json": f"assets/scenes/{s_name}/mounts.json",
        "robot_json": f"assets/robots/{r_name}/kinematics/robot.json",
        "camera_rig_json": f"assets/robots/{r_name}/calibration/camera_rig.json",
        "collect_paths_json": f"assets/robots/{r_name}/collect_paths.json",
        "arms": arms_plan,
        "looks": record.get("looks", []),
        "cameras": cameras_plan,
        "camera_rigs": camera_rigs_table,
        "table": {
            "z_m": 0.0,
            "thickness_m": slab,
            "floor_drop_m": float(record["table"]["floor_drop_m"]),
            "corners_m": table_corners_canon,
            "bounds_m": table_bounds_m,
            "texture": copied_texture,
            "static_friction": float(record["table"]["static_friction"]),
            "dynamic_friction": float(record["table"]["dynamic_friction"]),
            "restitution": float(record["table"]["restitution"]),
        },
        "surroundings": {
            "floor_rgb": [float(c) for c in record["surroundings"]["floor_rgb"]],
            "panels": panels_canon,
            "walls": settings["walls"],
        },
        "lights": record["lights"],
        "objects": objects_plan,
    }
    plan_path = out / "export-plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {
        "out_dir": str(out),
        "plan": str(plan_path),
        "manifest": str(assets_root / "asset_manifest.json"),
        "robot_name": r_name,
        "scene_name": s_name,
        "objects": sorted(objects_manifest),
        "containers": sorted(containers_manifest),
    }


def _assign_wall_panels(
    panels: list[dict], bounds_m: list[list[float]], walls_cfg: dict[str, str]
) -> tuple[dict[str, dict], list[dict], dict[str, str]]:
    """Map configured room panels onto named walls (LeftWall, Backdrop) with safe fallbacks."""
    lo_x, lo_y, _ = bounds_m[0]
    hi_x, hi_y, _ = bounds_m[1]
    left_name = walls_cfg.get("left", "LeftWall")
    back_name = walls_cfg.get("back", "Backdrop")

    assigned: dict[str, dict] = {}
    extras: list[dict] = []
    sources: dict[str, str] = {}

    for panel in panels:
        explicit = panel.get("name")
        if explicit in (left_name, back_name) and explicit not in assigned:
            assigned[explicit] = panel
            sources[explicit] = "configured"
            continue
        pts = np.asarray(panel["foot_m"], float)
        span = np.abs(pts[1] - pts[0])
        mid = pts.mean(axis=0)
        if span[1] >= span[0] and mid[0] <= (lo_x + hi_x) / 2 and left_name not in assigned:
            assigned[left_name] = panel
            sources[left_name] = "configured"
        elif span[0] > span[1] and mid[1] >= (lo_y + hi_y) / 2 and back_name not in assigned:
            assigned[back_name] = panel
            sources[back_name] = "configured"
        else:
            extras.append(panel)

    if left_name not in assigned:
        assigned[left_name] = {
            "foot_m": [[lo_x - 0.01, lo_y], [lo_x - 0.01, hi_y]],
            "height_m": 0.6,
            "rgb": [0.85, 0.83, 0.80],
        }
        sources[left_name] = "fallback"
    if back_name not in assigned:
        assigned[back_name] = {
            "foot_m": [[lo_x, hi_y + 0.01], [hi_x, hi_y + 0.01]],
            "height_m": 0.8,
            "rgb": [0.005, 0.005, 0.005],
        }
        sources[back_name] = "fallback"
    return assigned, extras, sources


def _move_articulation_root(arm_prim) -> None:
    """Hoist articulation APIs and attributes, including tokens with no local USD plugins."""
    from pxr import Usd, UsdPhysics

    art_schemas = (
        "PhysicsArticulationRootAPI",
        "PhysxArticulationAPI",
        "NewtonArticulationRootAPI",
    )
    art_prims = [
        p
        for p in Usd.PrimRange(arm_prim)
        if p != arm_prim
        and (
            p.HasAPI(UsdPhysics.ArticulationRootAPI)
            or any(s in p.GetPrimTypeInfo().GetAppliedAPISchemas() for s in art_schemas)
        )
    ]
    for art_prim in art_prims:
        applied = set(art_prim.GetPrimTypeInfo().GetAppliedAPISchemas())
        for schema in art_schemas:
            if schema in applied:
                if schema not in arm_prim.GetPrimTypeInfo().GetAppliedAPISchemas():
                    arm_prim.AddAppliedSchema(schema)
                art_prim.RemoveAppliedSchema(schema)
        for attr in list(art_prim.GetAuthoredAttributes()):
            aname = attr.GetName()
            if aname.startswith(("physxArticulation:", "newton:")):
                val = attr.Get()
                if val is not None:
                    arm_prim.CreateAttribute(aname, attr.GetTypeName()).Set(val)
                art_prim.RemoveProperty(aname)


def author_export(plan: str) -> dict:
    """Author ``robot.usda``, ``scene.usda``, ``mount_<robot>.usda``, standalone object/container
    USDs, update discovered prim paths in JSON files, and refresh SHA-256 digests in
    ``asset_manifest.json``. Runs where OpenUSD's Python (``pxr``) is available."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdSemantics, UsdShade, Vt

    plan_path = Path(plan).resolve()
    root_dir = plan_path.parent
    spec = json.loads(plan_path.read_text(encoding="utf-8"))

    def set_matrix(prim, pose) -> None:
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(
            Gf.Matrix4d(*np.asarray(pose, float).T.ravel())
        )

    def find_prim(root, name: str):
        return next((p for p in Usd.PrimRange(root) if p.GetName() == name and p != root), None)

    def uninstance_prefixes(stage, prim_path) -> None:
        for prefix in prim_path.GetPrefixes():
            p = stage.GetPrimAtPath(prefix)
            if p and p.IsInstance():
                p.SetInstanceable(False)

    def make_surface(
        stage,
        prim_path: str,
        rgb=None,
        texture: str | None = None,
        roughness: float = 0.6,
        matte: bool = False,
    ):
        material = UsdShade.Material.Define(stage, prim_path)
        shader = UsdShade.Shader.Define(stage, prim_path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        if matte:
            shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
            shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0))
        colour = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        if texture:
            reader = UsdShade.Shader.Define(stage, prim_path + "/st")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            image = UsdShade.Shader.Define(stage, prim_path + "/Image")
            image.CreateIdAttr("UsdUVTexture")
            image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
            image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                reader.ConnectableAPI(), "result"
            )
            image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            colour.ConnectToSource(image.ConnectableAPI(), "rgb")
        else:
            colour.Set(Gf.Vec3f(*[float(c) for c in rgb]))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    def make_quad(stage, prim_path: str, corners, uv=None):
        mesh = UsdGeom.Mesh.Define(stage, prim_path)
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in c]) for c in corners]))
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        a, b, c = (np.asarray(corners[i], float) for i in range(3))
        normal = np.cross(b - a, c - b)
        mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*(normal / np.linalg.norm(normal)))] * 4))
        if uv:
            primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            )
            primvar.Set(Vt.Vec2fArray([Gf.Vec2f(*t) for t in uv]))
        return mesh

    def make_box(stage, prim_path: str, centre, axes, size, purpose=None):
        cube = UsdGeom.Cube.Define(stage, prim_path)
        cube.CreateSizeAttr(1.0)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([axes[i] * size[i] for i in range(3)])
        pose[:3, 3] = centre
        set_matrix(cube.GetPrim(), pose)
        if purpose:
            cube.CreatePurposeAttr(purpose)
        return cube

    def apply_convex_decomposition(prim, cfg: dict | None = None) -> None:
        cfg = cfg or {}
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexDecomposition")
        prim.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
        for attr, key, default, kind in (
            ("maxConvexHulls", "max_convex_hulls", 64, Sdf.ValueTypeNames.Int),
            ("hullVertexLimit", "hull_vertex_limit", 64, Sdf.ValueTypeNames.Int),
            ("voxelResolution", "voxel_resolution", 1000000, Sdf.ValueTypeNames.Int),
            ("shrinkWrap", "shrink_wrap", True, Sdf.ValueTypeNames.Bool),
        ):
            prim.CreateAttribute(f"physxConvexDecompositionCollision:{attr}", kind).Set(
                cfg.get(key, default)
            )

    def restyle_robot(stage, robot, rules: list[dict]) -> list[int]:
        found = [
            prim.GetPath()
            for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies())
            if prim.IsA(UsdShade.Material)
        ]
        counts, below = [0] * len(rules), len(str(robot.GetPath())) + 1
        for material in found:
            chosen = [
                i
                for i, rule in enumerate(rules)
                if station_layer.selects(rule, str(material)[below:], material.name)
            ]
            surface = UsdShade.Material(stage.GetPrimAtPath(material)).ComputeSurfaceSource()[0]
            if not chosen or not surface:
                continue
            if surface.GetIdAttr().Get() != "UsdPreviewSurface":
                raise ValueError(f"{material}: only a UsdPreviewSurface can take a look")
            uninstance_prefixes(stage, material)
            shader = UsdShade.Shader(stage.GetPrimAtPath(surface.GetPath()))
            for i in chosen:
                counts[i] += 1
                for key, name in station_layer.LOOK_INPUTS.items():
                    if key not in rules[i]:
                        continue
                    colour = key == "diffuse"
                    kind = Sdf.ValueTypeNames.Color3f if colour else Sdf.ValueTypeNames.Float
                    value = shader.GetInput(name) or shader.CreateInput(name, kind)
                    if value.HasConnectedSource():
                        value.GetAttr().SetConnections([])
                    value.Set(Gf.Vec3f(*rules[i][key]) if colour else float(rules[i][key]))
        return counts

    # 1. Author robot.usda (defaultPrim = /Robot).
    robot_usd_path = root_dir / spec["robot_usd"]
    robot_usd_path.parent.mkdir(parents=True, exist_ok=True)
    robot_stage = (
        Usd.Stage.CreateInMemory() if spec["flatten"] else Usd.Stage.CreateNew(str(robot_usd_path))
    )
    UsdGeom.SetStageUpAxis(robot_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(robot_stage, 1.0)
    robot_root_prim = UsdGeom.Xform.Define(robot_stage, f"/{ROBOT_ROOT_NAME}").GetPrim()
    robot_stage.SetDefaultPrim(robot_root_prim)

    discovered_arms: dict[str, dict] = {}
    finger_material = None
    for side, arm in spec["arms"].items():
        arm_path = f"/{ROBOT_ROOT_NAME}/{arm['prim']}"
        src_robot_usd = (root_dir / arm["usd"]).resolve()
        if not src_robot_usd.is_file():
            raise FileNotFoundError(f"robot USD of arm {side} not found: {src_robot_usd}")
        ref_path = (
            str(src_robot_usd)
            if spec["flatten"]
            else relative(src_robot_usd, robot_usd_path.parent)
        )
        arm_prim = UsdGeom.Xform.Define(robot_stage, arm_path).GetPrim()
        arm_prim.GetReferences().AddReference(ref_path)
        variants = arm_prim.GetVariantSets()
        if (
            variants.HasVariantSet("Physics")
            and not variants.GetVariantSelection("Physics")
            and "physx" in variants.GetVariantSet("Physics").GetVariantNames()
        ):
            variants.SetSelection("Physics", "physx")
        set_matrix(arm_prim, arm["world_from_root"])
        UsdSemantics.LabelsAPI.Apply(arm_prim, "class").CreateLabelsAttr().Set(["robot"])

        joints = {p.GetName(): p for p in Usd.PrimRange(arm_prim) if p.IsA(UsdPhysics.Joint)}
        for joint_name, gains in arm["drives"].items():
            if joint_name not in joints:
                raise ValueError(f"robot USD of arm {side} has no joint called {joint_name}")
            kind = "linear" if joints[joint_name].IsA(UsdPhysics.PrismaticJoint) else "angular"
            drive = UsdPhysics.DriveAPI.Apply(joints[joint_name], kind)
            drive.CreateStiffnessAttr().Set(float(gains["stiffness"]))
            drive.CreateDampingAttr().Set(float(gains["damping"]))
            if gains.get("max_force") is not None:
                drive.CreateMaxForceAttr().Set(float(gains["max_force"]))

        if spec["looks"]:
            restyle_robot(robot_stage, arm_prim, spec["looks"])

        base_prim = find_prim(arm_prim, arm["base_link"])
        wrist_prim = find_prim(arm_prim, arm["wrist_link"])
        mount_prim = find_prim(arm_prim, arm["camera_mount_link"]) or wrist_prim
        if base_prim is None or wrist_prim is None or mount_prim is None:
            raise ValueError(f"robot USD of arm {side} lacks base, wrist or camera mount link")

        # Optional palm convexDecomposition.
        if arm.get("palm_decomposition") and arm.get("palm_link"):
            palm_prim = find_prim(arm_prim, arm["palm_link"])
            if palm_prim is not None:
                finger_paths_for_exclusion = [
                    str(p.GetPath())
                    for name in arm["finger_links"]
                    if (p := find_prim(arm_prim, name)) is not None
                ]
                tool_prim = find_prim(arm_prim, arm["tool_link"]) if arm.get("tool_link") else None
                excluded = _palm_excluded_subtrees(
                    str(palm_prim.GetPath()),
                    finger_paths_for_exclusion,
                    tool_path=str(tool_prim.GetPath()) if tool_prim is not None else None,
                    mount_path=str(mount_prim.GetPath()) if mount_prim is not None else None,
                )
                # Uninstancing invalidates live instance-proxy iterators.
                palm_paths = []
                for p in Usd.PrimRange(palm_prim, Usd.TraverseInstanceProxies()):
                    path_str = str(p.GetPath())
                    if any(_is_same_or_descendant(path_str, ex) for ex in excluded):
                        continue
                    if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Mesh):
                        palm_paths.append(p.GetPath())
                for path in palm_paths:
                    uninstance_prefixes(robot_stage, path)
                    apply_convex_decomposition(
                        robot_stage.GetPrimAtPath(path), arm["palm_decomposition"]
                    )

        # Optional finger contact physics material.
        finger_paths = []
        if arm.get("finger_contact") and finger_material is None:
            fc = arm["finger_contact"]
            mat = UsdShade.Material.Define(
                robot_stage, f"/{ROBOT_ROOT_NAME}/PickbinTaskMaterials/FingerContact"
            )
            api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            api.CreateStaticFrictionAttr(float(fc["static_friction"]))
            api.CreateDynamicFrictionAttr(float(fc["dynamic_friction"]))
            api.CreateRestitutionAttr(float(fc["restitution"]))
            finger_material = mat
        for link_name in arm["finger_links"]:
            f_prim = find_prim(arm_prim, link_name)
            if f_prim is None:
                continue
            if f_prim.HasAPI(UsdPhysics.RigidBodyAPI):
                applied = set(f_prim.GetPrimTypeInfo().GetAppliedAPISchemas())
                if "PhysxRigidBodyAPI" not in applied:
                    f_prim.AddAppliedSchema("PhysxRigidBodyAPI")
                f_prim.CreateAttribute(
                    "physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float
                ).Set(0.0)
                if "PhysxContactReportAPI" not in applied:
                    f_prim.AddAppliedSchema("PhysxContactReportAPI")
                f_prim.CreateAttribute(
                    "physxContactReport:threshold", Sdf.ValueTypeNames.Float
                ).Set(0.0)
            rel = str(f_prim.GetPath())[len(f"/{ROBOT_ROOT_NAME}/") :]
            finger_paths.append(rel)
            if finger_material is not None:
                contact_paths = [
                    p.GetPath()
                    for p in Usd.PrimRange(f_prim, Usd.TraverseInstanceProxies())
                    if p.HasAPI(UsdPhysics.CollisionAPI)
                ]
                for path in contact_paths:
                    uninstance_prefixes(robot_stage, path)
                    target = robot_stage.GetPrimAtPath(path)
                    UsdShade.MaterialBindingAPI.Apply(target).Bind(
                        finger_material, UsdShade.Tokens.weakerThanDescendants, "physics"
                    )

        discovered_arms[side] = {
            "arm_prim": arm["prim"],
            "base_rel": str(base_prim.GetPath())[len(f"/{ROBOT_ROOT_NAME}/") :],
            "wrist_rel": str(wrist_prim.GetPath())[len(f"/{ROBOT_ROOT_NAME}/") :],
            "mount_path": str(mount_prim.GetPath()),
            "mount_rel": str(mount_prim.GetPath())[len(f"/{ROBOT_ROOT_NAME}/") :],
            "finger_rels": finger_paths,
        }

    # Author cameras under /Robot with collect-2 rig hierarchy.
    discovered_rigs: dict[str, dict] = {}
    for col_name, cam in spec["cameras"].items():
        (fx, _, cx), (_, fy, cy) = cam["K"][0], cam["K"][1]
        (width, height), focal = cam["size"], DEFAULT_FOCAL_LENGTH_MM
        if cam["role"] == "head":
            mount_path = f"/{ROBOT_ROOT_NAME}/{cam['mount_prim']}"
            housing_path = f"/{ROBOT_ROOT_NAME}/{cam['housing_prim']}"
            opt_path = f"{mount_path}/OpticalFrame"
            cam_path = f"{opt_path}/{cam['camera_prim_name']}"
            mount_xform = UsdGeom.Xform.Define(robot_stage, mount_path).GetPrim()
            UsdGeom.Xform.Define(robot_stage, housing_path)
            UsdGeom.Xform.Define(robot_stage, opt_path)
            set_matrix(mount_xform, np.asarray(cam["pose_optical"], float) @ OPTICAL_TO_USD)
            camera = UsdGeom.Camera.Define(robot_stage, cam_path)
            frame_rel = cam_path[len(f"/{ROBOT_ROOT_NAME}/") :]
            move_rels = [cam["mount_prim"], cam["housing_prim"]]
        else:
            side = cam["arm"]
            parent_path = discovered_arms[side]["mount_path"]
            rig_path = f"{parent_path}/SensorRig"
            housing_path = f"{parent_path}/Housing"
            opt_path = f"{rig_path}/OpticalFrame"
            cam_path = f"{opt_path}/{cam['camera_prim_name']}"
            rig_xform = UsdGeom.Xform.Define(robot_stage, rig_path).GetPrim()
            UsdGeom.Xform.Define(robot_stage, housing_path)
            UsdGeom.Xform.Define(robot_stage, opt_path)
            set_matrix(rig_xform, np.asarray(cam["pose_optical_in_mount"], float) @ OPTICAL_TO_USD)
            camera = UsdGeom.Camera.Define(robot_stage, cam_path)
            frame_rel = cam_path[len(f"/{ROBOT_ROOT_NAME}/") :]
            mount_rel = discovered_arms[side]["mount_rel"]
            move_rels = [f"{mount_rel}/SensorRig", f"{mount_rel}/Housing"]
        camera.CreateFocalLengthAttr(focal)
        camera.CreateHorizontalApertureAttr(width * focal / fx)
        camera.CreateVerticalApertureAttr(height * focal / fy)
        camera.CreateHorizontalApertureOffsetAttr((width / 2 - cx) * focal / fx)
        camera.CreateVerticalApertureOffsetAttr((cy - height / 2) * focal / fy)
        camera.CreateClippingRangeAttr(Gf.Vec2f(*DEFAULT_CLIPPING_RANGE_M))
        discovered_rigs[col_name] = {"role": cam["role"], "frame": frame_rel, "move": move_rels}

    def flatten_arm_rigid_bodies(stage, layer, arm_prim) -> bool:
        """Hoist nested rigid-body links directly under ``arm_prim`` in a flattened layer.

        Some URDF importers nest links under ``Geometry/<root>/<base>/...`` which breaks flat
        consumer prim paths and stops rigid-body contact-sensor discovery at the base link.
        Reparenting bottom-up via ``Sdf.BatchNamespaceEdit`` preserves every mesh, camera rig,
        material binding and joint body relationship while restoring exact world poses.
        """
        arm_path = arm_prim.GetPath()
        nested = [
            p
            for p in Usd.PrimRange(arm_prim)
            if p != arm_prim and p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetParent() != arm_prim
        ]
        if not nested:
            return False

        # Some URDF frame-only links carry a joint endpoint. Express its joint frame
        # on the nearest original rigid body, or in world coordinates for the base anchor.
        # No mass, inertia or extra joint is needed for a camera attachment.
        xform_cache = UsdGeom.XformCache()
        for prim in Usd.PrimRange(arm_prim):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            for index in (0, 1):
                rel = prim.GetRelationship(f"physics:body{index}")
                targets = rel.GetTargets()
                if not targets:
                    continue
                target = stage.GetPrimAtPath(targets[0])
                if len(targets) != 1 or not target:
                    raise ValueError(f"invalid imported joint target: {prim.GetPath()} {targets}")
                if target.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue
                parent = target
                while parent != arm_prim and not parent.HasAPI(UsdPhysics.RigidBodyAPI):
                    parent = parent.GetParent()
                    if not parent:
                        raise ValueError(f"joint target outside arm: {target.GetPath()}")
                pos = prim.GetAttribute(f"physics:localPos{index}")
                rot = prim.GetAttribute(f"physics:localRot{index}")
                frame = Gf.Matrix4d().SetRotate(Gf.Quatd(rot.Get()))
                frame.SetTranslateOnly(Gf.Vec3d(pos.Get()))
                frame *= xform_cache.GetLocalToWorldTransform(target)
                if parent != arm_prim or parent.HasAPI(UsdPhysics.RigidBodyAPI):
                    frame *= xform_cache.GetLocalToWorldTransform(parent).GetInverse()
                    rel.SetTargets([parent.GetPath()])
                else:
                    rel.SetTargets([])
                pos.Set(Gf.Vec3f(frame.ExtractTranslation()))
                rot.Set(Gf.Quatf(frame.ExtractRotationQuat().GetNormalized()))
        arm_world_inv = xform_cache.GetLocalToWorldTransform(arm_prim).GetInverse()
        ordered_paths = sorted(
            {p.GetPath() for p in nested},
            key=lambda path: len(path.pathString.split("/")),
            reverse=True,
        )
        rel_matrices: dict[str, Gf.Matrix4d] = {}
        for old_path in ordered_paths:
            if old_path.name in rel_matrices:
                raise ValueError(
                    f"duplicate rigid-body link name under {arm_path}: {old_path.name}"
                )
            if layer.GetPrimAtPath(arm_path.AppendChild(old_path.name)) is not None:
                raise ValueError(
                    f"cannot hoist {old_path}: {arm_path.AppendChild(old_path.name)} already exists"
                )
            prim = stage.GetPrimAtPath(old_path)
            rel_matrices[old_path.name] = xform_cache.GetLocalToWorldTransform(prim) * arm_world_inv

        for old_path in ordered_paths:
            # NamespaceEditor rewrites relationship targets and shader connections too.
            edit = Usd.NamespaceEditor(stage)
            edit.MovePrimAtPath(old_path, arm_path.AppendChild(old_path.name))
            if not edit.CanApplyEdits() or not edit.ApplyEdits():
                raise RuntimeError(f"failed to reparent {old_path} under {arm_path}")

        for name, rel_mat in rel_matrices.items():
            prim = stage.GetPrimAtPath(arm_path.AppendChild(name))
            for prop in list(prim.GetProperties()):
                pname = prop.GetName()
                if pname == "xformOpOrder" or pname.startswith("xformOp:"):
                    prim.RemoveProperty(pname)
            UsdGeom.Xformable(prim).AddTransformOp().Set(rel_mat)

        arm_live = stage.GetPrimAtPath(arm_path)
        _move_articulation_root(arm_live)

        # Prune an empty Geometry container if no geometry, sensors, joints or targets depend on it.
        geom_prim = stage.GetPrimAtPath(arm_path.AppendChild("Geometry"))
        if geom_prim:
            geom_prefix = str(geom_prim.GetPath())
            has_content = any(
                p.IsA(UsdGeom.Gprim)
                or p.IsA(UsdPhysics.Joint)
                or p.IsA(UsdGeom.Camera)
                or p.IsA(UsdShade.Material)
                or p.HasAPI(UsdPhysics.RigidBodyAPI)
                for p in Usd.PrimRange(geom_prim)
            )
            referenced_by_rel = False
            if not has_content:
                for p in Usd.PrimRange(arm_live):
                    if _is_same_or_descendant(str(p.GetPath()), geom_prefix):
                        continue
                    for rel in p.GetRelationships():
                        if any(
                            _is_same_or_descendant(str(t), geom_prefix) for t in rel.GetTargets()
                        ):
                            referenced_by_rel = True
                            break
                    if referenced_by_rel:
                        break
            if not has_content and not referenced_by_rel:
                prune = Sdf.BatchNamespaceEdit()
                prune.Add(Sdf.NamespaceEdit.Remove(geom_prim.GetPath()))
                layer.Apply(prune)
        return True

    def discover_arms_and_rigs(stage) -> tuple[dict[str, dict], dict[str, dict]]:
        arms_out: dict[str, dict] = {}
        for side, arm in spec["arms"].items():
            arm_prim = stage.GetPrimAtPath(f"/{ROBOT_ROOT_NAME}/{arm['prim']}")
            base_prim = find_prim(arm_prim, arm["base_link"])
            wrist_prim = find_prim(arm_prim, arm["wrist_link"])
            mount_prim = find_prim(arm_prim, arm["camera_mount_link"]) or wrist_prim
            if base_prim is None or wrist_prim is None or mount_prim is None:
                raise ValueError(f"robot USD of arm {side} lacks base, wrist or camera mount link")
            finger_rels = [
                str(p.GetPath())[len(f"/{ROBOT_ROOT_NAME}/") :]
                for name in arm["finger_links"]
                if (p := find_prim(arm_prim, name)) is not None
            ]
            arms_out[side] = {
                "arm_prim": arm["prim"],
                "base_rel": str(base_prim.GetPath())[len(f"/{ROBOT_ROOT_NAME}/") :],
                "wrist_rel": str(wrist_prim.GetPath())[len(f"/{ROBOT_ROOT_NAME}/") :],
                "mount_path": str(mount_prim.GetPath()),
                "mount_rel": str(mount_prim.GetPath())[len(f"/{ROBOT_ROOT_NAME}/") :],
                "finger_rels": finger_rels,
            }
        rigs_out: dict[str, dict] = {}
        for col_name, cam in spec["cameras"].items():
            if cam["role"] == "head":
                frame_rel = f"{cam['mount_prim']}/OpticalFrame/{cam['camera_prim_name']}"
                move_rels = [cam["mount_prim"], cam["housing_prim"]]
            else:
                mount_rel = arms_out[cam["arm"]]["mount_rel"]
                frame_rel = f"{mount_rel}/SensorRig/OpticalFrame/{cam['camera_prim_name']}"
                move_rels = [f"{mount_rel}/SensorRig", f"{mount_rel}/Housing"]
            rigs_out[col_name] = {"role": cam["role"], "frame": frame_rel, "move": move_rels}
        return arms_out, rigs_out

    if spec["flatten"]:
        flat_layer = robot_stage.Flatten()
        flat_stage = Usd.Stage.Open(flat_layer)
        flattened_any = False
        for arm in spec["arms"].values():
            arm_prim = flat_stage.GetPrimAtPath(f"/{ROBOT_ROOT_NAME}/{arm['prim']}")
            if arm_prim:
                flattened_any |= flatten_arm_rigid_bodies(flat_stage, flat_layer, arm_prim)
        if flattened_any:
            discovered_arms, discovered_rigs = discover_arms_and_rigs(flat_stage)
        if robot_usd_path.exists():
            robot_usd_path.unlink()
        flat_layer.Export(str(robot_usd_path))
    else:
        robot_stage.GetRootLayer().Save()

    # 2. Author scene.usda (defaultPrim = /World, no robot).
    scene_usd_path = root_dir / spec["scene_usd"]
    scene_usd_path.parent.mkdir(parents=True, exist_ok=True)
    if scene_usd_path.exists():
        scene_usd_path.unlink()
    scene_stage = Usd.Stage.CreateNew(str(scene_usd_path))
    UsdGeom.SetStageUpAxis(scene_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(scene_stage, 1.0)
    scene_stage.SetDefaultPrim(UsdGeom.Xform.Define(scene_stage, "/World").GetPrim())

    tbl = spec["table"]
    slab = float(tbl["thickness_m"])
    corners = np.c_[np.array(tbl["corners_m"], float), np.zeros(4)]
    u, v = corners[1] - corners[0], corners[3] - corners[0]
    size = (float(np.linalg.norm(u)), float(np.linalg.norm(v)), slab)
    axes = (u / size[0], v / size[1], np.array([0.0, 0.0, 1.0]))
    centre = corners.mean(axis=0)

    table_surface = make_quad(
        scene_stage, "/World/TableSurface", corners, uv=[(0, 1), (1, 1), (1, 0), (0, 0)]
    )
    wood = make_surface(
        scene_stage,
        "/World/Looks/TableTop",
        rgb=(0.45, 0.33, 0.22),
        texture=tbl.get("texture"),
        roughness=0.55,
        matte=bool(tbl.get("texture")),
    )
    UsdShade.MaterialBindingAPI.Apply(table_surface.GetPrim()).Bind(wood)
    UsdSemantics.LabelsAPI.Apply(table_surface.GetPrim(), "class").CreateLabelsAttr().Set(["table"])

    body = make_box(scene_stage, "/World/TableBody", centre - [0, 0, slab / 2 + 0.0005], axes, size)
    UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(
        make_surface(scene_stage, "/World/Looks/TableEdge", rgb=(0.36, 0.26, 0.18))
    )

    collider = make_box(
        scene_stage, "/World/Table", centre - [0, 0, slab / 2], axes, size, purpose="guide"
    )
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim()).CreateCollisionEnabledAttr(True)
    table_phys = UsdShade.Material.Define(scene_stage, "/World/Looks/TablePhysics")
    api = UsdPhysics.MaterialAPI.Apply(table_phys.GetPrim())
    api.CreateStaticFrictionAttr(float(tbl["static_friction"]))
    api.CreateDynamicFrictionAttr(float(tbl["dynamic_friction"]))
    api.CreateRestitutionAttr(float(tbl["restitution"]))
    UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(
        table_phys, UsdShade.Tokens.weakerThanDescendants, "physics"
    )

    floor_z = -float(tbl["floor_drop_m"])
    floor = make_quad(
        scene_stage,
        "/World/Floor",
        [(-3, -3, floor_z), (3, -3, floor_z), (3, 3, floor_z), (-3, 3, floor_z)],
    )
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(
        make_surface(
            scene_stage, "/World/Looks/Floor", rgb=spec["surroundings"]["floor_rgb"], matte=True
        )
    )

    assigned_walls, extra_panels, wall_sources = _assign_wall_panels(
        spec["surroundings"]["panels"], tbl["bounds_m"], spec["surroundings"]["walls"]
    )
    for wall_name, panel in assigned_walls.items():
        (x0, y0), (x1, y1) = panel["foot_m"]
        top = float(panel["height_m"])
        wall = make_quad(
            scene_stage,
            f"/World/{wall_name}",
            [(x0, y0, floor_z), (x1, y1, floor_z), (x1, y1, top), (x0, y0, top)],
        )
        wall.CreateDoubleSidedAttr(True)
        UsdPhysics.CollisionAPI.Apply(wall.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(wall.GetPrim()).Bind(
            make_surface(scene_stage, f"/World/Looks/{wall_name}", rgb=panel["rgb"], matte=True)
        )
    for idx, panel in enumerate(extra_panels):
        (x0, y0), (x1, y1) = panel["foot_m"]
        top = float(panel["height_m"])
        wall = make_quad(
            scene_stage,
            f"/World/Surroundings/Panel{idx}",
            [(x0, y0, floor_z), (x1, y1, floor_z), (x1, y1, top), (x0, y0, top)],
        )
        wall.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(wall.GetPrim()).Bind(
            make_surface(scene_stage, f"/World/Looks/Panel{idx}", rgb=panel["rgb"], matte=True)
        )

    for fixture in spec.get("visual_fixtures", []):
        name = fixture["name"]
        prop = make_box(
            scene_stage,
            f"/World/Fixtures/{name}",
            fixture["centre_m"],
            np.eye(3),
            fixture["size_m"],
        )
        material = make_surface(scene_stage, f"/World/Looks/{name}", rgb=fixture["rgb"])
        UsdShade.MaterialBindingAPI.Apply(prop.GetPrim()).Bind(material)

    dome = UsdLux.DomeLight.Define(scene_stage, "/World/Lights/Ambient")
    dome.CreateIntensityAttr(float(spec["lights"]["dome"]))
    dome.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    softbox = UsdLux.RectLight.Define(scene_stage, "/World/Lights/Softbox")
    softbox.CreateWidthAttr(0.8)
    softbox.CreateHeightAttr(1.2)
    softbox.CreateIntensityAttr(float(spec["lights"]["panel"]))
    light_pose = np.eye(4)
    light_pose[:3, 3] = [centre[0], centre[1], 1.8]
    set_matrix(softbox.GetPrim(), light_pose)
    scene_stage.GetRootLayer().Save()

    # 3. Sync discovered prim paths back into mounts.json, camera_rig.json and collect_paths.json.
    mounts_path = root_dir / spec["mounts_json"]
    mounts = json.loads(mounts_path.read_text(encoding="utf-8"))
    no_collision = [["Table", discovered_arms[side]["base_rel"]] for side in spec["arms"]]
    mounts["robots"][spec["robot_name"]]["no_collision"] = no_collision
    mounts_path.write_text(
        json.dumps(mounts, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    rig_path = root_dir / spec["camera_rig_json"]
    rig_data = json.loads(rig_path.read_text(encoding="utf-8"))
    for col_name, entry in discovered_rigs.items():
        rig_data["cameras"][col_name]["profiles"]["vga"]["prim_path"] = (
            f"{MOUNTED_ROBOT_PATH}/{entry['frame']}"
        )
    rig_path.write_text(json.dumps(rig_data, indent=1) + "\n", encoding="utf-8")

    collect_paths = {
        "robot_root": f"/{ROBOT_ROOT_NAME}",
        "arms": discovered_arms,
        "camera_rigs": discovered_rigs,
        "scene": {
            "table_collider": "/Table",
            "table_surface": "/TableSurface",
            "walls": [f"/{name}" for name in assigned_walls],
            "wall_sources": wall_sources,
            "station_lights": ["/Lights/Ambient", "/Lights/Softbox"],
        },
    }
    (root_dir / spec["collect_paths_json"]).write_text(
        json.dumps(collect_paths, indent=1) + "\n", encoding="utf-8"
    )

    # 4. Author mount_<robot>.usda (sublayer scene.usda + /World/Robot ref + FilteredPairsAPI).
    mount_usd_path = root_dir / spec["mount_usd"]
    if mount_usd_path.exists():
        mount_usd_path.unlink()
    mount_layer = Sdf.Layer.CreateNew(str(mount_usd_path))
    mount_layer.defaultPrim = "World"
    mount_layer.subLayerPaths.append(relative(scene_usd_path, mount_usd_path.parent))
    mount_stage = Usd.Stage.Open(mount_layer)
    UsdGeom.SetStageUpAxis(mount_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(mount_stage, 1.0)
    mounted_robot = UsdGeom.Xform.Define(mount_stage, MOUNTED_ROBOT_PATH)
    mounted_robot.GetPrim().GetReferences().AddReference(
        relative(robot_usd_path, mount_usd_path.parent)
    )
    mounted_robot.AddTransformOp().Set(Gf.Matrix4d(1.0))
    for scene_prim, robot_prim in no_collision:
        owner = mount_stage.GetPrimAtPath(f"/World/{scene_prim}")
        other = mount_stage.GetPrimAtPath(f"{MOUNTED_ROBOT_PATH}/{robot_prim}")
        if not owner or not other:
            raise ValueError(f"missing no_collision prim: {scene_prim} or {robot_prim}")
        UsdPhysics.FilteredPairsAPI.Apply(owner).GetFilteredPairsRel().AddTarget(other.GetPath())
    mount_layer.Save()

    def bundle_external_assets(stage, src_base_dir: Path, dst_dir: Path) -> list[str]:
        """Copy local external file-asset dependencies (e.g. textures) into ``dst_dir/textures``
        and rewrite their ``Sdf.AssetPath`` attributes to relative paths."""
        copied: dict[Path, str] = {}
        used_names: set[str] = set()
        dst_dir_resolved = dst_dir.resolve()
        for prim in stage.TraverseAll():
            if prim.IsPrototype() or prim.IsInstanceProxy():
                continue
            for attr in prim.GetAuthoredAttributes():
                val = attr.Get()
                if not isinstance(val, Sdf.AssetPath):
                    continue
                raw = val.path
                if not raw or raw.startswith(("http://", "https://", "omniverse://")):
                    continue
                resolved = Path(val.resolvedPath) if val.resolvedPath else None
                if resolved is None or not resolved.is_file():
                    cand = Path(raw) if Path(raw).is_absolute() else (src_base_dir / raw)
                    resolved = cand.resolve() if cand.is_file() else None
                if resolved is None:
                    continue
                try:
                    resolved.relative_to(dst_dir_resolved)
                    continue
                except ValueError:
                    pass
                if resolved not in copied:
                    tex_dir = dst_dir / "textures"
                    tex_dir.mkdir(parents=True, exist_ok=True)
                    name = resolved.name
                    stem, suffix = resolved.stem, resolved.suffix
                    idx = 1
                    while name in used_names:
                        name = f"{stem}_{idx}{suffix}"
                        idx += 1
                    used_names.add(name)
                    shutil.copy2(resolved, tex_dir / name)
                    copied[resolved] = f"./textures/{name}"
                attr.Set(Sdf.AssetPath(copied[resolved]))
        return sorted(copied.values())

    # 5. Author standalone rigid-body object and container USDs.
    exported_objects = {}
    for obj_name, item in spec["objects"].items():
        src_obj = (root_dir / item["source_usd"]).resolve()
        source_stage = Usd.Stage.Open(str(src_obj))
        if not source_stage.GetDefaultPrim() or source_stage.GetCompositionErrors():
            raise ValueError(f"{src_obj}: invalid source asset or unresolved composition")
        dst_obj = root_dir / item["out_usd"]
        dst_obj.parent.mkdir(parents=True, exist_ok=True)
        if dst_obj.exists():
            dst_obj.unlink()
        obj_stage = (
            Usd.Stage.CreateInMemory() if spec["flatten"] else Usd.Stage.CreateNew(str(dst_obj))
        )
        UsdGeom.SetStageUpAxis(obj_stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(obj_stage, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(obj_stage, 1.0)
        prim = mount_object(
            obj_stage,
            f"/{obj_name}",
            source_stage,
            str(src_obj) if spec["flatten"] else relative(src_obj, dst_obj.parent),
        )
        obj_stage.SetDefaultPrim(prim)
        values = item["physics"]
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
        if not (prim.HasAPI(UsdPhysics.MassAPI) and UsdPhysics.MassAPI(prim).GetMassAttr().Get()):
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(values["mass_kg"]))
        shapes, colliders = object_asset.geometry(prim)
        if not colliders:
            mode = item["collider_mode"]
            for shape in shapes:
                UsdPhysics.CollisionAPI.Apply(shape)
                if shape.IsA(UsdGeom.Mesh):
                    if mode == "convexDecomposition":
                        apply_convex_decomposition(shape)
                    else:
                        UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr(mode)
        material = object_asset.physics_material(colliders or shapes)
        if material is None:
            made = UsdShade.Material.Define(obj_stage, f"/{obj_name}/PhysicsMaterial")
            phys_api = UsdPhysics.MaterialAPI.Apply(made.GetPrim())
            phys_api.CreateStaticFrictionAttr(float(values["static_friction"]))
            phys_api.CreateDynamicFrictionAttr(float(values["dynamic_friction"]))
            phys_api.CreateRestitutionAttr(float(values["restitution"]))
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                made, UsdShade.Tokens.weakerThanDescendants, "physics"
            )
        if "PhysxContactReportAPI" not in prim.GetPrimTypeInfo().GetAppliedAPISchemas():
            prim.AddAppliedSchema("PhysxContactReportAPI")
            prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
        if spec["flatten"]:
            flat_obj_layer = obj_stage.Flatten()
            flat_obj_stage = Usd.Stage.Open(flat_obj_layer)
            bundle_external_assets(flat_obj_stage, src_obj.parent, dst_obj.parent)
            flat_obj_layer.Export(str(dst_obj))
        else:
            obj_stage.GetRootLayer().Save()
        exported_objects[obj_name] = str(dst_obj)

    # 6. Verify composition & refresh asset_manifest.json SHA-256 digests.
    mount_errors = [str(e) for e in Usd.Stage.Open(str(mount_usd_path)).GetCompositionErrors()]

    def external_composition_deps(path: Path) -> list[str]:
        # A reference to a prototype in this same layer has an empty asset path.
        layer = Sdf.Layer.FindOrOpen(str(path))
        return sorted(asset for asset in layer.GetCompositionAssetDependencies() if asset)

    assets_root = root_dir / "assets"
    manifest_path = assets_root / "asset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _refresh_manifest_files(assets_root, manifest)

    return {
        "manifest": str(manifest_path),
        "robot_usd": str(robot_usd_path),
        "scene_usd": str(scene_usd_path),
        "mount_usd": str(mount_usd_path),
        "objects": exported_objects,
        "mount_composition_errors": mount_errors,
        "robot_composition_deps": external_composition_deps(robot_usd_path),
        "scene_composition_deps": external_composition_deps(scene_usd_path),
        "wall_sources": wall_sources,
    }
