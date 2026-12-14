"""Layout: sample object and basket poses over a wide region; box products also switch rest face.
The basket is a rigid body; this sets its initial pose.

Ranges live in RandomizationCfg in task_cfg.py, written in the "station frame" (see
station_frame). This module only does geometric screening:
- neither object nor basket touches the table edge or crosses the left baffle or black curtain,
  and both are inside the head camera view;
- object and basket footprints on the table are at least min_gap_m apart;
- at least one arm is within reach distance of both object and basket (distance-only prefilter,
  no inverse kinematics).
Whether the arm can actually finish is decided by the expert: if neither arm can plan, the expert
raises LayoutInfeasible and the collector moves to the next layout (attempt + 1); this does not
count as an execution failure. So the region can be wide and need not shrink to "every point
reachable".

The layout depends only on the seed and attempt; the render stage reproduces it from the same
inputs and checks it against the physics-stage record.
The rest face depends only on the seed and does not change when an episode retries a layout.
"""

from __future__ import annotations

import math
import random

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from r2s2r.simulators.isaac.assets.registry import get_container, get_object
from r2s2r.simulators.isaac.assets.robots.piper_dual import robot_cfg
from r2s2r.simulators.isaac.assets.scenes.workcell_sh import scene_cfg
from r2s2r.simulators.isaac.common.mdp.events.base import report, seed_for, workcell_roots
from r2s2r.simulators.isaac.common.mdp.events.placement import (
    MIN_IN_FRAME_RATIO,
    SPAWN_CLEARANCE_M,
    TABLE_EDGE_MARGIN_M,
)

# In the object frame, first rotate to the chosen rest face, then yaw about world Z. Each episode
# draws one of this product's own rest faces by seed; unlisted products (bottles, cans, gum
# bottles, ham sausage) only have upright.
_R_ID = np.eye(3)
_R_RX90 = Rotation.from_euler("x", 90.0, degrees=True).as_matrix()
_R_RXM90 = Rotation.from_euler("x", -90.0, degrees=True).as_matrix()
_R_RX180 = Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
_R_RY90 = Rotation.from_euler("y", 90.0, degrees=True).as_matrix()
_R_RYM90 = Rotation.from_euler("y", -90.0, degrees=True).as_matrix()

SKU_REST_FACES: dict[str, dict[str, np.ndarray]] = {
    "Capture_RI_001": {  # Colgate toothpaste box: 205x47x37 mm, six flat faces
        "upright": _R_ID,  # 205x47 base, h=37mm
        "side_a": _R_RX90,  # 205x37 base, h=47mm
        "side_b": _R_RXM90,  # 205x37 base, h=47mm
        "alt": _R_RX180,  # 205x47 base, h=37mm (flipped upside-down)
    },
    "Capture_RI_020": {  # Yili milk: 66x47x108 mm (straw on +Y; lies on the -Y back or ±X sides)
        "upright": _R_ID,  # 66x47 base, h=108.2mm (standing)
        "side_a": _R_RX90,  # 66x108 base, h=47.2mm (lying on flat -Y back)
        "side_b": _R_RYM90,  # 47x108 base, h=65.6mm (lying on -X side)
        "alt": _R_RY90,  # 47x108 base, h=65.6mm (lying on +X side)
    },
    "Capture_RI_021": {  # Jindian milk: 58x43x135 mm (straw on +Y; lies on the -Y back or ±X sides)
        "upright": _R_ID,  # 58x43 base, h=135.1mm (standing)
        "side_a": _R_RX90,  # 58x135 base, h=42.7mm (lying on flat -Y back)
        "side_b": _R_RYM90,  # 43x135 base, h=58.3mm (lying on -X side)
        "alt": _R_RY90,  # 43x135 base, h=58.3mm (lying on +X side)
    },
    "Capture_RI_023": {  # Oreo cookie box: 217x50x55 mm
        "upright": _R_ID,  # 217x50 base, h=55.1mm
        "side_a": _R_RX90,  # 217x55 base, h=49.5mm
        "side_b": _R_RXM90,  # 217x55 base, h=49.5mm
        "alt": _R_RX180,  # 217x50 base, h=55.1mm (flipped upside-down)
    },
    "Capture_RI_024": {  # Snickers: flipped about the wrapper's long axis
        "upright": _R_ID,
        "flipped": _R_RX180,
    },
    "Capture_RI_025": {  # Safeguard soap box: 101x29x62 mm, six flat faces
        "upright": _R_ID,  # 101x29 base, h=62mm
        "side_a": _R_RX90,  # 101x62 base, h=29mm (flat front)
        "side_b": _R_RXM90,  # 101x62 base, h=29mm (flat back)
        "alt": _R_RYM90,  # 29x62 base, h=101mm (standing tall)
    },
}
DEFAULT_REST_FACES = {"upright": _R_ID}


def station_frame():
    """Station frame: origin at the midpoint between the two arm bases (table-top height), x axis
    from the left arm base to the right arm base, y axis pointing into the table.

    Returns (origin xy, x axis, y axis, world yaw of the x axis in °, world xy of both bases). The
    bases are ~0.60 m apart, near x = ±0.30. The frame is defined by the robot rather than the
    table because reachability depends only on the robot; table edges, baffle and framing are
    checked separately.
    """
    mount = scene_cfg.SCENE.mount(robot_cfg.NAME)
    bases = {
        side: mount.to_scene(robot_cfg.INFO["arms"][side]["base_pose"])[:2, 3]
        for side in robot_cfg.ARMS
    }
    origin = (bases["left"] + bases["right"]) / 2
    x_axis = (bases["right"] - bases["left"]) / np.linalg.norm(bases["right"] - bases["left"])
    y_axis = np.array([-x_axis[1], x_axis[0]])
    return origin, x_axis, y_axis, math.degrees(math.atan2(x_axis[1], x_axis[0])), bases


def to_world(frame, x: float, y: float, yaw_deg: float):
    """(x, y, yaw) in the station frame → world (x, y) and world yaw."""
    origin, x_axis, y_axis, frame_yaw = frame[:4]
    return origin + x * x_axis + y * y_axis, frame_yaw + yaw_deg


def to_station(frame, xy) -> list:
    """World (x, y) → [x, y] in the station frame."""
    origin, x_axis, y_axis = frame[:3]
    offset = np.asarray(xy, float)[:2] - origin
    return [float(offset @ x_axis), float(offset @ y_axis)]


def rest_faces(sku: str) -> dict:
    """Rest faces available for this product: name → rotation in the object frame."""
    return SKU_REST_FACES.get(sku, DEFAULT_REST_FACES)


def pick_rest_face(dr, sku: str, env_index: int = 0) -> str:
    """Draw one of this product's rest faces by seed. Ignores attempt, so the rest face does not
    change when an episode retries a layout."""
    names = tuple(rest_faces(sku))
    return names[
        random.Random(seed_for(dr.seed, dr.episode, "rest_face", env_index)).randrange(len(names))
    ]


def face_rotation(sku: str, rest_face: str, yaw_deg: float) -> np.ndarray:
    """Stable rest-face rotation of the object, followed by a yaw about world Z."""
    base_rot = rest_faces(sku)[rest_face]
    return Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ base_rot


def framed_on_table_rot(
    hull: np.ndarray,
    xy,
    rot: np.ndarray,
    scene,
    camera,
    *,
    edge_margin_m: float = TABLE_EDGE_MARGIN_M,
):
    """Table placement and view check for a general 3D pose: clear of table edges/baffle and inside
    the head camera view."""
    body = hull @ rot.T
    low, high = body.min(0), body.max(0)
    position = np.r_[
        np.asarray(xy, float) - (low[:2] + high[:2]) / 2,
        scene.table_top_z_m + SPAWN_CLEARANCE_M - low[2],
    ]
    body = body + position
    table = scene.table_bounds_m
    min_x = max(float(table[0, 0]), scene.left_wall_x_m)
    max_x = float(table[1, 0])
    min_y = float(table[0, 1])
    max_y = min(float(table[1, 1]), scene.backdrop_y_m)
    clearances = [
        body[:, 0].min() - min_x,
        max_x - body[:, 0].max(),
        body[:, 1].min() - min_y,
        max_y - body[:, 1].max(),
    ]
    if min(clearances) < edge_margin_m:
        return None
    transform = np.asarray(camera["T_optical_world"])
    optical = body @ transform[:3, :3].T + transform[:3, 3]
    if np.any(optical[:, 2] <= 0.02):
        return None
    uv = (optical @ np.asarray(camera["profiles"]["vga"]["K"]).T)[:, :2] / optical[:, 2, None]
    v0, v1 = uv.min(0), uv.max(0)
    span = np.maximum(v1 - v0, 1e-6)
    overlap = np.clip(np.minimum([640.0, 480.0], v1) - np.maximum(0.0, v0), 0.0, None)
    centre = (v0 + v1) / 2.0
    if (
        np.prod(overlap) / np.prod(span) < MIN_IN_FRAME_RATIO
        or np.any(centre < 0.0)
        or np.any(centre >= [640.0, 480.0])
    ):
        return None
    return position


def basket_corners(container) -> np.ndarray:
    """Eight corners of the basket outline (container frame), for framing and edge checks."""
    hx, hy = container.outer_half_extent_m
    return np.array(
        [
            [sx * hx, sy * hy, z]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for z in (0.0, container.rim_height_m)
        ]
    )


def object_outline(hull_world: np.ndarray) -> np.ndarray:
    """Footprint on the table of the object (shape points in world coordinates)."""
    points = np.asarray(hull_world)[:, :2]
    return points[ConvexHull(points).vertices]


def basket_outline(container, xy, yaw_deg: float) -> np.ndarray:
    """Footprint of the basket outline on the table: four corners."""
    angle = math.radians(yaw_deg)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return (
        np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * container.outer_half_extent_m
    ) @ rotation.T + np.asarray(xy)[:2]


def footprint_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Gap between two convex polygons (separating axis). Negative means overlap."""
    best = -np.inf
    for polygon in (a, b):
        edges = np.roll(polygon, -1, 0) - polygon
        normals = np.c_[-edges[:, 1], edges[:, 0]]
        normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
        for normal in normals:
            pa, pb = a @ normal, b @ normal
            best = max(best, pb.min() - pa.max(), pa.min() - pb.max())
    return float(best)


def base_distances(xy, bases: dict) -> dict:
    """Horizontal distance from a point to each of the two arm bases."""
    return {side: float(np.linalg.norm(np.asarray(xy)[:2] - base)) for side, base in bases.items()}


def within_reach(dr, object_dist: dict, basket_dist: dict) -> bool:
    """At least one arm is within range of both object and basket. Distance-only prefilter; actual
    reachability is decided by expert planning."""
    (obj_low, obj_high), (bin_low, bin_high) = dr.object_base_dist_m, dr.basket_base_dist_m
    return any(
        obj_low <= object_dist[side] <= obj_high and bin_low <= basket_dist[side] <= bin_high
        for side in object_dist
    )


def head_camera() -> dict:
    """Head camera calibration (extrinsics in the scene frame), used for framing checks."""
    camera = robot_cfg.ROBOT.camera_rig()["cameras"][robot_cfg.HEAD_CAMERA]
    return scene_cfg.SCENE.mount(robot_cfg.NAME).camera_in_scene(camera)


def sample_layout(dr, sku: str, container, scene, camera, env_index: int = 0):
    """Pure sampling, no simulation. Returns (object root position, object rotation matrix, basket
    position, basket world yaw, sampling record).

    Each candidate samples both object and basket (both in the station frame); if any of the
    framing, gap or reach checks fails, move on to the next candidate.
    """
    rng = random.Random(seed_for(dr.seed, dr.episode, "layout", env_index, dr.attempt))
    frame = station_frame()
    bases = frame[4]
    zone, basket = dr.object_zone, dr.basket_zone
    rest_face = getattr(dr, "replay_rest_face", None) or pick_rest_face(dr, sku, env_index)
    hull, basket_hull = get_object(sku).hull_m, basket_corners(container)
    counts = {"object_out_of_frame": 0, "basket_out_of_frame": 0, "too_close": 0, "out_of_reach": 0}
    for candidate in range(dr.max_layout_candidates):
        station = (
            rng.uniform(*zone["x_m"]),
            rng.uniform(*zone["y_m"]),
            rng.uniform(*zone["yaw_deg"]),
        )
        basket_station = (
            rng.uniform(*basket["x_m"]),
            rng.uniform(*basket["y_m"]),
            rng.uniform(*basket["yaw_deg"]),
        )
        xy, yaw = to_world(frame, *station)
        basket_xy, basket_yaw = to_world(frame, *basket_station)
        item_rot = face_rotation(sku, rest_face, yaw)
        position = framed_on_table_rot(hull, xy, item_rot, scene, camera)
        if position is None:
            counts["object_out_of_frame"] += 1
            continue
        basket_rot = Rotation.from_euler("z", basket_yaw, degrees=True).as_matrix()
        if (
            framed_on_table_rot(
                basket_hull,
                basket_xy,
                basket_rot,
                scene,
                camera,
                edge_margin_m=dr.basket_edge_margin_m,
            )
            is None
        ):
            counts["basket_out_of_frame"] += 1
            continue
        hull_world = hull @ item_rot.T + position
        centre = 0.5 * (hull_world[:, :2].min(0) + hull_world[:, :2].max(0))
        gap = footprint_gap(
            object_outline(hull_world), basket_outline(container, basket_xy, basket_yaw)
        )
        if gap < dr.min_gap_m:
            counts["too_close"] += 1
            continue
        object_dist, basket_dist = base_distances(centre, bases), base_distances(basket_xy, bases)
        if not within_reach(dr, object_dist, basket_dist):
            counts["out_of_reach"] += 1
            continue
        break
    else:
        raise ValueError(
            f"{dr.max_layout_candidates} candidates all failed the framing, gap and reach checks "
            f"({counts}); check object_zone and basket_zone"
        )
    basket_xyz = np.array(
        [basket_xy[0], basket_xy[1], scene.table_top_z_m + SPAWN_CLEARANCE_M], dtype=np.float64
    )
    record = dict(
        xy_m=centre.tolist(),
        yaw_deg=float(yaw),
        rest_face=rest_face,
        basket_xyz_m=basket_xyz.tolist(),
        basket_yaw_deg=float(basket_yaw),
        station_xy_m=to_station(frame, centre),
        station_yaw_deg=float(station[2]),
        basket_station_xy_m=[float(basket_station[0]), float(basket_station[1])],
        basket_station_yaw_deg=float(basket_station[2]),
        gap_m=gap,
        object_base_dist_m=object_dist,
        basket_base_dist_m=basket_dist,
        layout_attempt=int(dr.attempt),
        rejections=int(candidate),
        **counts,
        screen="桌边和挡板、头部取景、和筐的间隔、臂距粗筛；可达性由专家判断",
    )
    return position, item_rot, basket_xyz, float(basket_yaw), record


def write_rigid_pose_rot(env, entity: str, env_index: int, position, rot: np.ndarray) -> None:
    """Write a rigid body's root pose into the sim (position plus full rotation matrix) and zero
    its velocities."""
    import torch

    quat = Rotation.from_matrix(rot).as_quat()  # Isaac Lab 3 uses XYZW
    ids = torch.tensor([env_index], device=env.device)
    pose = torch.tensor([[*position, *quat]], device=env.device, dtype=torch.float32)
    pose[:, :3] += env.scene.env_origins[env_index]
    env.scene[entity].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    env.scene[entity].write_root_velocity_to_sim_index(
        root_velocity=torch.zeros((1, 6), device=env.device), env_ids=ids
    )


def reset_layout(env, env_ids, object_name: str = "target", container_name: str = "basket"):
    """Reset event. Object and basket are rigid bodies; with layout disabled they stay at the
    default poses restored by restore_scene."""
    dr = env.cfg.dr
    if "layout" not in dr.active_terms:
        return
    scene, camera = scene_cfg.SCENE, head_camera()
    sku, container = env.cfg.objects[object_name], get_container(env.cfg.containers[container_name])
    rows = []
    for i, _ in workcell_roots(env, env_ids):
        position, item_rot, basket_xyz, basket_yaw, record = sample_layout(
            dr, sku, container, scene, camera, i
        )
        write_rigid_pose_rot(env, object_name, i, position, item_rot)
        b_rot = Rotation.from_euler("z", basket_yaw, degrees=True).as_matrix()
        write_rigid_pose_rot(env, container_name, i, basket_xyz, b_rot)
        rows.append(dict(env=i, **record))
    report(env, "layout", rows)


def keep_clear_points(
    env, env_index: int, object_name: str = "target", container_name: str = "basket"
) -> list:
    """The two positions the appearance event's decor must avoid: [x, y] of object and basket.
    Prefers the layout sampled in this reset; falls back to the default poses otherwise."""
    layout = next(
        (row for row in getattr(env, "dr_report", {}).get("layout", []) if row["env"] == env_index),
        None,
    )
    if layout:
        return [layout["xy_m"], layout["basket_xyz_m"][:2]]
    item = get_object(env.cfg.objects[object_name])
    hull = item.hull_m @ item.default_pose[:3, :3].T + item.default_pose[:3, 3]
    return [
        ((hull.min(0) + hull.max(0)) / 2)[:2].tolist(),
        get_container(env.cfg.containers[container_name]).default_pose[:2, 3].tolist(),
    ]
