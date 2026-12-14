"""Building blocks for writing placement events: place an object on the table and check framing,
write a rigid body to a given pose.

Placement rules (which region, how many objects, how to retry) belong to the task, not here; for
an example see tasks/pick_place_basket/mdp/layout.py.
"""

import math

import numpy as np

TABLE_EDGE_MARGIN_M = 0.022
MIN_IN_FRAME_RATIO = 0.77
SPAWN_CLEARANCE_M = 0.0005


def framed_on_table(hull, xy, yaw_deg, scene, camera):
    """Root position of the object after placing it on the table with the given shape center and
    yaw; returns None if it touches the table edge or leaves the frame.

    hull is the convex-hull vertices in the object frame, scene is the result of
    assets.registry.get_scene(), camera is one camera from the calibration file
    (its VGA intrinsics are used to check whether the object is in frame). Geometric filtering only;
    reachability by the arm is not guaranteed.
    """
    angle = math.radians(yaw_deg)
    rotation = np.array(
        [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
    )
    body = hull @ rotation.T
    low, high = body.min(0), body.max(0)
    position = np.r_[
        np.asarray(xy) - (low[:2] + high[:2]) / 2, scene.table_top_z_m + SPAWN_CLEARANCE_M - low[2]
    ]
    body = body + position
    table = scene.table_bounds_m
    if (
        np.min(np.r_[body.min(0)[:2] - table[0, :2], table[1, :2] - body.max(0)[:2]])
        < TABLE_EDGE_MARGIN_M
    ):
        return None
    transform = np.asarray(camera["T_optical_world"])
    optical = body @ transform[:3, :3].T + transform[:3, 3]
    if np.any(optical[:, 2] <= 0):
        return None
    uv = (optical @ np.asarray(camera["profiles"]["vga"]["K"]).T)[:, :2] / optical[:, 2, None]
    v0, v1 = uv.min(0), uv.max(0)
    overlap = np.clip(np.minimum([640, 480], v1) - np.maximum(0, v0), 0, None)
    centre = (v0 + v1) / 2
    if (
        np.prod(overlap) / np.prod(v1 - v0) < MIN_IN_FRAME_RATIO
        or np.any(centre < 0)
        or np.any(centre >= [640, 480])
    ):
        return None
    return position


def yaw_pose(xyz, yaw_deg) -> np.ndarray:
    """Position plus yaw about the vertical axis -> 4x4 pose."""
    from scipy.spatial.transform import Rotation

    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    matrix[:3, 3] = xyz
    return matrix


def write_rigid_pose(env, entity: str, env_index: int, position, yaw_deg: float) -> None:
    """Place a rigid body at the given position (relative to this env's origin) and yaw, zeroing
    its velocity."""
    import torch
    from scipy.spatial.transform import Rotation

    quat = Rotation.from_euler("z", yaw_deg, degrees=True).as_quat()  # Isaac Lab 3 uses XYZW
    ids = torch.tensor([env_index], device=env.device)
    pose = torch.tensor([[*position, *quat]], device=env.device, dtype=torch.float32)
    pose[:, :3] += env.scene.env_origins[env_index]
    env.scene[entity].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    env.scene[entity].write_root_velocity_to_sim_index(
        root_velocity=torch.zeros((1, 6), device=env.device), env_ids=ids
    )
