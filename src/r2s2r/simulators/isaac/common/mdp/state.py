"""Read rigid-body (object and container) state from the simulation: pose, center of mass,
velocity, and the effective physics parameters. entity is the entity name in the scene.

Success checks, expert context, recording and replay all read from here. The robot's own state
is provided by the robot itself, e.g. assets/robots/piper_dual/mdp/state.py.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def pose_matrix(pose7) -> np.ndarray:
    """[x, y, z, qx, qy, qz, qw] -> 4x4."""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose7[3:7]).as_matrix()
    matrix[:3, 3] = pose7[:3]
    return matrix


def object_pose(env, entity: str, env_index: int = 0) -> np.ndarray:
    """World pose of the rigid-body root frame (relative to this env's origin), 4x4. Always read
    from the simulation, since both objects and containers can be bumped."""
    pose = env.scene[entity].data.root_link_pose_w.torch[env_index].cpu().numpy().astype(float)
    pose[:3] -= env.scene.env_origins[env_index].cpu().numpy()
    return pose_matrix(pose)


def object_com(env, entity: str, env_index: int = 0) -> np.ndarray:
    position = (
        env.scene[entity].data.root_com_pose_w.torch[env_index, :3].cpu().numpy().astype(float)
    )
    return position - env.scene.env_origins[env_index].cpu().numpy()


def object_speed(env, entity: str, env_index: int = 0) -> float:
    return float(env.scene[entity].data.root_com_vel_w.torch[env_index, :3].norm())


def material_summary(materials) -> dict:
    """Contact material of one body from the materials of its collision shapes.

    materials: (shapes, 3) rows of static friction, dynamic friction and restitution.
    When every shape holds the same values the three fields are those values. Otherwise they are
    the means over the shapes and ``per_shape`` lists the row of every shape.
    """
    rows = np.asarray(materials, dtype=float).reshape(-1, 3)
    uniform = bool(np.all(rows == rows[0]))
    static, dynamic, restitution = (rows[0] if uniform else rows.mean(axis=0)).tolist()
    summary = {
        "static_friction": static,
        "dynamic_friction": dynamic,
        "restitution": restitution,
    }
    if not uniform:
        summary["per_shape"] = rows.tolist()
    return summary


def object_physics(env, entity: str, env_index: int = 0) -> dict:
    """The object's currently effective mass, center of mass and contact material (read back from
    PhysX), used to record the sampled physics randomization. The material covers every collision
    shape of the object (see material_summary)."""
    import warp as wp

    view = env.scene[entity].root_view
    materials = wp.to_torch(view.get_material_properties())[env_index].reshape(-1, 3).cpu().numpy()
    return {
        "mass_kg": float(wp.to_torch(view.get_masses())[env_index].reshape(-1)[0]),
        "com_m": wp.to_torch(view.get_coms())[env_index].reshape(-1)[:3].cpu().numpy().tolist(),
        **material_summary(materials),
    }
