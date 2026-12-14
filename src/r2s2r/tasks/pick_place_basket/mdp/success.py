"""In-basket success checks.

- object_in_container (collection): object inside the basket cavity, at rest, grippers released,
  and not resting on the basket rim.
- object_placed_in_container (evaluation, r2s2r eval): the same without the rest condition; any
  object standing on the basket floor may have its CoM above the rim; only the part below the rim
  must stay within the inner walls.
"""

from functools import cache

import numpy as np
from scipy.spatial import ConvexHull

from r2s2r.simulators.isaac.assets.registry import get_container, get_object
from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp import state as robot_state
from r2s2r.simulators.isaac.common.mdp import state
from r2s2r.tasks.pick_place_basket.tall_round import FLOOR_TOLERANCE_M as TALL_FLOOR_TOLERANCE_M
from r2s2r.tasks.pick_place_basket.tall_round import _slice_points, is_tall_round

FLOOR_TOLERANCE_M = 0.003  # lowest point may be this far below the floor (contact penetration)
RIM_MARGIN_M = 0.02  # lowest point at most this far above the basket rim
WALL_TOLERANCE_M = 0.002  # outline may exceed the inner walls by this much
REST_SPEED_M_S = 0.05
FREE_FINGER_FORCE_N = 0.5


@cache
def _hull_faces(name: str) -> np.ndarray:
    """Faces of an object's collision hull (index triples into hull_m), once per object; a rigid
    motion keeps them, so they also index the hull moved into the basket frame."""
    return ConvexHull(get_object(name).hull_m).simplices


def object_in_container(env, object_name: str = "target", container_name: str = "basket") -> dict:
    """Object entirely inside the basket cavity, at rest, with both grippers released."""
    item = get_object(env.cfg.objects[object_name])
    container = get_container(env.cfg.containers[container_name])
    pose_item = state.object_pose(env, object_name)
    pose_bin = state.object_pose(env, container_name)
    hull_world = item.hull_m @ pose_item[:3, :3].T + pose_item[:3, 3]
    hull_bin = (hull_world - pose_bin[:3, 3]) @ pose_bin[:3, :3]
    com_bin = (state.object_com(env, object_name) - pose_bin[:3, 3]) @ pose_bin[:3, :3]
    half_x, half_y = container.inner_half_extent_m
    rim, floor = container.rim_height_m, container.floor_top_m
    lowest = float(hull_bin[:, 2].min())
    speed = state.object_speed(env, object_name)
    finger_force = max(
        float(robot_state.finger_contact_n(env, side).max()) for side in ("left", "right")
    )
    # Tall round objects (upright drink bottles, cans; see tall_round.py) standing on the basket
    # floor may have their CoM above the rim; criteria for other objects are unchanged
    standing_tall = (
        is_tall_round(item.bounds_m, pose_item) and lowest <= floor + TALL_FLOOR_TOLERANCE_M
    )
    com_height_ok = floor <= com_bin[2] <= rim or (standing_tall and com_bin[2] >= floor)
    checks = {
        "com_inside_cavity": bool(
            abs(com_bin[0]) <= half_x and abs(com_bin[1]) <= half_y and com_height_ok
        ),
        "lowest_point_ok": bool(floor - FLOOR_TOLERANCE_M <= lowest <= rim + RIM_MARGIN_M),
        "no_point_outside_inner_walls": bool(
            np.all(np.abs(hull_bin[:, 0]) <= half_x + WALL_TOLERANCE_M)
            and np.all(np.abs(hull_bin[:, 1]) <= half_y + WALL_TOLERANCE_M)
        ),
        "at_rest": bool(speed <= REST_SPEED_M_S),
        "fingers_free": bool(finger_force <= FREE_FINGER_FORCE_N),
    }
    return dict(
        success=all(checks.values()),
        **checks,
        com_in_container_m=com_bin.tolist(),
        lowest_point_above_floor_m=lowest - floor,
        fully_below_rim=bool(hull_bin[:, 2].max() <= rim),
        speed_m_s=speed,
        max_finger_force_n=finger_force,
    )


def object_placed_in_container(
    env, object_name: str = "target", container_name: str = "basket"
) -> dict:
    """Evaluation check: the object lies in the basket cavity with both grippers released.

    Differs from object_in_container, which collection keeps, in three ways: speed is reported but
    is no condition (a round bottle may keep swaying); any object standing on the basket floor may
    have its CoM above the rim (an upright box as well as a tall bottle); only the part of the hull
    below the rim must stay within the inner walls (an object leaning on the wall may stick out
    above it). An object lying across the rim still fails: its CoM is above the rim and it does not
    touch the floor.
    """
    name = env.cfg.objects[object_name]
    item = get_object(name)
    container = get_container(env.cfg.containers[container_name])
    pose_item = state.object_pose(env, object_name)
    pose_bin = state.object_pose(env, container_name)
    hull_world = item.hull_m @ pose_item[:3, :3].T + pose_item[:3, 3]
    hull_bin = (hull_world - pose_bin[:3, 3]) @ pose_bin[:3, :3]
    com_bin = (state.object_com(env, object_name) - pose_bin[:3, 3]) @ pose_bin[:3, :3]
    half_x, half_y = container.inner_half_extent_m
    rim, floor = container.rim_height_m, container.floor_top_m
    lowest = float(hull_bin[:, 2].min())
    speed = state.object_speed(env, object_name)
    finger_force = max(
        float(robot_state.finger_contact_n(env, side).max()) for side in ("left", "right")
    )
    on_floor = lowest <= floor + TALL_FLOOR_TOLERANCE_M
    # Only the part of the hull at or below the rim must stay within the inner walls. Its outline is
    # spanned by the vertices below the rim and the hull's slice at the rim plane (tall_round.py)
    rim_slice = _slice_points(hull_bin, _hull_faces(name), rim)
    below_rim = np.concatenate([hull_bin[hull_bin[:, 2] <= rim, :2], rim_slice])
    com_height_ok = floor <= com_bin[2] <= rim or (on_floor and com_bin[2] >= floor)
    checks = {
        "com_inside_cavity": bool(
            abs(com_bin[0]) <= half_x and abs(com_bin[1]) <= half_y and com_height_ok
        ),
        "lowest_point_ok": bool(floor - FLOOR_TOLERANCE_M <= lowest <= rim + RIM_MARGIN_M),
        "no_point_outside_inner_walls": bool(
            np.all(np.abs(below_rim[:, 0]) <= half_x + WALL_TOLERANCE_M)
            and np.all(np.abs(below_rim[:, 1]) <= half_y + WALL_TOLERANCE_M)
        ),
        "fingers_free": bool(finger_force <= FREE_FINGER_FORCE_N),
    }
    return dict(
        success=all(checks.values()),
        **checks,
        com_in_container_m=com_bin.tolist(),
        lowest_point_above_floor_m=lowest - floor,
        fully_below_rim=bool(hull_bin[:, 2].max() <= rim),
        speed_m_s=speed,
        max_finger_force_n=finger_force,
    )
