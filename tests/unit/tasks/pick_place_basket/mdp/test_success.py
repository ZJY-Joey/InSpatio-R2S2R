"""The two in-basket checks on hand-built scenes: object_in_container (collection) and
object_placed_in_container (evaluation), and the cut of a convex hull at the basket rim."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("isaaclab")

from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from r2s2r.tasks.pick_place_basket.mdp import success

pytestmark = pytest.mark.isaac

# basket_shallow: inner half widths, rim and floor heights above the basket origin
HALF = np.array([0.1193, 0.0793])
RIM, FLOOR = 0.095, 0.0024
# The basket sits rotated and off the origin, so every check runs through the frame change
BASKET_POSE = np.eye(4)
BASKET_POSE[:3, :3] = Rotation.from_euler("z", 30, degrees=True).as_matrix()
BASKET_POSE[:3, 3] = [0.1, -0.2, 0.00035]


def box(lx: float, ly: float, lz: float) -> np.ndarray:
    """Corners of a box standing on z = 0, centred in x and y (object frame as the assets)."""
    return np.array(
        [[x, y, z] for x in (-lx / 2, lx / 2) for y in (-ly / 2, ly / 2) for z in (0, lz)]
    )


def bottle(radius: float = 0.032, height: float = 0.22, sides: int = 48) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a)], axis=1)
    return np.concatenate([np.c_[ring, np.zeros(sides)], np.c_[ring, np.full(sides, height)]])


def cut_all_pairs(points: np.ndarray, height: float) -> np.ndarray:
    """Reference cut: the points below plus every crossing of a segment from a point below to a
    point above, (x, y) only. Slow, but needs no hull faces."""
    below, above = points[points[:, 2] <= height], points[points[:, 2] > height]
    if len(below) == 0 or len(above) == 0:
        return below[:, :2]
    t = (height - below[:, None, 2]) / (above[None, :, 2] - below[:, None, 2])
    crossings = below[:, None, :] + t[..., None] * (above[None, :, :] - below[:, None, :])
    return np.concatenate([below, crossings.reshape(-1, 3)])[:, :2]


class Scene:
    """One object and the basket; poses are given in the basket frame."""

    def __init__(self, monkeypatch, hull: np.ndarray, rotation=None, offset=(0.0, 0.0, 0.0)):
        rotation = np.eye(3) if rotation is None else rotation
        pose_in_bin = np.eye(4)
        pose_in_bin[:3, :3] = rotation
        pose_in_bin[:3, 3] = offset
        self.hull = hull
        self.pose = BASKET_POSE @ pose_in_bin
        self.com = self.pose[:3, :3] @ hull.mean(0) + self.pose[:3, 3]
        self.speed = 0.0
        self.finger_n = 0.0
        item = SimpleNamespace(hull_m=hull, bounds_m=np.stack([hull.min(0), hull.max(0)]))
        basket = SimpleNamespace(inner_half_extent_m=HALF, rim_height_m=RIM, floor_top_m=FLOOR)
        self.env = SimpleNamespace(
            cfg=SimpleNamespace(objects={"target": "sku"}, containers={"basket": "basket_shallow"})
        )
        poses = {"target": lambda: self.pose, "basket": lambda: BASKET_POSE}
        monkeypatch.setattr(success, "get_object", lambda name: item)
        monkeypatch.setattr(success, "get_container", lambda name: basket)
        monkeypatch.setattr(success.state, "object_pose", lambda env, name: poses[name]())
        monkeypatch.setattr(success.state, "object_com", lambda env, name: self.com)
        monkeypatch.setattr(success.state, "object_speed", lambda env, name: self.speed)
        monkeypatch.setattr(
            success.robot_state, "finger_contact_n", lambda env, side: np.array([self.finger_n])
        )
        success._hull_faces.cache_clear()  # every scene names its object "sku"

    def collection(self) -> dict:
        return success.object_in_container(self.env)

    def evaluation(self) -> dict:
        return success.object_placed_in_container(self.env)


def lean_against_wall(hull: np.ndarray, tilt_deg: float, gap: float):
    """Rotation and offset that stand `hull` on the basket floor, tilted towards +x, with the part
    below the rim `gap` inside the +x inner wall (negative: through it)."""
    rotation = Rotation.from_euler("y", tilt_deg, degrees=True).as_matrix()
    points = hull @ rotation.T
    z = FLOOR - points[:, 2].min()
    x = HALF[0] - gap - cut_all_pairs(points + np.array([0.0, 0.0, z]), RIM)[:, 0].max()
    return rotation, (x, 0.0, z)


@pytest.fixture(autouse=True)
def _fresh_faces():
    yield
    success._hull_faces.cache_clear()


def test_box_lying_flat_at_rest_passes_both(monkeypatch):
    scene = Scene(monkeypatch, box(0.2, 0.05, 0.04), offset=(0, 0, FLOOR))
    assert scene.collection()["success"] and scene.evaluation()["success"]


def test_swaying_object_passes_evaluation_only(monkeypatch):
    scene = Scene(monkeypatch, box(0.2, 0.05, 0.04), offset=(0, 0, FLOOR))
    scene.speed = 0.2
    assert not scene.collection()["at_rest"]
    assert scene.evaluation()["success"]


def test_upright_box_with_com_above_rim_passes_evaluation_only(monkeypatch):
    # 200 mm tall, not round: only the evaluation check lets its CoM stand above the rim
    scene = Scene(monkeypatch, box(0.06, 0.045, 0.2), offset=(0, 0, FLOOR))
    assert scene.com[2] > RIM
    assert not scene.collection()["com_inside_cavity"]
    assert scene.evaluation()["success"]


def test_bottle_leaning_out_over_the_rim_passes_evaluation_only(monkeypatch):
    hull = bottle()
    rotation, offset = lean_against_wall(hull, tilt_deg=35, gap=0.001)
    scene = Scene(monkeypatch, hull, rotation, offset)
    in_bin = hull @ rotation.T + offset
    assert in_bin[:, 0].max() > HALF[0] + 0.02  # sticks out over the wall above the rim
    assert not scene.collection()["no_point_outside_inner_walls"]
    result = scene.evaluation()
    assert result["success"], result


def test_bottle_through_the_wall_below_the_rim_fails(monkeypatch):
    hull = bottle()
    rotation, offset = lean_against_wall(hull, tilt_deg=35, gap=-0.005)
    result = Scene(monkeypatch, hull, rotation, offset).evaluation()
    assert not result["success"]
    assert not result["no_point_outside_inner_walls"]
    assert result["com_inside_cavity"] and result["lowest_point_ok"] and result["fingers_free"]


def test_box_lying_across_the_rim_fails(monkeypatch):
    scene = Scene(monkeypatch, box(0.3, 0.05, 0.04), offset=(0, 0, RIM))
    result = scene.evaluation()
    assert not result["success"]
    assert not result["com_inside_cavity"]  # CoM above the rim and not on the floor


def test_object_still_in_the_gripper_fails(monkeypatch):
    scene = Scene(monkeypatch, box(0.2, 0.05, 0.04), offset=(0, 0, FLOOR))
    scene.finger_n = 3.0
    result = scene.evaluation()
    assert not result["success"] and not result["fingers_free"]


def test_object_on_the_table_beside_the_basket_fails(monkeypatch):
    scene = Scene(monkeypatch, box(0.2, 0.05, 0.04), offset=(0, 0.25, -0.00035))
    result = scene.evaluation()
    assert not result["success"] and not result["com_inside_cavity"]


def test_wall_check_matches_the_all_pairs_cut_of_the_hull(monkeypatch):
    # Random convex objects at random poses around the basket: the evaluation check's wall test
    # agrees with the reference cut, with objects inside and through the walls both present
    rng = np.random.default_rng(0)
    outcomes = []
    for _ in range(20):
        cloud = rng.normal(size=(300, 3)) * [0.01, 0.02, 0.03]
        hull = cloud[ConvexHull(cloud).vertices]
        for _ in range(10):
            rotation = Rotation.random(random_state=rng).as_matrix()
            points = hull @ rotation.T
            z = FLOOR - points[:, 2].min() + rng.uniform(0.0, 0.05)
            offset = (rng.uniform(-0.12, 0.12), rng.uniform(-0.08, 0.08), z)
            cut = cut_all_pairs(points + np.array(offset), RIM)
            expected = bool(np.all(np.abs(cut) <= HALF + success.WALL_TOLERANCE_M))
            result = Scene(monkeypatch, hull, rotation, offset).evaluation()
            assert result["no_point_outside_inner_walls"] == expected
            outcomes.append(expected)
    assert any(outcomes) and not all(outcomes)
