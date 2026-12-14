"""Light 3D kinematic collision checks (numpy + pinocchio only, no simulator).

Models the measured geometry of the dual-arm Piper station (from scene.usdc / robot.usdc /
shallow.usdc):
- table top (table_top_z), white left partition (x <= -0.499 m), backdrop (y >= 0.535 m);
- the hollow, movable 5-sided basket (floor + 4 walls, planned with an 8.5 mm wall, telling "inside
  the cavity" from "hitting a wall or the rim");
- capsules of the Piper links + the real 4-layer gripper envelope (with the wide upper bracket at
  z=-56..-76 mm) + the 164 mm wide palm + the D435 wrist camera on the -X side;
- the envelope of the idle arm + the convex hull of the held object.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from r2s2r.collect.experts.context import ContainerState
from r2s2r.collect.experts.planning.gripper_geometry import (
    PALM_AND_CAM_TCP_PTS,
    RadialProfile,
    points_clear_item,
)
from r2s2r.collect.experts.planning.gripper_geometry import ee_clears_item as ee_clears_item
from r2s2r.collect.experts.planning.kinematics import ArmKinematics
from r2s2r.simulators.isaac.assets.registry import get_container, get_scene

# Static collision faces of the scene and the basket wall thickness. The values are registered in
# assets/asset_manifest.json (left_wall_x_m and backdrop_y_m of the scene entry,
# wall_thickness_m of the container entry); layouts, evaluation tools and this module read the same
# values; tests/unit/collect/test_offline.py checks them against the USD files.
# This module is tuned for the one station, so it takes the default scene and basket.
LEFT_WALL_X_M = get_scene().left_wall_x_m  # the face of the white left partition towards the table
BACKDROP_Y_M = get_scene().backdrop_y_m  # the face of the backdrop towards the table
# Single wall thickness for planning (collision box wall 4 mm, visual outer edge 8.2 mm)
BASKET_WALL_THICKNESS_M = get_container().wall_thickness_m


_PALM_OVER_ITEM_PTS = np.array(
    [
        [-0.042, -0.030, -0.073],
        [-0.042, 0.0, -0.073],
        [-0.042, 0.030, -0.073],
        [0.033, -0.030, -0.073],
        [0.033, 0.0, -0.073],
        [0.033, 0.030, -0.073],
        [-0.090, -0.030, -0.091],
        [-0.090, 0.017, -0.091],
    ],
    dtype=np.float64,
)


def palm_over_item_min_z_rel(rot: np.ndarray) -> float:
    """For a TCP rotation, the lowest vertical offset (m) of the palm bottom / wrist camera from the
    TCP origin."""
    return float((_PALM_OVER_ITEM_PTS @ rot.T)[:, 2].min())


def palm_clears_item(
    tcp_pose: np.ndarray,
    item_pose: np.ndarray,
    item_bounds_m: np.ndarray,
    *,
    margin_m: float = 0.004,
    radial_profile: RadialProfile | None = None,
) -> bool:
    """Exact 3D check: at this grasp pose, do the palm bottom and the wrist camera enter the
    object (axisymmetric profile if given, else bounding box)."""
    pts_w = PALM_AND_CAM_TCP_PTS @ tcp_pose[:3, :3].T + tcp_pose[:3, 3]
    pts_item = (pts_w - item_pose[:3, 3]) @ item_pose[:3, :3]
    return points_clear_item(
        pts_item, item_bounds_m, margin_m=margin_m, radial_profile=radial_profile
    )


def finger_tcp_points(opening_m: float) -> np.ndarray:
    """4-layer outline points of the two Piper fingers at opening opening_m (TCP frame, matching the
    measured fingertip z=0.000 m in robot.usdc)."""
    half = 0.5 * float(np.clip(opening_m, 0.0, 0.10))
    pts = []
    # Measured 4-layer outline: fingertip pad (z=0.000, x=+-11.5 mm) -> lower finger -> middle
    # finger -> wide upper bracket (+26.5 mm!)
    slices = (
        (0.0005, 0.012, half + 0.008),
        (-0.0250, 0.017, half + 0.014),
        (-0.0480, 0.022, half + 0.021),
        (-0.0750, 0.028, half + 0.027),
    )
    for z, hx, oy in slices:
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                pts.append([sx * hx, sy * oy, z])
    return np.asarray(pts, dtype=np.float64)


@dataclass(frozen=True)
class CollisionResult:
    ok: bool
    clearance_m: float
    reason: str = ""


class BasketCollider:
    """Collider of the hollow 5-sided basket: tells the cavity, the 4 walls and the floor apart."""

    def __init__(self, basket: ContainerState):
        self.origin = np.asarray(basket.pose[:3, 3], dtype=np.float64)
        self.rot = np.asarray(basket.pose[:3, :3], dtype=np.float64)
        self.inner_hx = float(basket.inner_half_extent_m[0])
        self.inner_hy = float(basket.inner_half_extent_m[1])
        self.outer_hx = self.inner_hx + BASKET_WALL_THICKNESS_M
        self.outer_hy = self.inner_hy + BASKET_WALL_THICKNESS_M
        self.rim_z = float(basket.rim_height_m)
        self.floor_z = float(basket.floor_top_m)

    def to_local(self, pts_world: np.ndarray) -> np.ndarray:
        return (pts_world - self.origin) @ self.rot

    def min_clearance(
        self, pts_world: np.ndarray, *, extra_wall_pad: float = 0.0, extra_rim_pad: float = 0.0
    ) -> float:
        """Signed smallest distance of the points to the hollow 5-sided basket (floor + 4 walls);
        negative means penetration."""
        if len(pts_world) == 0:
            return 1.0
        loc = self.to_local(pts_world)
        ax = np.abs(loc[:, 0])
        ay = np.abs(loc[:, 1])
        z = loc[:, 2]

        in_hx = self.inner_hx - extra_wall_pad
        in_hy = self.inner_hy - extra_wall_pad
        out_hx = self.outer_hx + extra_wall_pad
        out_hy = self.outer_hy + extra_wall_pad
        rim = self.rim_z + extra_rim_pad
        flr = self.floor_z + 0.001

        # 1) Floor AABB: |x|<=out_hx, |y|<=out_hy, z in [-0.005, flr]
        dx_f = np.maximum(0.0, ax - out_hx)
        dy_f = np.maximum(0.0, ay - out_hy)
        dz_f = np.maximum(0.0, np.maximum(z - flr, -0.005 - z))
        out_f = np.sqrt(dx_f * dx_f + dy_f * dy_f + dz_f * dz_f)
        in_f = np.maximum(np.maximum(ax - out_hx, ay - out_hy), np.maximum(z - flr, -0.005 - z))
        sdf_floor = np.where(in_f < 0.0, in_f, out_f)

        # 2) X walls (+-x): |x| in [in_hx, out_hx], |y| <= out_hy, z in [0, rim]
        dx_wx = np.maximum(0.0, np.maximum(in_hx - ax, ax - out_hx))
        dy_wx = np.maximum(0.0, ay - out_hy)
        dz_wx = np.maximum(0.0, np.maximum(z - rim, -z))
        out_wx = np.sqrt(dx_wx * dx_wx + dy_wx * dy_wx + dz_wx * dz_wx)
        in_wx = np.maximum(
            np.maximum(np.maximum(in_hx - ax, ax - out_hx), ay - out_hy), np.maximum(z - rim, -z)
        )
        sdf_wx = np.where(in_wx < 0.0, in_wx, out_wx)

        # 3) Y walls (+-y): |x| <= out_hx, |y| in [in_hy, out_hy], z in [0, rim]
        dx_wy = np.maximum(0.0, ax - out_hx)
        dy_wy = np.maximum(0.0, np.maximum(in_hy - ay, ay - out_hy))
        dz_wy = dz_wx
        out_wy = np.sqrt(dx_wy * dx_wy + dy_wy * dy_wy + dz_wy * dz_wy)
        in_wy = np.maximum(
            np.maximum(ax - out_hx, np.maximum(in_hy - ay, ay - out_hy)), np.maximum(z - rim, -z)
        )
        sdf_wy = np.where(in_wy < 0.0, in_wy, out_wy)

        return float(np.minimum(sdf_floor, np.minimum(sdf_wx, sdf_wy)).min())

    def check_points_against_walls(
        self,
        pts_world: np.ndarray,
        *,
        wall_margin_m: float = 0.004,
        rim_margin_m: float = 0.004,
        ignore_floor: bool = False,
    ) -> float:
        """Smallest margin of the points to the basket walls (and optionally the floor); >= 0 is safe."""
        if len(pts_world) == 0:
            return 1.0
        loc = self.to_local(pts_world)
        ax, ay, z = np.abs(loc[:, 0]), np.abs(loc[:, 1]), loc[:, 2]
        in_hx = self.inner_hx - wall_margin_m
        in_hy = self.inner_hy - wall_margin_m
        out_hx = self.outer_hx + wall_margin_m
        out_hy = self.outer_hy + wall_margin_m
        rim = self.rim_z + rim_margin_m

        dx_wx = np.maximum(0.0, np.maximum(in_hx - ax, ax - out_hx))
        dy_wx = np.maximum(0.0, ay - out_hy)
        dz_w = np.maximum(0.0, np.maximum(z - rim, -z))
        in_wx = np.maximum(
            np.maximum(np.maximum(in_hx - ax, ax - out_hx), ay - out_hy), np.maximum(z - rim, -z)
        )
        sdf_wx = np.where(in_wx < 0.0, in_wx, np.sqrt(dx_wx * dx_wx + dy_wx * dy_wx + dz_w * dz_w))

        dx_wy = np.maximum(0.0, ax - out_hx)
        dy_wy = np.maximum(0.0, np.maximum(in_hy - ay, ay - out_hy))
        in_wy = np.maximum(
            np.maximum(ax - out_hx, np.maximum(in_hy - ay, ay - out_hy)), np.maximum(z - rim, -z)
        )
        sdf_wy = np.where(in_wy < 0.0, in_wy, np.sqrt(dx_wy * dx_wy + dy_wy * dy_wy + dz_w * dz_w))

        d = np.minimum(sdf_wx, sdf_wy)
        if not ignore_floor:
            flr = self.floor_z + 0.001
            dx_f = np.maximum(0.0, ax - out_hx)
            dy_f = np.maximum(0.0, ay - out_hy)
            dz_f = np.maximum(0.0, np.maximum(z - flr, -0.005 - z))
            in_f = np.maximum(np.maximum(ax - out_hx, ay - out_hy), np.maximum(z - flr, -0.005 - z))
            sdf_f = np.where(in_f < 0.0, in_f, np.sqrt(dx_f * dx_f + dy_f * dy_f + dz_f * dz_f))
            d = np.minimum(d, sdf_f)
        return float(d.min())


class WorkcellCollisionChecker:
    """The scene collision checker shared by one grasp plan."""

    def __init__(
        self,
        kinematics: dict[str, ArmKinematics],
        table_top_z_m: float,
        basket: ContainerState,
        idle_arm_qpos: dict[str, np.ndarray],
    ):
        self.kin = kinematics
        self.table_z = float(table_top_z_m)
        self.basket = BasketCollider(basket)
        self.idle_pts: dict[str, np.ndarray] = {}
        for side, q6 in idle_arm_qpos.items():
            self.idle_pts[side] = self._arm_sample_points(side, q6, opening_m=0.10)[2]

    def _arm_sample_points(
        self, side: str, q6: np.ndarray, opening_m: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (non_finger_pts, finger_pts, all_pts) in the world frame.

        Layout of non_finger_pts:
          [0:3] elbow-forearm capsule axis (link3 -> link4, measured radius ~48 mm)
          [3:6] wrist motor housing axis (link4 -> link5, measured radius ~42 mm)
          [6:7] end flange (link6, measured radius ~20 mm)
          [7:]  outline points of palm + wrist camera (actual size, no extra radius)
        """
        tcp, links = self.kin[side].fk_summary(q6)
        r_tcp, p_tcp = tcp[:3, :3], tcp[:3, 3]
        p3, p4, p5, p6 = links["link3"], links["link4"], links["link5"], links["link6"]
        arm_pts = np.array(
            [
                p3,
                (2.0 * p3 + p4) / 3.0,
                (p3 + 2.0 * p4) / 3.0,
                p4,
                0.5 * (p4 + p5),
                p5,
                p6,
            ],
            dtype=np.float64,
        )
        palm_cam = PALM_AND_CAM_TCP_PTS @ r_tcp.T + p_tcp
        non_finger = np.vstack([arm_pts, palm_cam])
        fingers = finger_tcp_points(opening_m) @ r_tcp.T + p_tcp
        return non_finger, fingers, np.vstack([non_finger, fingers])

    def check_tcp_quick(
        self,
        tcp_pose: np.ndarray,
        opening_m: float,
        *,
        basket_wall_margin_m: float = 0.005,
        basket_rim_margin_m: float = 0.005,
        min_finger_table_m: float = 0.001,
        min_palm_table_m: float = 0.010,
        wall_margin_m: float = 0.006,
        check_basket: bool = True,
    ) -> CollisionResult:
        """Very fast geometric pre-pruning without IK: do the two fingers + palm + wrist camera at the
        TCP hit the table, a wall or the basket."""
        r_tcp, p_tcp = tcp_pose[:3, :3], tcp_pose[:3, 3]
        palm_cam = PALM_AND_CAM_TCP_PTS @ r_tcp.T + p_tcp
        fingers = finger_tcp_points(opening_m) @ r_tcp.T + p_tcp

        palm_table = float(palm_cam[:, 2].min()) - self.table_z
        if palm_table < min_palm_table_m:
            return CollisionResult(False, palm_table, "palm_or_cam_hits_table")
        finger_table = float(fingers[:, 2].min()) - self.table_z
        if finger_table < min_finger_table_m:
            return CollisionResult(False, finger_table, "finger_hits_table")

        all_ee = np.vstack([palm_cam, fingers])
        left_clear = float(all_ee[:, 0].min()) - LEFT_WALL_X_M
        if left_clear < wall_margin_m:
            return CollisionResult(False, left_clear, "ee_hits_left_wall")
        back_clear = BACKDROP_Y_M - float(all_ee[:, 1].max())
        if back_clear < wall_margin_m:
            return CollisionResult(False, back_clear, "ee_hits_backdrop")

        min_clear = min(palm_table, finger_table, left_clear, back_clear)
        if check_basket:
            b_clear = self.basket.check_points_against_walls(
                all_ee, wall_margin_m=basket_wall_margin_m, rim_margin_m=basket_rim_margin_m
            )
            if b_clear < 0.0:
                return CollisionResult(False, b_clear, "ee_hits_basket")
            min_clear = min(min_clear, b_clear)
        return CollisionResult(True, min_clear)

    def check_pose(
        self,
        side: str,
        q6: np.ndarray,
        opening_m: float,
        *,
        held_hull_m: np.ndarray | None = None,
        tcp_in_item: np.ndarray | None = None,
        basket_wall_margin_m: float = 0.005,
        basket_rim_margin_m: float = 0.005,
        min_finger_table_m: float = 0.001,
        min_non_finger_table_m: float = 0.008,
        wall_margin_m: float = 0.006,
        check_basket: bool = True,
        ignore_basket_floor_for_item: bool = False,
    ) -> CollisionResult:
        """Full 3D collision check of the whole arm + gripper + wrist camera + optionally the held object."""
        non_finger, fingers, all_pts = self._arm_sample_points(side, q6, opening_m)
        forearm_pts = non_finger[:3]  # link3 -> link4, radius 48 mm
        wrist_pts = non_finger[3:6]  # link4 -> link5, radius 42 mm
        flange_pts = non_finger[6:7]  # link6, radius 20 mm
        palm_pts = non_finger[7:]  # surface envelope points
        ee_pts = np.vstack([palm_pts, fingers])

        # 1. Table (forearm and wrist reduced by their measured cross-section radii, so elbow and
        # wrist never press on the table when crossing diagonally)
        forearm_table = float(forearm_pts[:, 2].min()) - self.table_z - 0.036
        wrist_table = float(wrist_pts[:, 2].min()) - self.table_z - 0.034
        arm_link_table = min(forearm_table, wrist_table)
        palm_table = float(palm_pts[:, 2].min()) - self.table_z
        finger_table = float(fingers[:, 2].min()) - self.table_z
        if arm_link_table < 0.005:
            return CollisionResult(False, arm_link_table, "arm_link_hits_table")
        if palm_table < min_non_finger_table_m:
            return CollisionResult(False, palm_table, "palm_or_cam_hits_table")
        if finger_table < min_finger_table_m:
            return CollisionResult(False, finger_table, "finger_hits_table")

        # 2. Left partition and backdrop (links reduced by a 35 mm radius, the end by its measured outline)
        left_ee = float(ee_pts[:, 0].min()) - LEFT_WALL_X_M
        left_arm = float(non_finger[:6, 0].min()) - LEFT_WALL_X_M - 0.035
        left_clear = min(left_ee, left_arm)
        if left_clear < wall_margin_m:
            return CollisionResult(False, left_clear, "hits_left_wall")
        back_ee = BACKDROP_Y_M - float(ee_pts[:, 1].max())
        back_arm = BACKDROP_Y_M - float(non_finger[:6, 1].max()) - 0.035
        back_clear = min(back_ee, back_arm)
        if back_clear < wall_margin_m:
            return CollisionResult(False, back_clear, "hits_backdrop")

        # 3. The idle arm
        other_side = "right" if side == "left" else "left"
        other_pts = self.idle_pts.get(other_side)
        inter_clear = 1.0
        if other_pts is not None:
            inter_clear = float(
                np.linalg.norm(all_pts[:, None, :] - other_pts[None, :, :], axis=-1).min()
            )
            if inter_clear < 0.028:
                return CollisionResult(False, inter_clear - 0.028, "inter_arm_collision")

        min_clear = min(
            arm_link_table, palm_table, finger_table, left_clear, back_clear, inter_clear - 0.028
        )

        # 4. Hollow 5-sided basket (elbow link3 motor housing radius 55 mm measured + forearm / wrist
        # 40 / 37 mm, so the arm never presses on the rim while crossing the basket)
        if check_basket:
            b_ee = self.basket.check_points_against_walls(
                ee_pts, wall_margin_m=basket_wall_margin_m, rim_margin_m=basket_rim_margin_m
            )
            if b_ee < 0.0:
                return CollisionResult(False, b_ee, "ee_hits_basket")
            b_elbow = self.basket.check_points_against_walls(
                forearm_pts[:1],
                wall_margin_m=0.055 + basket_wall_margin_m,
                rim_margin_m=0.058 + basket_rim_margin_m,
            )
            if b_elbow < 0.0:
                return CollisionResult(False, b_elbow, "elbow_hits_basket")
            b_forearm = self.basket.check_points_against_walls(
                forearm_pts[1:],
                wall_margin_m=0.040 + basket_wall_margin_m,
                rim_margin_m=0.040 + basket_rim_margin_m,
            )
            if b_forearm < 0.0:
                return CollisionResult(False, b_forearm, "forearm_hits_basket")
            b_wrist = self.basket.check_points_against_walls(
                wrist_pts,
                wall_margin_m=0.037 + basket_wall_margin_m,
                rim_margin_m=0.038 + basket_rim_margin_m,
            )
            if b_wrist < 0.0:
                return CollisionResult(False, b_wrist, "wrist_hits_basket")
            b_flange = self.basket.check_points_against_walls(
                flange_pts,
                wall_margin_m=0.018 + basket_wall_margin_m,
                rim_margin_m=0.020 + basket_rim_margin_m,
            )
            if b_flange < 0.0:
                return CollisionResult(False, b_flange, "flange_hits_basket")
            min_clear = min(min_clear, b_ee, b_elbow, b_forearm, b_wrist, b_flange)

            if held_hull_m is not None and tcp_in_item is not None:
                tcp = self.kin[side].tcp_pose(q6)
                item_pose = tcp @ np.linalg.inv(tcp_in_item)
                hull_w = held_hull_m @ item_pose[:3, :3].T + item_pose[:3, 3]
                item_table = float(hull_w[:, 2].min()) - self.table_z
                if item_table < -0.002:
                    return CollisionResult(False, item_table, "held_item_hits_table")
                b_item = self.basket.check_points_against_walls(
                    hull_w,
                    wall_margin_m=max(0.002, basket_wall_margin_m - 0.002),
                    rim_margin_m=max(0.003, basket_rim_margin_m),
                    ignore_floor=ignore_basket_floor_for_item,
                )
                if b_item < 0.0:
                    return CollisionResult(False, b_item, "held_item_hits_basket")
                min_clear = min(min_clear, b_item)

        return CollisionResult(True, min_clear)

    def check_path(
        self,
        side: str,
        q_traj: np.ndarray,
        opening_m: float,
        *,
        stride: int = 2,
        **kwargs,
    ) -> CollisionResult:
        """Check collisions at samples along a joint trajectory; the end points are always checked."""
        traj = np.asarray(q_traj, dtype=np.float64)
        if traj.ndim == 1:
            traj = traj.reshape(1, -1)
        n = len(traj)
        if n == 0:
            return CollisionResult(True, 1.0)
        indices = list(range(0, n, max(1, stride)))
        if indices[-1] != n - 1:
            indices.append(n - 1)
        min_clear = 1.0
        for idx in indices:
            res = self.check_pose(side, traj[idx], opening_m, **kwargs)
            if not res.ok:
                return res
            min_clear = min(min_clear, res.clearance_m)
        return CollisionResult(True, min_clear)
