"""A fake ExpertContext without a simulator: a small kinematic world for testing experts and adapters
offline.

The rules are coarse: joint targets are reached at once; the gripper holds an object when it closes to
the object width with the TCP near it, after which the object follows the TCP;
on release the object drops straight onto the support below (basket floor or table). It checks only
the flow of an expert and its use of the interface, not that it would succeed physically.
"""

from __future__ import annotations

import numpy as np

from r2s2r.collect.experts.context import (
    ARMS,
    CamerasUnavailable,
    ContainerState,
    EpisodeSpec,
    EpisodeTimeout,
    ObjectState,
    Obs,
    SuccessReport,
    WorldState,
)
from r2s2r.collect.experts.planning.kinematics import ArmKinematics
from r2s2r.collect.pipeline.robot import load_robot_info
from r2s2r.simulators.isaac.assets.registry import get_container, get_object, get_scene


class FakeContext:
    def __init__(
        self,
        spec: EpisodeSpec,
        item_pose: np.ndarray,
        basket_pose: np.ndarray,
        max_steps: int = 2000,
    ):
        self.spec = spec
        self.instruction = "fake"
        self.control_dt = 0.05
        self.robot = load_robot_info()
        self.max_steps = max_steps
        self.actions, self.phases = [], []
        self._kinematics = {side: ArmKinematics(arm) for side, arm in self.robot.arms.items()}
        self._qpos = self.robot.home_qpos.copy()
        self._item_asset = get_object(spec.variant["sku"])
        self._basket_asset = get_container()
        self._item_pose, self._basket_pose = item_pose.copy(), basket_pose.copy()
        self._table_z = get_scene().table_top_z_m
        self._held_by, self._tcp_in_item = None, None
        self._width = float(np.sort(np.ptp(self._item_asset.bounds_m, axis=0)[:2])[0])

    def obs(self) -> Obs:
        step = len(self.actions)
        return Obs(
            step=step,
            time_s=step * self.control_dt,
            qpos=self._qpos.astype(np.float32),
            qvel=np.zeros(14, np.float32),
        )

    def _tcp(self, side):
        return self._kinematics[side].tcp_pose(self._qpos[self.robot.arm_slice(side)])

    def state(self) -> WorldState:
        item, basket = self._item_asset, self._basket_asset
        contact = {side: np.full(2, 5.0 if self._touching(side) else 0.0) for side in ARMS}
        return WorldState(
            objects={
                "target": ObjectState(
                    item.name,
                    item.label_zh,
                    item.label_en,
                    self._item_pose.copy(),
                    item.bounds_m,
                    item.hull_m,
                    item.mass_kg,
                )
            },
            containers={
                "basket": ContainerState(
                    basket.name,
                    self._basket_pose.copy(),
                    basket.inner_half_extent_m,
                    basket.rim_height_m,
                    basket.floor_top_m,
                )
            },
            table_top_z_m=self._table_z,
            tcp_pose={side: self._tcp(side) for side in ARMS},
            finger_contact_n=contact,
        )

    def _touching(self, side) -> bool:
        centre = (
            self._item_asset.hull_m.mean(0) @ self._item_pose[:3, :3].T + self._item_pose[:3, 3]
        )
        near = np.linalg.norm(self._tcp(side)[:3, 3] - centre) < 0.06
        return bool(near and self._qpos[self.robot.gripper_index(side)] <= self._width + 1e-4)

    def _in_basket_xy(self) -> bool:
        local = (self._item_pose[:3, 3] - self._basket_pose[:3, 3]) @ self._basket_pose[:3, :3]
        return bool(np.all(np.abs(local[:2]) <= self._basket_asset.inner_half_extent_m))

    def step(self, action14, phase: str = "") -> Obs:
        action = np.asarray(action14, float)
        if action.shape != (14,) or not np.isfinite(action).all():
            raise ValueError("an action must be 14 finite values")
        if len(self.actions) >= self.max_steps:
            raise EpisodeTimeout("fake environment step limit")
        self.actions.append(action.copy())
        self.phases.append(phase)
        self._qpos = action.copy()
        if self._held_by is None:
            for side in ARMS:
                if self._touching(side):
                    self._held_by = side
                    self._tcp_in_item = np.linalg.inv(self._item_pose) @ self._tcp(side)
        elif self._qpos[self.robot.gripper_index(self._held_by)] > self._width + 0.005:
            hull_z = (self._item_asset.hull_m @ self._item_pose[:3, :3].T)[:, 2].min()
            support = (
                (self._basket_pose[2, 3] + self._basket_asset.floor_top_m)
                if self._in_basket_xy()
                else self._table_z
            )
            self._item_pose[2, 3] = support - hull_z  # released: drops straight onto the support
            self._held_by = None
        else:
            self._item_pose = self._tcp(self._held_by) @ np.linalg.inv(self._tcp_in_item)
        return self.obs()

    def images(self) -> dict:
        raise CamerasUnavailable("the fake environment has no cameras")

    def success(self) -> SuccessReport:
        placed = self._held_by is None and self._in_basket_xy()
        return SuccessReport(
            success=placed,
            checks={"in_basket_xy": self._in_basket_xy(), "released": self._held_by is None},
        )
