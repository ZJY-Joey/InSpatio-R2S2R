"""The collision shape of the gripper, and geometric checks of whether a grasp hits the table or an
object. Depends only on numpy and scipy.

The shape comes from assets/robots/<robot>/kinematics/gripper_collision.json (exported from the USD by
tools/collect/export_gripper_collision.py);
each part is a set of convex-hull vertices in the TCP frame: z is the approach direction, y the
closing direction. The two fingers shift along y to the actual opening.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

FINGERS = {"finger_neg": -1.0, "finger_pos": 1.0}


@dataclass(frozen=True)
class GripperGeometry:
    parts: dict  # part name -> (N, 3) hull vertices at export (TCP frame)
    inner_half_opening_m: float  # distance of the finger inner faces from the centre at export
    _equations: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def load(cls, path: Path) -> GripperGeometry:
        data = json.loads(Path(path).read_text())
        return cls(
            {name: np.asarray(points, float) for name, points in data["parts"].items()},
            float(data["inner_half_opening_m"]),
        )

    def points(self, opening_m: float) -> dict:
        """Hull vertices of every part at opening opening_m (TCP frame)."""
        out = {}
        for name, points in self.parts.items():
            if name in FINGERS:
                points = points + np.array(
                    [0.0, FINGERS[name] * (opening_m / 2 - self.inner_half_opening_m), 0.0]
                )
            out[name] = points
        return out

    def collision(
        self,
        tcp_poses,
        opening_m: float,
        object_hull_world: np.ndarray,
        table_z: float,
        obstacles: dict | None = None,
        table_clearance_m: float = 0.003,
        object_clearance_m: float = 0.003,
    ) -> str | None:
        """The first collision when the gripper, open at opening_m, passes tcp_poses in turn; None
        when nothing is hit.

        Table: the lowest point of every part stays at or above table_z + table_clearance_m.
        Object and obstacles (name -> convex polyhedron vertices in world coordinates, such as the basket
        rim): no gripper vertex inside the hull (grown by object_clearance_m),
        and no hull vertex inside the hulls of the gripper parts.
        Only vertices are checked between hulls: edges crossing with all vertices outside are missed;
        the gripper vertices are dense, so this matters little in practice.
        """
        solids = {"object": object_hull_world, **(obstacles or {})}
        solid_eq = {name: ConvexHull(points).equations for name, points in solids.items()}
        parts = self.points(opening_m)
        key = round(float(opening_m), 6)
        if (
            key not in self._equations
        ):  # the hull plane equations depend only on the opening: cached
            self._equations[key] = {
                name: ConvexHull(points).equations for name, points in parts.items()
            }
        part_eq = self._equations[key]
        for index, pose in enumerate(tcp_poses):
            rotation, origin = np.asarray(pose)[:3, :3], np.asarray(pose)[:3, 3]
            local = {
                solid: (points - origin) @ rotation for solid, points in solids.items()
            }  # to the TCP frame
            for name, points in parts.items():
                world = points @ rotation.T + origin
                if world[:, 2].min() < table_z + table_clearance_m:
                    return f"pose {index} {name} hits the table ({(table_z - world[:, 2].min()) * 1000:+.0f} mm low)"
                for solid, eq in solid_eq.items():
                    if np.any(np.all(world @ eq[:, :3].T + eq[:, 3] <= object_clearance_m, axis=1)):
                        return f"pose {index} {name} hits the {solid}"
                    own = part_eq[name]
                    if np.any(np.all(local[solid] @ own[:, :3].T + own[:, 3] <= 0.0, axis=1)):
                        return f"pose {index} {solid} reaches into {name}"
        return None
