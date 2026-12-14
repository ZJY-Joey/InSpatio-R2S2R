"""Export the convex-hull vertices of the gripper colliders from the robot USD to
assets/robots/piper_dual/kinematics/gripper_collision.json.

Experts use it to check whether the gripper would hit the table or an object while planning a grasp
(experts must not import the simulator, hence a static file).
Coordinates are in the TCP frame: the origin is midway between the two fingertips, z is the approach
direction and y the closing direction (the tcp definition of robot.json).
Parts: palm (the palm housing), camera (the wrist camera), finger_neg / finger_pos (the fingers on
the negative and positive y side),
and flange, rigidly attached to the gripper.
The fingers are recorded at the opening of the export, with the distance of their inner faces from
the centre (inner_half_opening_m); users shift them along y to the actual opening.
Only the left arm is read (both grippers are the same). Rerun after changing the robot USD:
tools/collect/isaac.sh tools/collect/export_gripper_collision.py
"""

import json
import os
import sys
import traceback
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

PARTS = {
    "palm": "gripper_base",
    "finger_neg": "gripper_link1",
    "finger_pos": "gripper_link2",
    "camera": "camera_link",
    "flange": "flange_link",
}  # the flange is rigid with the gripper and kept in the TCP frame too (link6 has no collider in USD)


def main():
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull

    from r2s2r.simulators.isaac.assets.registry import get_robot

    robot = get_robot()
    info = robot.description()
    tcp_offset = np.asarray(info["tcp"]["offset_m"], float)
    stage = Usd.Stage.Open(str(robot.usd))
    cache = UsdGeom.XformCache()
    base = next(
        p
        for p in stage.Traverse()
        if p.GetName() == info["tcp"]["link"] and "LeftRobot" in str(p.GetPath())
    )
    to_base = cache.GetLocalToWorldTransform(base).GetInverse()
    arm_root = base.GetParent()
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "guide", "render"])
    parts = {}
    for part, link in PARTS.items():
        points = []
        for prim in Usd.PrimRange(arm_root):
            path = str(prim.GetPath())
            if (
                f"/{link}/" not in path + "/"
                or not prim.HasAPI(UsdPhysics.CollisionAPI)
                or not prim.IsA(UsdGeom.Gprim)
            ):
                continue
            matrix = cache.GetLocalToWorldTransform(prim) * to_base
            if prim.IsA(UsdGeom.Mesh):
                local = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            else:  # boxes and other primitives: the 8 corners of their own bounding box
                box = bounds.ComputeUntransformedBound(prim).GetRange()
                local = [box.GetCorner(i) for i in range(8)]
            points += [list(matrix.Transform(p)) for p in local]
        if not points:
            raise RuntimeError(f"no collision mesh found under {link}")
        points = np.asarray(points) - tcp_offset
        hull = points[ConvexHull(points).vertices]
        parts[part] = np.round(hull, 5).tolist()
        print(
            f"{part}: {len(points)} mesh vertices -> hull of {len(hull)}; range {hull.min(0).round(4)} to {hull.max(0).round(4)}"
        )
    inner = min(
        np.abs(np.asarray(parts["finger_neg"])[:, 1]).min(),
        np.abs(np.asarray(parts["finger_pos"])[:, 1]).min(),
    )
    out = Path(robot.kinematics) / "gripper_collision.json"
    out.write_text(
        json.dumps(
            {
                "note": "夹爪碰撞体的凸包顶点\uff0cTCP 坐标系\uff08z 接近方向\uff0cy 闭合方向\uff09\uff0c由 tools/export_gripper_collision.py 从 robot.usdc 导出",
                "inner_half_opening_m": round(float(inner), 5),
                "parts": parts,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    print(f"wrote {out}; finger inner faces at {inner * 1000:.1f} mm from the centre at export")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
    sys.stdout.flush()
    os._exit(0)
