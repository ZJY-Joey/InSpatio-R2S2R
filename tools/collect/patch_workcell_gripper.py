"""Bake three task-layer gripper changes into the robot file (assets/robots/piper_dual/robot.usdc).
Idempotent: once patched, it changes nothing.

The reference USD lacks these task-specific properties. This tool writes them into the asset:
  1. The palm collider of both arms, gripper_base/collisions/source_stl, goes from a convex hull to
     a convex decomposition (64 hulls).
     A hull fills the concave palm, so objects a few millimetres away already count as contact.
  2. The colliders of the four fingers get the contact material FingerContact: static friction
     0.7, dynamic friction 0.55, restitution 0.05.
     The values come from /World/Materials/Contact of an earlier PiPER scene; upstream has no
     material and uses the physics engine's default 0.5/0.5.
  3. The drive max force of the two main gripper joints, gripper_joint1, goes from 10 N to 20 N.
     Upstream has one main drive plus a mimic joint, so each finger gets about half the force
     (measured 5 N per finger at maxForce 10);
     at 20 N each finger gets about 10 N, the grip of the two independent 10 N drives of that
     earlier scene. Drive stiffness and damping stay.

Usage:
  tools/collect/isaac.sh tools/collect/patch_workcell_gripper.py           # patch the robot file and update the manifest hashes
  tools/collect/isaac.sh tools/collect/patch_workcell_gripper.py some.usd  # patch only that file (its default prim must be the robot root)
"""

import hashlib
import json
import sys
from pathlib import Path

from pxr import Sdf, Usd, UsdPhysics, UsdShade

from r2s2r.simulators.isaac.assets.registry import ROBOT_PRIM, asset_root, get_robot, manifest_path

ROBOTS = (f"/{ROBOT_PRIM}/LeftRobot", f"/{ROBOT_PRIM}/RightRobot")
FINGER_LINKS = ("gripper_link1", "gripper_link2")
PALM_COLLIDER = "gripper_base/collisions/source_stl"
PALM_DECOMPOSITION = (
    ("maxConvexHulls", 64, Sdf.ValueTypeNames.Int),
    ("hullVertexLimit", 64, Sdf.ValueTypeNames.Int),
    ("voxelResolution", 1000000, Sdf.ValueTypeNames.Int),
    ("shrinkWrap", True, Sdf.ValueTypeNames.Bool),
)
FINGER_MATERIAL = f"/{ROBOT_PRIM}/PickbinTaskMaterials/FingerContact"
FINGER_FRICTION = {"static": 0.7, "dynamic": 0.55, "restitution": 0.05}
GRIPPER_MAX_FORCE_N = 20.0


def patch_palms(stage):
    for robot in ROBOTS:
        prim = stage.GetPrimAtPath(f"{robot}/{PALM_COLLIDER}")
        if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f"palm collider not found: {robot}/{PALM_COLLIDER}")
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("convexDecomposition")
        prim.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
        for name, value, value_type in PALM_DECOMPOSITION:
            prim.CreateAttribute("physxConvexDecompositionCollision:" + name, value_type).Set(value)


def patch_fingers(stage):
    material = UsdShade.Material.Define(stage, FINGER_MATERIAL)
    friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction.CreateStaticFrictionAttr().Set(FINGER_FRICTION["static"])
    friction.CreateDynamicFrictionAttr().Set(FINGER_FRICTION["dynamic"])
    friction.CreateRestitutionAttr().Set(FINGER_FRICTION["restitution"])
    for robot in ROBOTS:
        for link in FINGER_LINKS:
            colliders = [
                prim
                for prim in Usd.PrimRange(
                    stage.GetPrimAtPath(f"{robot}/{link}"), Usd.TraverseInstanceProxies()
                )
                if prim.HasAPI(UsdPhysics.CollisionAPI)
            ]
            if not colliders:
                raise ValueError(f"no collider under {robot}/{link}")
            for prim in colliders:
                if prim.IsInstanceProxy():
                    raise ValueError(
                        f"finger collider is instanced; cannot bind a material: {prim.GetPath()}"
                    )
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    material, UsdShade.Tokens.weakerThanDescendants, "physics"
                )


def patch_gripper_force(stage):
    for robot in ROBOTS:
        prim = stage.GetPrimAtPath(f"{robot}/joints/gripper_joint1")
        drive = UsdPhysics.DriveAPI(prim, "linear")
        if not drive:
            raise ValueError(f"{prim.GetPath()} has no linear drive")
        drive.GetMaxForceAttr().Set(GRIPPER_MAX_FORCE_N)


def patch(usd_path: Path):
    stage = Usd.Stage.Open(str(usd_path))
    patch_palms(stage)
    patch_fingers(stage)
    patch_gripper_force(stage)
    stage.GetRootLayer().Save()


def update_manifest_hash(usd_path: Path):
    manifest_file = manifest_path()
    manifest = json.loads(manifest_file.read_text())
    relative = usd_path.relative_to(asset_root()).as_posix()
    for record in manifest["files"]:
        if record["path"] == relative:
            record["sha256"] = hashlib.sha256(usd_path.read_bytes()).hexdigest()
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")


def main():
    registered_path = get_robot("piper_dual").usd
    robot_usd = registered_path.resolve()
    target = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else robot_usd
    patch(target)
    if target == robot_usd:
        update_manifest_hash(registered_path)
    print("PATCHED", target, flush=True)


if __name__ == "__main__":
    main()
