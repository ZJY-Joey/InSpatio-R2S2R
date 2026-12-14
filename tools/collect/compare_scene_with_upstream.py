"""Compare this repository's workcell (the scene with the robot mounted) prim by prim with the
reference USD model and print where they differ.

This side uses the mount file mount_piper_dual.usda, where the robot has one more root prim,
/World/Robot; the comparison drops that level to match the upstream names.

Both scenes are fully composed before comparing: world poses, mesh points, camera lens attributes,
joint attributes, mass and inertia, colliders and material bindings.
Tolerances 1e-7 (poses) and 1e-6 (the rest). Read-only: no file is changed.

Usage: tools/collect/isaac.sh tools/collect/compare_scene_with_upstream.py <upstream workcell.usda> [prim path prefix ...]
For example: tools/collect/isaac.sh tools/collect/compare_scene_with_upstream.py /path/to/reference/workcell.usda /World/LeftRobot /World/RightRobot
"""

import hashlib
import math
import sys

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from r2s2r.simulators.isaac.assets.registry import ROBOT_PRIM, get_scene

LENS = (
    "focalLength",
    "horizontalAperture",
    "verticalAperture",
    "horizontalApertureOffset",
    "verticalApertureOffset",
    "clippingRange",
)
JOINT_PREFIXES = ("physics:", "drive:", "physxJoint", "physxMimic", "physxLimit")


def world(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T


def plain(value):
    """Turn a USD value into a plain Python value that can be compared."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value
    try:
        return tuple(plain(item) for item in value)
    except TypeError:
        return str(value)


def upstream_name(path: str, robot_root: str) -> str:
    """Prim path in the mount file -> path in the upstream model: drop the robot root level."""
    if robot_root and (path == robot_root or path.startswith(robot_root + "/")):
        return robot_root.rsplit("/", 1)[0] + path[len(robot_root) :]
    return path


def snapshot(path, robot_root: str = ""):
    stage, table = Usd.Stage.Open(str(path)), {}
    named = lambda targets: [upstream_name(str(target), robot_root) for target in targets]  # noqa: E731
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsActive():
            continue
        entry = {}
        if prim.IsA(UsdGeom.Xformable):
            entry["world"] = world(prim)
        if prim.IsA(UsdGeom.Mesh):
            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            digest = (
                hashlib.sha256(np.asarray(points, np.float64).round(7).tobytes()).hexdigest()[:12]
                if points
                else None
            )
            entry["mesh"] = (len(points) if points else 0, digest)
        if prim.IsA(UsdGeom.Camera):
            entry["camera"] = {name: plain(prim.GetAttribute(name).Get()) for name in LENS}
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            entry["joint"] = {
                a.GetName(): plain(a.Get())
                for a in prim.GetAttributes()
                if a.GetName().startswith(JOINT_PREFIXES) and a.Get() is not None
            }
            entry["joint"].update(
                type=prim.GetTypeName(),
                body0=plain(named(joint.GetBody0Rel().GetTargets())),
                body1=plain(named(joint.GetBody1Rel().GetTargets())),
            )
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.MassAPI):
            mass = UsdPhysics.MassAPI(prim)
            entry["body"] = {
                "rigid": prim.HasAPI(UsdPhysics.RigidBodyAPI),
                "mass": mass.GetMassAttr().Get(),
                "com": plain(mass.GetCenterOfMassAttr().Get()),
                "inertia": plain(mass.GetDiagonalInertiaAttr().Get()),
                "kinematic": plain(prim.GetAttribute("physics:kinematicEnabled").Get()),
            }
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            relationship = prim.GetRelationship("physics:filteredPairs")
            entry["collider"] = {
                "enabled": prim.GetAttribute("physics:collisionEnabled").Get(),
                "approximation": plain(prim.GetAttribute("physics:approximation").Get()),
                "physics_material": upstream_name(
                    str(
                        UsdShade.MaterialBindingAPI(prim)
                        .GetDirectBinding("physics")
                        .GetMaterialPath()
                    ),
                    robot_root,
                ),
                "filtered_pairs": plain(sorted(named(relationship.GetTargets())))
                if relationship
                else (),
            }
        if prim.IsA(UsdGeom.Gprim):
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            entry["material"] = (
                upstream_name(str(material.GetPath()), robot_root) if material else None
            )
        if str(prim.GetPath()) != robot_root:  # the robot root has no upstream counterpart
            table[upstream_name(str(prim.GetPath()), robot_root)] = entry
    return table


def same(a, b):
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return bool(np.allclose(a, b, atol=1e-7, rtol=0))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=False))
    if isinstance(a, float) and isinstance(b, float):
        return (math.isinf(a) and a == b) or abs(a - b) <= 1e-6 * max(1.0, abs(a))
    return a == b


def describe(field, a, b):
    if field == "world" and a is not None and b is not None:
        rotation = a[:3, :3].T @ b[:3, :3]
        angle = math.degrees(math.acos(float(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))
        return f"position differs by {np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000:.3f} mm, orientation by {angle:.4f} deg"
    if isinstance(a, dict) and isinstance(b, dict):
        return "; ".join(
            f"{k}: {a.get(k)} → {b.get(k)}"
            for k in sorted(set(a) | set(b))
            if not same(a.get(k), b.get(k))
        )
    return f"{a} → {b}"


def main():
    upstream_path, prefixes = sys.argv[1], tuple(sys.argv[2:]) or ("/",)
    ours_path = get_scene().mount().usd
    upstream, ours = snapshot(upstream_path), snapshot(ours_path, f"/World/{ROBOT_PRIM}")
    keep = lambda table: {path for path in table if path.startswith(prefixes)}  # noqa: E731
    in_upstream, in_ours = keep(upstream), keep(ours)
    print(
        f"upstream {upstream_path}: {len(in_upstream)} prims; this repository {ours_path.name}: {len(in_ours)} prims"
    )
    for label, paths in (
        ("only upstream", in_upstream - in_ours),
        ("only in this repository", in_ours - in_upstream),
    ):
        roots = sorted({"/".join(path.split("/")[:3]) for path in paths})
        if paths:
            print(f"{len(paths)} prims {label}, under these branches: {roots}")
    differences = 0
    for path in sorted(in_upstream & in_ours):
        for field in sorted(set(upstream[path]) | set(ours[path])):
            a, b = upstream[path].get(field), ours[path].get(field)
            if not same(a, b):
                differences += 1
                print(f"differs [{field}] {path}: {describe(field, a, b)}")
    print(
        f"{len(in_upstream & in_ours)} common prims, {differences} differing attributes (upstream left of the arrow, this repository right)"
    )

    def relative(table, a, b):
        return np.linalg.inv(table[a]["world"]) @ table[b]["world"]

    print("\nKey relative poses (upstream | this repository, translation in mm)")
    pairs = [
        (
            "right arm base in the left arm base frame",
            "/World/LeftRobot/base_link",
            "/World/RightRobot/base_link",
        ),
        (
            "left wrist VGA camera under the left arm link6",
            "/World/LeftRobot/link6",
            "/World/LeftRobot/camera_link/SensorRig/OpticalFrame/Camera_640x480",
        ),
        (
            "right wrist VGA camera under the right arm link6",
            "/World/RightRobot/link6",
            "/World/RightRobot/camera_link/SensorRig/OpticalFrame/Camera_640x480",
        ),
        (
            "head VGA camera in the left arm base frame",
            "/World/LeftRobot/base_link",
            "/World/top_Mount/OpticalFrame/Camera_640x480",
        ),
        ("table top in the left arm base frame", "/World/LeftRobot/base_link", "/World/Table"),
        ("table top in the right arm base frame", "/World/RightRobot/base_link", "/World/Table"),
    ]
    for label, a, b in pairs:
        up, mine = relative(upstream, a, b), relative(ours, a, b)
        print(
            f"  {label}: {np.round(up[:3, 3] * 1000, 2).tolist()} | {np.round(mine[:3, 3] * 1000, 2).tolist()}"
            f"  {'same' if same(up, mine) else 'DIFFERENT'}"
        )


if __name__ == "__main__":
    main()
