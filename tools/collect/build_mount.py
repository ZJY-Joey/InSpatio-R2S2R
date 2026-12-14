"""Build the mount file from mounts.json in a scene folder: one robot installed in one scene.

The mount file is small and does four things:
- it adds the scene file as a sublayer;
- under the scene's default prim it creates the robot root, references the robot file and puts
  the mounting pose on that root;
- the fixed joints that anchor the robot to the world (the fixed bases) store world coordinates;
  when the mounting pose is not the identity, their anchors move to the new place to match the links;
- it records the prim pairs whose collisions are turned off after mounting (such as table and base).

The scene file and the robot file do not reference each other and open on their own. Rerun after
changing mounts.json, the scene file or the robot file:
    tools/collect/isaac.sh tools/collect/build_mount.py [--scene workcell_sh] [--robot piper_dual]
It also updates the hashes of the files under the scene and robot folders in asset_manifest.json.
"""

import argparse
import hashlib
import json
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from r2s2r.simulators.isaac.assets.registry import (
    MANIFEST_PATH,
    ROBOT_PRIM,
    ROOT,
    get_robot,
    get_scene,
)


def world_anchored_joints(stage) -> list:
    """Joints of the robot file with one end on the world: [(path relative to the robot root,
    world end 0 or 1, joint), ...]."""
    root = stage.GetDefaultPrim().GetPath()
    found = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        for index, rel in enumerate((joint.GetBody0Rel(), joint.GetBody1Rel())):
            if not rel.GetTargets():
                found.append((str(prim.GetPath().MakeRelativePath(root)), index, joint))
    return found


def build(scene_name: str, robot_name: str):
    scene, robot = get_scene(scene_name), get_robot(robot_name)
    mount = scene.mount(robot_name)
    scene_root = Sdf.Layer.FindOrOpen(str(scene.usd)).defaultPrim
    robot_layer = Sdf.Layer.FindOrOpen(str(robot.usd))
    folder = mount.usd.parent
    if mount.usd.exists():
        mount.usd.unlink()
    layer = Sdf.Layer.CreateNew(str(mount.usd))
    layer.defaultPrim = scene_root
    layer.documentation = f"场景 {scene_name} 里装上机器人 {robot_name}\u3002由 tools/build_mount.py 按 {scene.mounts.name} 生成\uff0c不要手改\u3002"
    layer.subLayerPaths.append(os.path.relpath(scene.usd, folder))
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageMetersPerUnit(stage, robot_layer.pseudoRoot.GetInfo("metersPerUnit"))
    UsdGeom.SetStageUpAxis(stage, robot_layer.pseudoRoot.GetInfo("upAxis"))

    robot_path = f"/{scene_root}/{ROBOT_PRIM}"
    if stage.GetPrimAtPath(robot_path):
        raise ValueError(f"the scene already has a prim {robot_path}, the name of the robot root")
    root = UsdGeom.Xform.Define(stage, robot_path)
    root.GetPrim().GetReferences().AddReference(os.path.relpath(robot.usd, folder))
    transform = mount.T_scene_robot
    root.AddTransformOp().Set(Gf.Matrix4d(*transform.T.ravel().tolist()))

    # Fixed bases: a joint's world-side anchor is in world coordinates and does not follow the root,
    # so it is moved to the new place here, keeping anchors and links consistent in the file.
    # Isaac Lab does not need this step: on reset it writes the root pose from the arm's init_state;
    # measured on 2026-12-02, the bases land where expected without it.
    # Nothing is written when the mounting pose is the identity, so values stay as they are.
    if not np.array_equal(transform, np.eye(4)):
        robot_stage = Usd.Stage.Open(str(robot.usd))
        for path, index, joint in world_anchored_joints(robot_stage):
            position = getattr(joint, f"GetLocalPos{index}Attr")().Get() or Gf.Vec3f(0)
            rotation = getattr(joint, f"GetLocalRot{index}Attr")().Get() or Gf.Quatf(1)
            anchor = np.eye(4)
            anchor[:3, :3] = Rotation.from_quat(
                [*rotation.GetImaginary(), rotation.GetReal()]
            ).as_matrix()
            anchor[:3, 3] = position
            moved = transform @ anchor
            x, y, z, w = Rotation.from_matrix(moved[:3, :3]).as_quat()
            target = UsdPhysics.Joint(stage.OverridePrim(f"{robot_path}/{path}"))
            getattr(target, f"CreateLocalPos{index}Attr")().Set(Gf.Vec3f(*moved[:3, 3].tolist()))
            getattr(target, f"CreateLocalRot{index}Attr")().Set(
                Gf.Quatf(float(w), float(x), float(y), float(z))
            )

    for scene_prim, robot_prim in mount.no_collision:
        owner = stage.GetPrimAtPath(f"/{scene_root}/{scene_prim}")
        other = stage.GetPrimAtPath(f"{robot_path}/{robot_prim}")
        if not owner or not other:
            raise ValueError(
                f"no_collision in mounts.json names a missing prim: {scene_prim} or {robot_prim}"
            )
        UsdPhysics.FilteredPairsAPI.Apply(owner).GetFilteredPairsRel().AddTarget(other.GetPath())
    layer.Save()
    return mount


def refresh_hashes(*folders, required=()) -> list:
    """Update the hashes of the files under these folders in the manifest; return the changed paths.

    Files in `required` that the manifest lacks are added; entries whose files are gone are removed.
    """
    manifest = json.loads(MANIFEST_PATH.read_text())
    prefixes = tuple(str(folder.relative_to(ROOT)) + "/" for folder in folders)
    listed = {record["path"] for record in manifest["files"]}
    for path in required:
        if str(path.relative_to(ROOT)) not in listed:
            manifest["files"].append({"path": str(path.relative_to(ROOT))})
    manifest["files"].sort(key=lambda record: record["path"])
    changed = []
    gone = [
        record["path"]
        for record in manifest["files"]
        if record["path"].startswith(prefixes) and not (ROOT / record["path"]).is_file()
    ]
    if gone:
        print("entries removed for files that no longer exist:", gone)
        manifest["files"] = [record for record in manifest["files"] if record["path"] not in gone]
        changed += gone
    for record in manifest["files"]:
        if record["path"].startswith(prefixes):
            digest = hashlib.sha256((ROOT / record["path"]).read_bytes()).hexdigest()
            if record.get("sha256") != digest:
                record["sha256"] = digest
                changed.append(record["path"])
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return changed


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scene", default="workcell_sh")
    parser.add_argument("--robot", default="piper_dual")
    args = parser.parse_args()
    mount = build(args.scene, args.robot)
    scene, robot = get_scene(args.scene), get_robot(args.robot)
    changed = refresh_hashes(
        scene.usd.parent, robot.usd.parent, required=(scene.usd, scene.mounts, mount.usd, robot.usd)
    )
    print(
        "MOUNT_BUILT",
        mount.usd.relative_to(ROOT),
        "mounting translation",
        mount.T_scene_robot[:3, 3].tolist(),
    )
    print("manifest hashes updated for:", changed or "none")
    print(
        "if the robot or the mounting pose changed, run tools/collect/isaac.sh tools/collect/export_kinematics.py next"
    )


if __name__ == "__main__":
    main()
