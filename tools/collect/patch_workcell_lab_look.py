"""Bake the lab look and the partition colliders into the scene file
(assets/scenes/workcell_sh/scene.usdc). Idempotent: once patched, it changes nothing.

This tool writes two workcell properties into the asset so they apply on every scene load:
  1. The left partition /World/LeftWall gets a white material (white at the real station, blue in
     the upstream model).
  2. The left partition and the backdrop /World/Backdrop get static colliders (upstream they are
     only visual).
The lab wood grain of the table top is already in the scene file.

Usage: tools/collect/isaac.sh tools/collect/patch_workcell_lab_look.py
The hashes in the asset manifest are updated afterwards.
"""

import hashlib
import json

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from r2s2r.simulators.isaac.assets.registry import MANIFEST_PATH, ROOT, get_scene

WHITE_PARTITION = (0.85, 0.83, 0.80)  # the WHITE_PARTITION of the old code
WHITE_ROUGHNESS = 0.7
MATERIAL = "/World/Looks/WhitePartition"
LEFT_WALL, BACKDROP = "/World/LeftWall", "/World/Backdrop"


def main():
    scene = get_scene("workcell_sh")
    stage = Usd.Stage.Open(str(scene.usd))
    material = UsdShade.Material.Define(stage, MATERIAL)
    shader = UsdShade.Shader.Define(stage, MATERIAL + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*WHITE_PARTITION))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(WHITE_ROUGHNESS)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(LEFT_WALL)).Bind(material)
    for path in (LEFT_WALL, BACKDROP):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsA(UsdGeom.Cube):
            raise ValueError(f"{path} should be a Cube, it is a {prim.GetTypeName()}")
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"{path} must not be a rigid body")
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    stage.GetRootLayer().Save()

    manifest = json.loads(MANIFEST_PATH.read_text())
    relative = str(scene.usd.relative_to(ROOT))
    for record in manifest["files"]:
        if record["path"] == relative:
            record["sha256"] = hashlib.sha256(scene.usd.read_bytes()).hexdigest()
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print("PATCHED", relative, flush=True)


if __name__ == "__main__":
    main()
