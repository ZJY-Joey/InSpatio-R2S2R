"""Make the basket a rigid body that can be pushed. Idempotent: once patched, it only checks.

The unpatched basket has only five collision boxes (floor and four walls) and no rigid body, so in
simulation it is fixed to the world, while the real basket gets knocked by the gripper or objects.
This adds a rigid body and a mass to its root. Inertia and centre of mass are left to PhysX, which
computes them from the five boxes.
The plastic physics material of the boxes (static friction 0.5, dynamic 0.4, restitution 0.05) is
the asset's own and stays.

Usage: tools/collect/isaac.sh tools/collect/patch_basket_dynamic.py
The hashes and the mass in the asset manifest are updated afterwards.
"""

import hashlib
import json

from pxr import Usd, UsdPhysics

from r2s2r.simulators.isaac.assets.registry import MANIFEST_PATH, ROOT, get_container

CONTAINER = "basket_shallow"
MASS_KG = 0.25  # the real basket weighs 250 g (given by the user on 2026-11-30)


def main():
    container = get_container(CONTAINER)
    stage = Usd.Stage.Open(str(container.usd))
    root = stage.GetDefaultPrim()
    colliders = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.CollisionAPI)]
    if len(colliders) != 5:
        raise ValueError(
            f"{container.usd.name} should have 5 collision boxes, it has {len(colliders)}"
        )
    for prim in Usd.PrimRange(root):
        if prim != root and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(
                f"{prim.GetPath()} must not be a rigid body: only the basket root is one"
            )
    UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(MASS_KG)
    stage.GetRootLayer().Save()

    manifest = json.loads(MANIFEST_PATH.read_text())
    relative = str(container.usd.relative_to(ROOT))
    for record in manifest["files"]:
        if record["path"] == relative:
            record["sha256"] = hashlib.sha256(container.usd.read_bytes()).hexdigest()
    manifest["containers"][CONTAINER]["mass_kg"] = MASS_KG
    manifest["provenance"]["containers"] = (
        "The source shallow.usdc contains collision boxes. tools/collect/patch_basket_dynamic.py "
        "adds a rigid body with mass 0.25 kg to its root."
    )
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print("PATCHED", relative, flush=True)


if __name__ == "__main__":
    main()
