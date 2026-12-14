"""Measure convex cooking changes on the same live actor used by the native ray probes."""

import numpy as np


def inspect(stage, product):
    import omni.physx
    from pxr import PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdUtils
    from scipy.spatial import ConvexHull

    cooking = omni.physx.get_physx_cooking_interface()
    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    cache = UsdGeom.XformCache()
    root_inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(product)))
    result = {}
    for prim in Usd.PrimRange(product, Usd.TraverseInstanceProxies()):
        if (
            not prim.IsA(UsdGeom.Mesh)
            or not prim.HasAPI(UsdPhysics.CollisionAPI)
            or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            or UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "convexHull"
        ):
            continue
        reps = []

        def collect(_status, convexes, dest=reps):
            dest.extend(np.asarray([[p.x, p.y, p.z] for p in h.vertices]) for h in convexes)

        cooking.request_convex_collision_representation(
            stage_id=stage_id,
            collision_prim_id=PhysicsSchemaTools.sdfPathToInt(prim.GetPath()),
            run_asynchronously=False,
            on_result=collect,
        )
        if len(reps) != 1:
            raise ValueError(f"expected one native convex representation for {prim.GetPath()}")
        xf = np.asarray(cache.GetLocalToWorldTransform(prim)) @ root_inverse
        authored = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ xf[:3, :3] + xf[3, :3]
        actual = reps[0] @ xf[:3, :3] + xf[3, :3]

        def outside(points, planes):
            return max(0.0, float(np.max(points @ planes[:, :3].T + planes[:, 3]))) * 1000

        a, c = ConvexHull(authored), ConvexHull(actual)
        key = str(prim.GetPath().MakeRelativePath(product.GetPath()))
        result[key] = {
            "authored_vertices": len(a.vertices),
            "cooked_vertices": len(c.vertices),
            "inward_plane_error_mm": outside(authored, c.equations),
            "outward_plane_error_mm": outside(actual, a.equations),
            "authored_volume_m3": a.volume,
            "cooked_volume_m3": c.volume,
        }
    return result
