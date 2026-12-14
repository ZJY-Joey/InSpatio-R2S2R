"""Compare the exported visual surface with the first contact returned by native PhysX."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.importers.surface_mesh import metric_root, pixel_samples, triangles
from r2s2r.real2sim.qc.contact_projection import check_view

# The four interleaved phases of a 96-square grid are quarter-cell shifts of a 48-square grid.
PHASES = {
    "center": (48, 0, 0),
    "--": (96, 0, 0),
    "-+": (96, 0, 1),
    "+-": (96, 1, 0),
    "++": (96, 1, 1),
}
LIMITS = {"p95_mm": 2.0, "max_mm": 5.0, "one_sided_pct": 2.0}


def _reference(meshes, axis, lo, hi, size):
    other = [i for i in range(3) if i != axis]
    low = np.full((size, size), np.inf)
    high = np.full_like(low, -np.inf)
    for points, faces in meshes:
        xy = (points[:, other] - lo[other]) / (hi - lo)[other] * size - 0.5
        for i, y, x, weights in pixel_samples(xy[faces], size, size):
            depth = weights @ points[faces[i], axis]
            low[y, x] = np.minimum(low[y, x], depth)
            high[y, x] = np.maximum(high[y, x], depth)
    return low, high


def compare_hits(grids, lo, hi):
    """Score signed first-hit depths (metres), keeping misses in the union of both surfaces."""
    phases = {}
    for name, (size, ox, oy) in PHASES.items():
        step = 1 if size == 48 else 2
        errors, one, either, worst = [], 0, 0, None
        for axis in range(3):
            other = [i for i in range(3) if i != axis]
            for side in ("low", "high"):
                key = f"{axis}_{size}_{side}"
                reference = grids["visual_" + key][oy::step, ox::step]
                native = grids["physx_" + key][oy::step, ox::step]
                rv, nv = np.isfinite(reference), np.isfinite(native)
                common = rv & nv
                one += int(np.count_nonzero(rv ^ nv))
                either += int(np.count_nonzero(rv | nv))
                error = (native[common] - reference[common]) * (1000 if side == "high" else -1000)
                errors.extend(abs(error))
                if len(error):
                    index = int(np.abs(error).argmax())
                    if worst is None or abs(error[index]) > abs(worst["outward_mm"]):
                        y, x = np.argwhere(common)[index]
                        xyz = np.zeros(3)
                        xyz[axis] = reference[y, x]
                        grid_xy = (np.array([x * step + ox, y * step + oy]) + 0.5) / size
                        xyz[other] = lo[other] + grid_xy * (hi - lo)[other]
                        worst = {
                            "axis": "xyz"[axis],
                            "side": side,
                            "visual_hit_m": xyz.tolist(),
                            "outward_mm": float(error[index]),
                        }
        values = {
            "p95_mm": float(np.percentile(errors, 95)) if errors else None,
            "max_mm": float(max(errors)) if errors else None,
            "one_sided_pct": 100 * one / either if either else None,
        }
        phases[name] = {
            **values,
            "common_hits": len(errors),
            "one_sided_hits": one,
            "union_hits": either,
            "worst": worst,
            "passed": all(v is not None and v <= LIMITS[k] for k, v in values.items()),
        }
    return phases


def _surfaces(stage):
    from pxr import Usd, UsdGeom, UsdPhysics

    root = metric_root(stage)
    cache = UsdGeom.XformCache()
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    bodies = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if bodies != [root] or not UsdPhysics.RigidBodyAPI(root).GetRigidBodyEnabledAttr().Get():
        raise ValueError("expected exactly one enabled rigid body at the default prim")
    meshes, bounds, colliders = [], [], []
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide", "proxy"])
    for p in prims:
        if (
            p.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
        ):
            colliders.append(str(p.GetPath()))
            box = (
                bbox.ComputeRelativeBound(p, root).ComputeAlignedRange()
                if p != root
                else bbox.ComputeUntransformedBound(root).ComputeAlignedRange()
            )
            if not box.IsEmpty():
                bounds.extend([list(box.GetMin()), list(box.GetMax())])
        if p.IsA(UsdGeom.Gprim):
            image = UsdGeom.Imageable(p)
            if image.ComputeVisibility() == "invisible" or image.ComputePurpose() not in (
                "render",
                "default",
            ):
                continue
            if not p.IsA(UsdGeom.Mesh):
                raise ValueError(f"provide a polygonal appearance mesh for {p.GetPath()}")
            verts, faces, _ = triangles(p, root, cache)
            meshes.append((verts, faces))
            bounds.extend([verts.min(0), verts.max(0)])
    if not meshes or not colliders:
        raise ValueError("the product needs a visible mesh and collision geometry")
    lo, hi = np.min(bounds, axis=0), np.max(bounds, axis=0)
    if not np.isfinite([lo, hi]).all() or min(hi - lo) <= 0:
        raise ValueError("invalid product bounds")
    return meshes, colliders, lo, hi


def review(usd: str, heldout: str | None = None, inspect_cooking: bool = False) -> dict:
    """Open an isolated, gravity-free query scene; return measured errors and save raw rays."""
    import omni.physx
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import RigidPrim
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    source = Path(usd).resolve(strict=True)
    stage = Usd.Stage.Open(str(source))
    meshes, colliders, lo, hi = _surfaces(stage)
    context = omni.usd.get_context()
    context.new_stage()
    query_stage = context.get_stage()
    UsdGeom.SetStageMetersPerUnit(query_stage, 1)
    UsdGeom.SetStageUpAxis(query_stage, "Z")
    UsdPhysics.SetStageKilogramsPerUnit(query_stage, 1)
    product = UsdGeom.Xform.Define(query_stage, "/World/Product")
    product.GetPrim().GetReferences().AddReference(str(source))
    product.MakeMatrixXform().Set(Gf.Matrix4d(1))
    world = World(stage_units_in_meters=1.0, physics_dt=1 / 240, backend="numpy", device="cpu")
    try:
        world.get_physics_context().set_gravity(0.0)
        view = world.scene.add(RigidPrim("/World/Product", reset_xform_properties=False))
        world.reset()
        world.step(render=False)
        pos, quat = view.get_world_poses()
        if not np.allclose(pos[0], 0, atol=1e-6) or abs(quat[0, 0]) < 1 - 1e-6:
            raise ValueError("query product moved from the reference frame")
        count = int(view._physics_view.max_shapes)
        query = omni.physx.get_physx_scene_query_interface()
        grids = {}
        for axis in range(3):
            u, v = [i for i in range(3) if i != axis]
            for size in (48, 96):
                visual = _reference(meshes, axis, lo, hi, size)
                centers = lo + (np.arange(size)[:, None] + 0.5) / size * (hi - lo)
                for side, depth in zip(("low", "high"), visual, strict=True):
                    sign = 1 if side == "low" else -1
                    origin = np.zeros(3)
                    origin[axis] = lo[axis] - 0.014 if sign == 1 else hi[axis] + 0.014
                    direction = tuple(float(i == axis) * sign for i in range(3))
                    distance = float(hi[axis] - lo[axis] + 0.028)
                    hits = np.full((size, size), np.nan)
                    for y, vertical in enumerate(centers[:, v]):
                        origin[v] = vertical
                        for x, horizontal in enumerate(centers[:, u]):
                            origin[u] = horizontal
                            hit = query.raycast_closest(tuple(origin.tolist()), direction, distance)
                            if hit["hit"]:
                                path = hit["collision"]
                                if path != "/World/Product" and not path.startswith(
                                    "/World/Product/"
                                ):
                                    raise ValueError(
                                        f"unexpected collider in isolated scene: {path}"
                                    )
                                hits[y, x] = hit["position"][axis]
                    key = f"{axis}_{size}_{side}"
                    grids["visual_" + key] = depth
                    grids["physx_" + key] = hits
        phases = compare_hits(grids, lo, hi)
        raw = Path("contact-rays.npz")
        np.savez_compressed(raw, lo_m=lo, hi_m=hi, **grids)
        cooking = None
        if inspect_cooking:
            from r2s2r.real2sim.qc.cooked_hulls import inspect

            cooking = inspect(query_stage, product.GetPrim())
        passed = 0 < count <= 20 and all(p["passed"] for p in phases.values())
        return {
            "profile": "native_contact_surface/v1",
            "status": "PASS" if passed else "FAIL",
            "asset_rework_required": not passed,
            "usd_sha256": sha256_file(source),
            "authored_colliders": colliders,
            "physx_shapes": count,
            "max_shapes": 20,
            "rays": 69120,
            "limits": LIMITS,
            "phases": phases,
            "cooking": cooking,
            "heldout": check_view(query, Path(heldout), lo, hi) if heldout else None,
            "raw": raw.name,
            "raw_sha256": sha256_file(raw),
        }
    finally:
        world.stop()
