"""Built-in object assets from simple geometry: a box with slightly rounded edges.

The result is an ordinary object asset (``r2s2r.real2sim.importers.object_asset``): a folder with
``asset.usda`` and ``object.json``, so the rest of the pipeline does not care where an asset comes
from. The collider is the exact box; only the visual mesh is rounded. Size and colour are inputs
(measure the size from RGB with the start-pose registration); mass and friction are whatever the
caller says they are, recorded with their source.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.object_asset import PHYSICS_KEYS, write_record


def box_hull(size) -> np.ndarray:
    """The eight corners of a box centred on its origin."""
    half = np.asarray(size, float) / 2
    return np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * half


def rounded_box(
    size, radius: float, arc: int = 5, flat: int = 6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A box whose edges and corners are rounded with ``radius``: points (N, 3), unit normals
    (N, 3) and quads (M, 4), counter-clockwise seen from outside."""
    half = np.asarray(size, float) / 2
    turn = radius * (1 - np.cos(np.linspace(0, np.pi / 2, arc)))
    grid = [
        np.unique(np.r_[-a + turn, np.linspace(-a + radius, a - radius, flat), a - turn[::-1]])
        for a in half
    ]
    points, normals, quads = [], [], []
    for axis in range(3):
        for sign in (1.0, -1.0):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            if sign < 0:
                u, v = v, u
            base, columns = len(points), len(grid[u])
            for w in grid[v]:
                for t in grid[u]:
                    p = np.zeros(3)
                    p[axis], p[u], p[v] = sign * half[axis], t, w
                    core = np.clip(p, -(half - radius), half - radius)
                    normal = (p - core) / np.linalg.norm(p - core)
                    points.append(core + radius * normal)
                    normals.append(normal)
            for j in range(len(grid[v]) - 1):
                for i in range(columns - 1):
                    a = base + j * columns + i
                    quads.append([a, a + 1, a + columns + 1, a + columns])
    return np.array(points), np.array(normals), np.array(quads)


def author_box(
    out_dir: str,
    name: str,
    size,
    colour,
    physics: dict,
    bevel: float = 0.0015,
    roughness: float = 0.18,
    role: str = "object",
    labels: dict[str, str] | None = None,
    container: dict | None = None,
) -> dict:
    """Write a box asset into ``out_dir``. ``size`` is (x, y, z) in metres, ``colour`` linear RGB,
    ``physics`` holds ``PHYSICS_KEYS`` and ``source`` (for example "prior"). Runs where OpenUSD's
    Python is available (Isaac Sim's Python)."""
    from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    size = [float(v) for v in size]
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    usd = folder / "asset.usda"
    stage = Usd.Stage.CreateNew(str(usd))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Object").GetPrim()
    stage.SetDefaultPrim(root)
    Usd.ModelAPI(root).SetKind(Kind.Tokens.component)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(float(physics["mass_kg"]))
    # Small, light objects between stiff fingers: continuous collision detection and more solver
    # iterations than the default; contacts are reported for the replay's audit.
    physx = {
        "PhysxRigidBodyAPI": {
            "physxRigidBody:enableCCD": (Sdf.ValueTypeNames.Bool, True),
            "physxRigidBody:solverPositionIterationCount": (Sdf.ValueTypeNames.Int, 16),
            "physxRigidBody:solverVelocityIterationCount": (Sdf.ValueTypeNames.Int, 4),
        },
        "PhysxContactReportAPI": {"physxContactReport:threshold": (Sdf.ValueTypeNames.Float, 0.0)},
    }
    for schema, attributes in physx.items():
        root.AddAppliedSchema(schema)
        for attribute, (kind, value) in attributes.items():
            root.CreateAttribute(attribute, kind).Set(value)
    points, normals, quads = rounded_box(size, bevel)
    mesh = UsdGeom.Mesh.Define(stage, "/Object/Visual")
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*n) for n in normals]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * len(quads)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(quads.ravel().tolist()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(0)), Gf.Vec3f(*points.max(0))])
    surface = UsdShade.Material.Define(stage, "/Object/Looks/Surface")
    shader = UsdShade.Shader.Define(stage, "/Object/Looks/Surface/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*[float(c) for c in colour])
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
    surface.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(surface)
    collider = UsdGeom.Cube.Define(stage, "/Object/Collider")
    collider.CreateSizeAttr(1.0)
    collider.AddScaleOp().Set(Gf.Vec3f(*size))
    collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    collider.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
    collider.GetPrim().CreateAttribute(
        "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
    ).Set(0.001)
    collider.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
        0.0
    )
    material = UsdShade.Material.Define(stage, "/Object/Looks/Physics")
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(float(physics["static_friction"]))
    api.CreateDynamicFrictionAttr(float(physics["dynamic_friction"]))
    api.CreateRestitutionAttr(float(physics["restitution"]))
    binding = UsdShade.MaterialBindingAPI.Apply(collider.GetPrim())
    binding.Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.GetRootLayer().Save()
    source = physics.get("source", "prior")
    record = {key: float(physics[key]) for key in PHYSICS_KEYS}
    record["source"] = dict.fromkeys(PHYSICS_KEYS, source)
    record["in_asset"] = {"rigid_body": True, "colliders": 1}
    symmetry = 90.0 if abs(size[0] - size[1]) < 1e-9 else 180.0
    return write_record(
        folder,
        name,
        usd,
        box_hull(size),
        record,
        "builtin:box",
        symmetry,
        [usd],
        role=role,
        labels=labels,
        container=container,
    )
