"""Object assets: one object, one folder, one USD file, one record.

An asset is a USD file whose default prim is the object: metres, z up. It may come from anywhere
(a reconstruction pipeline, a modelling tool, ``r2s2r.real2sim.assembly.primitives``). The record
next to it, ``object.json`` (``r2s2r.object_asset/v0``), holds what world assembly needs without
opening the USD again: the hull points of its geometry in the default prim's frame, its physical
values with where each came from, and the checksum of every layer. An external asset is only
referenced and read, never rewritten: what it lacks (rigid body, colliders, mass, friction) is
added in the world's own layer from the record.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.station_rig import relative, sha256_file

OBJECT_SPEC = "r2s2r.object_asset/v0"
PHYSICS_KEYS = ("mass_kg", "static_friction", "dynamic_friction", "restitution")
ROLES = ("object", "container")
COLLIDER_MODES = ("convexHull", "convexDecomposition")


def support_points(points, directions: int = 1500) -> np.ndarray:
    """The points of a cloud that reach furthest in some direction: enough to reproduce its
    silhouette from any side, and its extent along the axes exactly."""
    points = np.asarray(points, float)
    i = np.arange(directions) + 0.5
    polar, turn = np.arccos(1.0 - 2.0 * i / directions), np.pi * (1.0 + 5.0**0.5) * i
    sphere = np.stack(
        [np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)], 1
    )
    dirs = np.vstack([np.eye(3), -np.eye(3), sphere])
    return points[np.unique(np.argmax(points @ dirs.T, axis=0))]


def _check_container(container: dict) -> dict:
    extent = np.asarray(container["inner_half_extent_m"], float)
    if extent.shape != (2,) or np.any(extent <= 0):
        raise ValueError("container.inner_half_extent_m must be two positive metres")
    return {
        "inner_half_extent_m": [float(extent[0]), float(extent[1])],
        "rim_height_m": float(container["rim_height_m"]),
        "floor_top_m": float(container["floor_top_m"]),
    }


def write_record(
    folder: Path,
    name: str,
    usd: Path,
    hull,
    physics: dict,
    source: str,
    yaw_symmetry_deg: float,
    layers: list[Path],
    *,
    role: str = "object",
    labels: dict[str, str] | None = None,
    collider_mode: str = "convexHull",
    container: dict | None = None,
) -> dict:
    """Write ``object.json`` into ``folder`` and return it. ``physics`` holds ``PHYSICS_KEYS``,
    ``in_asset`` (what the USD itself authors) and ``source`` (where each value comes from)."""
    if role not in ROLES:
        raise ValueError(f"object role must be one of {ROLES}, not {role!r}")
    if collider_mode not in COLLIDER_MODES:
        raise ValueError(f"collider_mode must be one of {COLLIDER_MODES}, not {collider_mode!r}")
    hull = np.asarray(hull, float)
    record = {
        "spec": OBJECT_SPEC,
        "name": name,
        "source": source,
        "usd": relative(usd, folder),
        "layers": {relative(layer, folder): sha256_file(layer) for layer in layers},
        "extent_m": [hull.min(axis=0).tolist(), hull.max(axis=0).tolist()],
        "hull_m": hull.round(7).tolist(),
        "yaw_symmetry_deg": float(yaw_symmetry_deg),
        "physics": physics,
    }
    if role != "object":
        record["role"] = role
    if labels:
        record["labels"] = {k: str(v) for k, v in labels.items() if v}
    if collider_mode != "convexHull":
        record["collider_mode"] = collider_mode
    if container is not None:
        record["container"] = _check_container(container)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "object.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def load(folder: str | Path) -> dict:
    """The record of an asset folder; refuses a USD that changed since the record was written."""
    folder = Path(folder)
    record = json.loads((folder / "object.json").read_text(encoding="utf-8"))
    if record.get("spec") != OBJECT_SPEC:
        raise ValueError(f"{folder}/object.json: expected spec {OBJECT_SPEC}")
    for layer, digest in record["layers"].items():
        if sha256_file(folder / layer) != digest:
            raise ValueError(
                f"{folder / layer} changed since its record was written: import it again"
            )
    return record


def geometry(root) -> tuple[list, list]:
    """Return the object's shapes and the enabled colliders the simulator can use."""
    from pxr import Usd, UsdGeom, UsdPhysics

    shapes = [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Gprim)]
    if not shapes:
        raise ValueError(f"No geometry under the object root {root.GetPath()}")
    authored = [p for p in shapes if p.HasAPI(UsdPhysics.CollisionAPI)]
    active = [p for p in authored if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
    if authored and not active:
        raise ValueError(f"All colliders under {root.GetPath()} are disabled")
    return shapes, active


def physics_material(shapes):
    """Resolve the effective contact material, including inherited and external bindings."""
    from pxr import UsdPhysics, UsdShade

    # The object record and friction variants describe one material. Do not
    # choose an unrelated material by traversal order or override a partial binding.
    materials = set()
    for shape in shapes:
        bound, binding = UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial("physics")
        if binding and not bound:
            raise ValueError(f"Unresolved material binding at {binding.GetPath()}")
        prim = bound.GetPrim() if bound else None
        materials.add(prim if prim and prim.HasAPI(UsdPhysics.MaterialAPI) else None)
    if len(materials) > 1:
        raise ValueError("Object colliders must share one physics material")
    return next(iter(materials), None)


def inspect_usd(
    usd: str,
    out_dir: str,
    name: str,
    priors: dict | None = None,
    yaw_symmetry_deg: float = 360.0,
    role: str = "object",
    labels: dict[str, str] | None = None,
    collider_mode: str = "convexHull",
    container: dict | None = None,
) -> dict:
    """Read an external single-object USD and write its record into ``out_dir``. The USD is not
    changed. Physical values the USD authors are taken from it; the others come from ``priors``
    (``PHYSICS_KEYS``, with ``source`` saying where they come from) and are marked so. Runs where
    OpenUSD's Python is available (Isaac Sim's Python)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd))
    if stage is None:
        raise ValueError(f"{usd}: not a USD file that can be opened")
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise ValueError(f"{usd}: the up axis must be Z")
    if abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) > 1e-9:
        raise ValueError(f"{usd}: the unit must be metres (metersPerUnit = 1)")
    root = stage.GetDefaultPrim()
    if not root:
        raise ValueError(f"{usd}: no default prim; the default prim is the object")
    transforms = UsdGeom.XformCache()
    from_world = np.linalg.inv(np.array(transforms.GetLocalToWorldTransform(root)))
    prims, colliders = geometry(root)
    clouds = []
    for prim in colliders or prims:  # the colliders define the shape when the asset has any
        if prim.IsA(UsdGeom.Mesh):
            local = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
        else:  # a cube, sphere, cylinder ...: the corners of its own extent, whatever its purpose
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(
                UsdGeom.Boundable(prim), Usd.TimeCode.Default()
            )
            if not extent:
                raise ValueError(f"{usd}: cannot tell the extent of {prim.GetPath()}")
            lo, hi = np.array(extent[0], float), np.array(extent[1], float)
            local = np.array(
                [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
            )
        to_root = np.array(transforms.GetLocalToWorldTransform(prim)) @ from_world  # row vectors
        clouds.append((np.c_[local, np.ones(len(local))] @ to_root)[:, :3])
    priors = dict(priors or {})
    physics = {
        "source": {},
        "in_asset": {
            "rigid_body": root.HasAPI(UsdPhysics.RigidBodyAPI),
            "colliders": len(colliders),
        },
    }
    authored = {}
    mass = UsdPhysics.MassAPI(root).GetMassAttr().Get() if root.HasAPI(UsdPhysics.MassAPI) else None
    if mass:
        authored["mass_kg"] = float(mass)
    material = physics_material(colliders or prims)
    if material is not None:
        api = UsdPhysics.MaterialAPI(material)
        for key, attribute in (
            ("static_friction", api.GetStaticFrictionAttr()),
            ("dynamic_friction", api.GetDynamicFrictionAttr()),
            ("restitution", api.GetRestitutionAttr()),
        ):
            if attribute.Get() is not None:
                authored[key] = float(attribute.Get())
    for key in PHYSICS_KEYS:
        if key in authored:
            physics[key], physics["source"][key] = authored[key], "asset"
        elif key in priors:
            physics[key], physics["source"][key] = float(priors[key]), priors.get("source", "prior")
        else:
            raise ValueError(f"{usd} does not author {key}: give it as a prior")
    layers = [Path(layer.realPath) for layer in stage.GetUsedLayers() if layer.realPath]
    hull = support_points(np.vstack(clouds))
    return write_record(
        Path(out_dir),
        name,
        Path(usd),
        hull,
        physics,
        "external",
        yaw_symmetry_deg,
        layers,
        role=role,
        labels=labels,
        collider_mode=collider_mode,
        container=container,
    )
