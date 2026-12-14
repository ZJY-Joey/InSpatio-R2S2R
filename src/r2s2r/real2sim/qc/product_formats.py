"""Read the three delivered model formats in metres and compare geometry and mass properties."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from r2s2r.real2sim.assembly.product_bundle import dependencies, glb_chunks, glb_colours, usd_entry
from r2s2r.real2sim.assembly.product_collision import hull
from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.importers.surface_mesh import metric_root, triangles
from r2s2r.real2sim.qc.contact_surface import _reference, compare_hits


def _usd(folder, visual_path, colour_path):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    from scipy.spatial.transform import Rotation

    stage = Usd.Stage.Open(str(usd_entry(folder)))
    root = metric_root(stage)
    if (
        not root.HasAPI(UsdPhysics.MassAPI)
        or UsdPhysics.GetStageKilogramsPerUnit(stage) != 1
        or stage.GetCompositionErrors()
    ):
        raise ValueError("expected a composed metric product with explicit mass")
    cache = UsdGeom.XformCache()
    render, contacts, albedos = [], [], set()
    physical_materials = set()
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        image = UsdGeom.Imageable(prim)
        is_visual = image.ComputeVisibility() != "invisible" and image.ComputePurpose() in (
            "default",
            "render",
        )
        is_contact = (
            prim.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        )
        if not (is_visual or is_contact):
            continue
        if prim.IsA(UsdGeom.Cube):
            import trimesh

            box = trimesh.creation.box(extents=np.repeat(UsdGeom.Cube(prim).GetSizeAttr().Get(), 3))
            xf = np.asarray(cache.GetLocalToWorldTransform(prim)) @ np.linalg.inv(
                np.asarray(cache.GetLocalToWorldTransform(root))
            )
            v, f = box.vertices @ xf[:3, :3] + xf[3, :3], box.faces
        else:
            v, f, _ = triangles(prim, root, cache)
        if is_visual:
            render.append((v, f))
        if str(prim.GetPath()) == visual_path:
            binding = UsdShade.MaterialBindingAPI(prim)
            nodes = [prim, *(s.GetPrim() for s in binding.GetMaterialBindSubsets())]
            for node in nodes:
                mat = UsdShade.MaterialBindingAPI(node).ComputeBoundMaterial()[0]
                if mat:
                    sh = mat.ComputeSurfaceSource()[0]
                    conn = sh.GetInput("diffuseColor").GetConnectedSource() if sh else None
                    attr = UsdShade.Shader(conn[0].GetPrim()).GetInput("file") if conn else None
                    albedos.add(Path(attr.Get().resolvedPath).resolve() if attr else None)
        if is_contact:
            mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
            if not mat or not mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
                raise ValueError("each contact requires an identified USD physics material")
            api = UsdPhysics.MaterialAPI(mat.GetPrim())
            physical_materials.add(
                tuple(
                    float(a.Get())
                    for a in (
                        api.GetStaticFrictionAttr(),
                        api.GetDynamicFrictionAttr(),
                        api.GetRestitutionAttr(),
                    )
                )
            )
            if (
                prim.IsA(UsdGeom.Mesh)
                and UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "convexHull"
            ):
                raise ValueError("expected explicit convex contact meshes")
            v, f, _ = hull(v)
            contacts.append((v, f))
    mass = UsdPhysics.MassAPI(root)
    q = mass.GetPrincipalAxesAttr().Get()
    rot = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
    props = (
        float(mass.GetMassAttr().Get()),
        np.asarray(mass.GetCenterOfMassAttr().Get()),
        rot @ np.diag(mass.GetDiagonalInertiaAttr().Get()) @ rot.T,
    )
    return render, contacts, props, albedos == {colour_path}, sorted(physical_materials)


def _mjcf(folder, colour_path):
    import mujoco
    import trimesh
    from scipy.spatial.transform import Rotation

    path = folder / "model.xml"
    model = mujoco.MjModel.from_xml_path(str(path))
    if model.nbody != 2 or model.njnt != 1 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("expected a single free MJCF product")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body_rot = data.xmat[1].reshape(3, 3)
    render, collision, textures, settings = [], [], set(), set()
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != 1:
            raise ValueError("external body in standalone MJCF")
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            box = trimesh.creation.box(extents=model.geom_size[g] * 2)
            pts, faces = box.vertices, box.faces
        elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            idx = model.geom_dataid[g]
            start = model.mesh_vertadr[idx]
            pts = model.mesh_vert[start : start + model.mesh_vertnum[idx]]
            start = model.mesh_faceadr[idx]
            faces = model.mesh_face[start : start + model.mesh_facenum[idx]]
        else:
            raise ValueError("supported standalone MJCF geoms are convex meshes and boxes")
        points = (
            pts @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] - data.xpos[1]
        ) @ body_rot
        if model.geom_contype[g] or model.geom_conaffinity[g]:
            settings.add(
                (
                    *model.geom_friction[g],
                    *model.geom_solref[g],
                    *model.geom_solimp[g],
                    model.geom_margin[g],
                    model.geom_gap[g],
                )
            )
            v, f, _ = hull(points)
            collision.append((v, f))
        mat = model.geom_matid[g]
        alpha = model.mat_rgba[mat, 3] if mat >= 0 else model.geom_rgba[g, 3]
        if alpha > 0:
            render.append((points, faces))
            if mat >= 0:
                role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
                tex = model.mat_texid[mat, role]
                if tex >= 0:
                    textures.add(model.texture(int(tex)).name)
    doc = ET.parse(path).getroot()
    spec = mujoco.MjSpec.from_file(str(path))
    bound = {
        (folder / spec.texturedir / node.get("file")).resolve()
        for node in doc.findall("asset/texture[@file]")
        if node.get("name", Path(node.get("file")).stem) in textures
    }
    rot = Rotation.from_quat(np.roll(model.body_iquat[1], -1)).as_matrix()
    return (
        render,
        collision,
        (
            float(model.body_mass[1]),
            model.body_ipos[1],
            rot @ np.diag(model.body_inertia[1]) @ rot.T,
        ),
        bound == {colour_path},
        sorted(settings),
    )


def _grid(meshes, lo, hi):
    grids = {}
    for axis in range(3):
        for size in (48, 96):
            for side, depth in zip(
                ("low", "high"), _reference(meshes, axis, lo, hi, size), strict=True
            ):
                grids[f"{axis}_{size}_{side}"] = depth
    return grids


def _liquid(scene, config):
    import trimesh

    nodes = config.get("shell_node"), config.get("liquid_node")
    if (
        not all(nodes)
        or nodes[0] == nodes[1]
        or any(n not in scene.graph.nodes_geometry for n in nodes)
    ):
        return {"status": "UNVERIFIED", "reason": "identify separate shell and liquid mesh nodes"}
    meshes = []
    for n in nodes:
        transform, name = scene.graph[n]
        m = scene.geometry[name].copy()
        m.apply_transform(transform)
        m.merge_vertices(merge_tex=True, merge_norm=True)
        meshes.append(m)
    shell, liquid = meshes
    target = float(config["target_ml"])
    if not np.isfinite(target) or target <= 0:
        raise ValueError("a declared positive nominal or measured fill volume is required")
    # Test each liquid patch at its centroid and all three vertices, including interface seams.
    from scipy.spatial import cKDTree

    surface = shell.triangles
    centers = surface.mean(axis=1)
    tree = cKDTree(centers)
    radius = np.linalg.norm(surface - centers[:, None], axis=2).max()

    def on_shell(point):
        near = tree.query_ball_point(point, radius + 1e-6)
        if not near:
            return False
        candidates = surface[near]
        closest = trimesh.triangles.closest_point(
            candidates, np.broadcast_to(point, (len(near), 3))
        )
        return bool(np.linalg.norm(closest - point, axis=1).min() <= 1e-6)

    coincident = [
        on_shell(t.mean(axis=0)) and all(on_shell(v) for v in t) for t in liquid.triangles
    ]
    volume = float(liquid.volume * 1e6)
    passed = (
        shell.is_watertight
        and liquid.is_volume
        and abs(volume - target) <= 0.05
        and not any(coincident)
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "target_ml": target,
        "mesh_volume_ml": volume,
        "shell_watertight": bool(shell.is_watertight),
        "liquid_is_volume": bool(liquid.is_volume),
        "coincident_area_mm2": float(liquid.area_faces[coincident].sum() * 1e6),
    }


def inspect(folder: Path, item: dict) -> dict:
    """Inspect actual deliveries. The reference for metric tolerances may itself be a prior."""
    import trimesh

    files = dependencies(folder)
    colour = (folder / item["texture"]).resolve(strict=True)
    usd, authored, up, usd_colour, usettings = _usd(folder, item["mesh"], colour)
    mj, cooked, mp, mj_colour, msettings = _mjcf(folder, colour)
    glb_path = folder / "model.glb"
    scene = trimesh.load_scene(glb_path, process=False)
    mesh = scene.to_geometry()
    glb = [(mesh.vertices[:, [0, 2, 1]] * [1, -1, 1], mesh.faces)]
    groups = {"usd": usd, "mjcf": mj, "glb": glb, "usd_contacts": authored, "mjcf_contacts": cooked}
    points = {k: np.vstack([v for v, _ in m]) for k, m in groups.items()}
    all_points = np.vstack(list(points.values()))
    lo, hi = all_points.min(axis=0), all_points.max(axis=0)
    grids = {k: _grid(m, lo, hi) for k, m in groups.items()}
    pairs = {}
    for a, b in (
        ("usd", "usd_contacts"),
        ("mjcf", "mjcf_contacts"),
        ("glb", "mjcf_contacts"),
        ("usd", "glb"),
        ("usd", "mjcf"),
    ):
        packed = {"visual_" + k: v for k, v in grids[a].items()}
        packed.update({"physx_" + k: v for k, v in grids[b].items()})
        pairs[a + "_to_" + b] = compare_hits(packed, lo, hi)
    dimensions = {k: np.ptp(points[k], axis=0).tolist() for k in ("usd", "mjcf", "glb")}
    target = item["dimensions_m"]
    checks = {
        "grip_gauge_origin": all(
            abs(points[k][:, 2].min()) <= 0.00025
            and np.max(np.abs((points[k][:, :2].min(0) + points[k][:, :2].max(0)) * 0.5)) <= 0.00025
            for k in ("usd", "mjcf", "glb")
        ),
        "dimensions": all(
            np.max(np.abs(np.asarray(v) - target)) <= 0.00025 for v in dimensions.values()
        ),
        "mass": abs(up[0] - mp[0]) <= 0.00005 and abs(mp[0] - item["mass_kg"]) <= 0.00005,
        "centre_of_mass": bool(np.allclose(up[1], mp[1], atol=1e-5, rtol=0)),
        "inertia_tensor": bool(np.allclose(up[2], mp[2], atol=1e-9, rtol=0.001)),
        "convex_count": 1 <= len(authored) == len(cooked) <= item["max_parts"],
        "base_colour": usd_colour
        and mj_colour
        and {sha256_file(colour)} == set(glb_colours(*glb_chunks(glb_path)).values()),
        "geometry": all(p["passed"] for pair in pairs.values() for p in pair.values()),
    }
    optics = item["optics"]
    liquid = (
        _liquid(scene, optics)
        if optics["scope"] == "liquid_volume"
        else {"status": "NOT_REQUESTED"}
    )
    visible = hashlib.sha256()
    for vertices, faces in usd:
        visible.update(np.asarray(vertices, dtype="<f8").tobytes())
        visible.update(np.asarray(faces, dtype="<i8").tobytes())
    return {
        "checks": {k: bool(v) for k, v in checks.items()},
        "dimensions_m": dimensions,
        "usd_visual_sha256": visible.hexdigest(),
        "usd_contact_materials": usettings,
        "mjcf_contact_parameters": msettings,
        "usd_mass_kg": up[0],
        "mjcf_mass_kg": mp[0],
        "usd_com_m": up[1].tolist(),
        "mjcf_com_m": mp[1].tolist(),
        "usd_inertia_kg_m2": up[2].tolist(),
        "mjcf_inertia_kg_m2": mp[2].tolist(),
        "convex_counts": [len(authored), len(cooked)],
        "fit": pairs,
        "liquid": liquid,
        "files": {p.relative_to(folder).as_posix(): sha256_file(p) for p in files},
    }
