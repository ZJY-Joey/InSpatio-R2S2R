"""Export a verified public rigid object as standalone and archived MuJoCo XML.

Inputs stay in the USD root frame. The MJCF uses independent visual meshes and
authored convex hulls, with the source mass properties specified explicitly.
It preserves base colour and constant opacity, without running MDL shaders.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from r2s2r.real2sim.importers.object_packages import OBJECT_ID
from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.importers.surface_mesh import metric_root, triangles


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _vector(values):
    _check(np.isfinite(values).all(), "non-finite MJCF data")
    return " ".join(format(float(x), ".12g") for x in values)


def _rotation(quat):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.roll(quat, -1)).as_matrix()


def _inertia(quat, diagonal):
    axes = _rotation(quat)
    return axes @ np.diag(diagonal) @ axes.T


def _mass_properties(root, expected_mass):
    from pxr import UsdPhysics

    _check(
        root.HasAPI(UsdPhysics.RigidBodyAPI) and root.HasAPI(UsdPhysics.MassAPI),
        "expected an explicitly massed rigid body",
    )
    props = UsdPhysics.MassAPI(root)
    mass = props.GetMassAttr().Get()
    center = np.asarray(props.GetCenterOfMassAttr().Get(), dtype=float)
    diagonal = np.asarray(props.GetDiagonalInertiaAttr().Get(), dtype=float)
    orientation = props.GetPrincipalAxesAttr().Get()
    quat = np.asarray([orientation.GetReal(), *orientation.GetImaginary()])
    _check(
        mass > 0
        and abs(mass - expected_mass) < 1e-7
        and np.all(diagonal > 0)
        and np.linalg.norm(quat) > 0,
        "invalid mass or principal inertia",
    )
    return mass, center, diagonal, quat / np.linalg.norm(quat)


def _visual_parts(prim, mesh):
    """Split complete, disjoint face partitions into one OBJ per material."""
    from pxr import UsdGeom, UsdShade

    subsets = UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()
    if not subsets:
        yield prim, mesh
        return
    vertices, faces, corners = mesh
    ends = np.cumsum(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get())
    owners = np.searchsorted(ends, corners[:, 0], side="right")
    groups = [np.asarray(sub.GetIndicesAttr().Get(), dtype=int) for sub in subsets]
    _check(
        np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(ends))),
        "expected a complete, non-overlapping material partition",
    )
    for subset, group in zip(subsets, groups, strict=True):
        ids = np.isin(owners, group)
        used, indices = np.unique(faces[ids], return_inverse=True)
        yield subset.GetPrim(), (vertices[used], indices.reshape(-1, 3), corners[ids])


def _appearance(prim):
    """Read diffuse colour, constant opacity and an optional base-colour texture."""
    from pxr import UsdShade

    binding = UsdShade.MaterialBindingAPI(prim)
    material = binding.ComputeBoundMaterial()[0]
    _check(material, f"missing material at {prim.GetPath()}")
    shader = material.ComputeSurfaceSource()[0]
    if shader and shader.GetIdAttr().Get() == "UsdPreviewSurface":
        diffuse = shader.GetInput("diffuseColor")
        _check(diffuse, "missing diffuse colour")
        opacity = shader.GetInput("opacity")
        _check(not opacity or not opacity.GetConnectedSource(), "textured opacity is unsupported")
        alpha = opacity.Get() if opacity else 1.0
        source = diffuse.GetConnectedSource()
        if not source:
            return [*diffuse.Get(), alpha], None
        sampler = UsdShade.Shader(source[0].GetPrim())
        _check(
            sampler and sampler.GetIdAttr().Get() == "UsdUVTexture",
            "expected a direct diffuse texture",
        )
        return [1, 1, 1, alpha], sampler.GetInput("file").Get()
    # Some packages expose a glTF material through MDL alone. Read the data
    # fields directly so no renderer or external shader library is required.
    shader = material.ComputeSurfaceSource("mdl")[0]
    _check(
        shader and shader.GetSourceAssetSubIdentifier("mdl") == "gltf_material",
        f"unsupported material at {prim.GetPath()}",
    )
    rgba = [*shader.GetInput("base_color_factor").Get(), shader.GetInput("base_alpha").Get()]
    texture = shader.GetInput("base_color_texture")
    if not texture or not texture.GetConnectedSource():
        return rgba, None
    sampler = UsdShade.Shader(texture.GetConnectedSource()[0].GetPrim())
    _check(
        sampler
        and sampler.GetSourceAssetSubIdentifier("mdl") == "gltf_texture_lookup"
        and tuple(sampler.GetInput("offset").Get()) == (0, 0)
        and tuple(sampler.GetInput("scale").Get()) == (1, 1)
        and sampler.GetInput("rotation").Get() == 0
        and sampler.GetInput("tex_coord_index").Get() == 0,
        "unsupported glTF texture transform",
    )
    return rgba, sampler.GetInput("texture").Get()


def _obj(prim, vertices, faces, corners, textured):
    from pxr import UsdGeom

    lines = ["v " + _vector(point) for point in vertices]
    if textured:
        _check(prim.IsA(UsdGeom.Mesh), "textured per-face material partitions are unsupported")
        texcoords = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        _check(
            texcoords and texcoords.GetInterpolation() in ("vertex", "faceVarying"),
            "expected vertex or per-corner UVs",
        )
        uv = np.asarray(texcoords.ComputeFlattened())
        indices = faces if texcoords.GetInterpolation() == "vertex" else corners
        _check(
            uv.ndim == 2 and uv.shape[1] == 2 and indices.max() < len(uv), "missing UV coordinates"
        )
        lines.extend("vt " + _vector(coord) for coord in uv)
        for face, tex in zip(faces + 1, indices + 1, strict=True):
            lines.append("f " + " ".join(f"{i}/{j}" for i, j in zip(face, tex, strict=True)))
    else:
        lines.extend("f " + " ".join(map(str, face)) for face in faces + 1)
    return ("\n".join(lines) + "\n").encode()


def _visual(folder, prim, name, mesh, assets, body, textures, files):
    rgba, image = _appearance(prim)
    _check(all(0 <= v <= 1 for v in rgba), "invalid material colour or opacity")
    material = ET.SubElement(assets, "material", name="M" + name, rgba=_vector(rgba))
    if image is not None:
        path = Path(image.resolvedPath).resolve()
        _check(
            path.is_file()
            and path.is_relative_to((folder / "textures").resolve())
            and path.suffix.lower() == ".png",
            "only packaged PNG textures are supported",
        )
        if path not in textures:
            key = f"T{len(textures)}"
            textures[path] = key
            rel = f"meshes/{key}.png"
            files[rel] = path.read_bytes()
            ET.SubElement(assets, "texture", name=key, type="2d", file=rel)
        material.set("texture", textures[path])
    rel = f"meshes/{name}.obj"
    files[rel] = _obj(prim, *mesh, image is not None)
    ET.SubElement(assets, "mesh", name=name, file=rel, inertia="shell", maxhullvert="64")
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="mesh",
        mesh=name,
        material="M" + name,
        contype="0",
        conaffinity="0",
        group="1",
    )


def _collision_mesh(prim, root, cache):
    from pxr import UsdGeom

    if prim.IsA(UsdGeom.Cube):
        import trimesh

        box = trimesh.creation.box(extents=np.repeat(UsdGeom.Cube(prim).GetSizeAttr().Get(), 3))
        transform = np.asarray(cache.GetLocalToWorldTransform(prim)) @ np.linalg.inv(
            np.asarray(cache.GetLocalToWorldTransform(root))
        )
        return box.vertices @ transform[:3, :3] + transform[3, :3], box.faces
    _check(
        prim.IsA(UsdGeom.Mesh) and prim.GetAttribute("physics:approximation").Get() == "convexHull",
        "only boxes and explicit convex collision meshes are supported",
    )
    return triangles(prim, root, cache)[:2]


def _collision(name, mesh, friction, assets, body):
    vertices, faces = mesh
    ET.SubElement(
        assets,
        "mesh",
        name=name,
        vertex=_vector(vertices.ravel()),
        face=" ".join(map(str, faces.ravel())),
        inertia="convex",
    )
    # Sliding friction is from the object. Other coefficients, contact margin
    # and soft contact settings follow the existing MuJoCo retail example.
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="mesh",
        mesh=name,
        group="3",
        rgba="0 0 0 0",
        priority="1",
        friction=f"{friction:.9g} .00010 .00025",
        solref=".0045 1",
        condim="6",
        margin=".0003",
    )


def _bounds(points):
    return np.array([points.min(axis=0), points.max(axis=0)])


def _verify(model, properties, references):
    mass, center, diagonal, quat = properties
    body = model.body("Product")
    _check(
        model.njnt == 1 and model.nq == 7 and abs(body.mass[0] - mass) < 1e-8,
        "expected a free body with matching mass",
    )
    center_error = float(np.max(np.abs(center - body.ipos)))
    tensor_error = float(
        np.max(np.abs(_inertia(quat, diagonal) - _inertia(body.iquat, body.inertia)))
    )
    _check(center_error < 1e-7 and tensor_error < 1e-8, "inertia or center of mass changed")
    bounds = {}
    for group, meshes in references.items():
        _check(np.count_nonzero(model.geom_group == group) == len(meshes), "geometry count changed")
        errors = []
        points = []
        for name, expected in meshes.items():
            geom = model.geom(name)
            mid = int(geom.dataid[0])
            start = model.mesh_vertadr[mid]
            cloud = model.mesh_vert[start : start + model.mesh_vertnum[mid]]
            actual = cloud @ _rotation(geom.quat).T + geom.pos
            errors.append(float(np.max(np.abs(expected - _bounds(actual)))))
            points.append(actual)
        _check(max(errors) < 2e-6, f"mesh bounds changed in geometry group {group}")
        lo, hi = _bounds(np.concatenate(points))
        bounds[str(group)] = {
            "count": len(meshes),
            "max_bound_delta_m": max(errors),
            "size_mm": ((hi - lo) * 1000).tolist(),
        }
    return {"com_error_m": center_error, "inertia_error_kg_m2": tensor_error, "bounds": bounds}


def export_object(folder: Path, row: dict, output: Path) -> dict:
    """Compile and check one verified catalog entry in a new output subdirectory.

    Args:
        folder: Directory containing the verified model.usdc and its textures.
        row: Full public catalog row for this object.
        output: Existing staging directory owned by the caller.

    Returns:
        Metadata including mass, geometry counts and round-trip errors.
    """
    key = folder.name
    _check(OBJECT_ID.fullmatch(key) and key == row["object_id"], "object ID mismatch")
    _check(
        not any(
            row.get(k)
            for k in ("optical_review_required", "needs_contact_priors", "contact_binding_conflict")
        ),
        f"{key} requires separate optics or contact review",
    )
    friction = row["dynamic_friction"]
    _check(
        friction is not None and math.isfinite(friction) and friction >= 0,
        f"{key} requires a valid dynamic friction coefficient",
    )
    source = folder / "model.usdc"
    _check(sha256_file(source) == row["entry_sha256"], "USDC digest mismatch")
    import mujoco
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(source))
    root = metric_root(stage)
    _check(
        not stage.GetCompositionErrors() and UsdPhysics.GetStageKilogramsPerUnit(stage) == 1,
        "expected a composed USD with mass in kilograms",
    )
    properties = _mass_properties(root, row["mass_kg"])
    mass, center, diagonal, quat = properties
    mj = ET.Element("mujoco", model=key)
    ET.SubElement(mj, "compiler", angle="radian", inertiafromgeom="false")
    assets = ET.SubElement(mj, "asset")
    body = ET.SubElement(ET.SubElement(mj, "worldbody"), "body", name="Product", pos="0 0 .001")
    ET.SubElement(body, "freejoint")
    ET.SubElement(
        body,
        "inertial",
        mass=str(mass),
        pos=_vector(center),
        diaginertia=_vector(diagonal),
        quat=_vector(quat),
    )
    visuals, collisions, textures, files = {}, {}, {}, {}
    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        image = UsdGeom.Imageable(prim)
        visual = image.ComputeVisibility() != "invisible" and image.ComputePurpose() in (
            "default",
            "render",
        )
        contact = (
            prim.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        )
        if not (visual or contact):
            continue
        if contact:
            _check(not visual, f"expected separate visual geometry at {prim.GetPath()}")
            name = f"Hull{len(collisions)}"
            mesh = _collision_mesh(prim, root, cache)
            _collision(name, mesh, friction, assets, body)
            collisions[name] = _bounds(mesh[0])
        else:
            _check(prim.IsA(UsdGeom.Mesh), f"expected a visual mesh at {prim.GetPath()}")
            for part, mesh in _visual_parts(prim, triangles(prim, root, cache)):
                name = f"V{len(visuals)}"
                _visual(folder, part, name, mesh, assets, body, textures, files)
                visuals[name] = _bounds(mesh[0])
    _check(
        visuals and collisions and len(collisions) == row["colliders"],
        "missing visuals or collision hull count mismatch",
    )
    dest = output / key
    dest.mkdir()
    files["model.xml"] = ET.tostring(mj, encoding="utf-8")
    for path, content in files.items():
        target = dest / path
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(content)
    model = mujoco.MjModel.from_xml_path(str(dest / "model.xml"))
    checks = _verify(model, properties, {1: visuals, 3: collisions})
    with ZipFile(dest / "product.zip", "x") as archive:
        for path, content in files.items():
            archive.writestr(ZipInfo(f"{key}/sim/{path}"), content, compress_type=ZIP_DEFLATED)
    warnings = []
    if row.get("uses_omniglass"):
        warnings.append(
            "Glass uses preview opacity only. MuJoCo does not reproduce MDL refraction."
        )
    result = {
        "object_id": key,
        "source_sha256": row["entry_sha256"],
        "xml_sha256": sha256_file(dest / "model.xml"),
        "mass_kg": mass,
        "dynamic_friction": friction,
        "visuals": len(visuals),
        "colliders": len(collisions),
        "textures_referenced": len(textures),
        "appearance": "Base colour and constant opacity only",
        "warnings": warnings,
        **checks,
    }
    (dest / "verify.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result
