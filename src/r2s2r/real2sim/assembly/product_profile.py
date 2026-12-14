"""Build a sealed, photo-fitted axial profile as a portable three-format product."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from r2s2r.real2sim.assembly.photo_assets import _material, _mesh
from r2s2r.real2sim.assembly.product_bundle import glb_chunks
from r2s2r.real2sim.assembly.product_collision import hull


def surface(profile: dict):
    """Loft perpendicular superelliptic sections; assign disjoint side and end UV charts."""
    rows = np.asarray(profile["sections_m"], float)
    count = profile.get("sides", 64)
    exponent = float(profile.get("exponent", 2))
    axis = "xyz".index(profile["axis"])
    if (
        rows.ndim != 2
        or rows.shape[1] != 3
        or not 2 <= len(rows) <= 128
        or not np.isfinite(rows).all()
        or (np.diff(rows[:, 0]) <= 0).any()
        or (rows[:, 1:] <= 0).any()
        or type(count) is not int
        or not 8 <= count <= 128
        or not 1 <= exponent <= 12
    ):
        raise ValueError(
            "provide increasing axial stations, positive half-widths and a bounded profile"
        )
    angle = np.arange(count) * 2 * np.pi / count
    circ = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    ring = rows[:, None, 1:] * (np.sign(circ) * abs(circ) ** (2 / exponent))
    rings = np.concatenate([np.broadcast_to(rows[:, None, :1], (*ring.shape[:2], 1)), ring], axis=2)
    rings = np.roll(rings, axis, axis=2)
    rings[:, :, :2] -= (rings[:, :, :2].max(axis=(0, 1)) + rings[:, :, :2].min(axis=(0, 1))) / 2
    rings[:, :, 2] -= rings[:, :, 2].min()
    verts = np.concatenate([rings, rings[:, :1]], axis=1).reshape(-1, 3).tolist()
    t = (rows[:, 0] - rows[0, 0]) / np.ptp(rows[:, 0])
    uv = [[0.01 + 0.98 * j / count, 0.25 + 0.74 * s] for s in t for j in range(count + 1)]
    faces = []
    for i in range(len(rows) - 1):
        for j in range(count):
            a = i * (count + 1) + j
            b = a + count + 1
            faces.extend([(a, a + 1, b + 1), (a, b + 1, b)])
    for i, x in [(0, 0.25), (-1, 0.75)]:
        start = len(verts)
        verts.extend(rings[i].tolist())
        uv.extend((circ * 0.11 + [x, 0.12]).tolist())
        for j in range(1, count - 1):
            tri = (start, start + j, start + j + 1)
            faces.append(tri[::-1] if i == 0 else tri)
    return np.asarray(verts), np.asarray(faces), np.asarray(uv)


def build(folder: Path, name: str, profile: dict, physics: dict, prior) -> None:
    """Initialize the baseline from a fitted profile and explicit physical assumptions."""
    import trimesh
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    points, faces, uv = surface(profile)
    col, cf, _ = hull(points)
    texfile = "textures/base_color.png"
    (folder / "textures").mkdir(parents=True, exist_ok=False)
    image = Image.new("RGB", (4, 4), tuple(prior))
    image.save(folder / texfile)
    stage = Usd.Stage.CreateNew(str(folder / "model.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/" + name).GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass = UsdPhysics.MassAPI.Apply(root)
    inertia = np.asarray(physics["diagonal_inertia_kg_m2"], float)
    com = np.asarray(physics["com_m"], float)
    if (
        com.shape != (3,)
        or inertia.shape != (3,)
        or not np.isfinite([com, inertia]).all()
        or (inertia <= 0).any()
        or 2 * inertia.max() > inertia.sum() + 1e-12
        or not np.isfinite(physics["mass_kg"])
        or physics["mass_kg"] <= 0
    ):
        raise ValueError("invalid mass, centre or principal inertia")
    mass.CreateMassAttr(physics["mass_kg"])
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1))
    material = UsdShade.Material.Define(stage, "/" + name + "/ContactMaterial")
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    static, dynamic, restitution = (
        float(physics[k]) for k in ("static_friction", "dynamic_friction", "restitution")
    )
    if (
        not np.isfinite([static, dynamic, restitution]).all()
        or min(static, dynamic) < 0
        or not 0 <= restitution <= 1
    ):
        raise ValueError("invalid contact material")
    api.CreateStaticFrictionAttr(static)
    api.CreateDynamicFrictionAttr(dynamic)
    api.CreateRestitutionAttr(restitution)
    UsdShade.MaterialBindingAPI.Apply(root).Bind(
        material, UsdShade.Tokens.weakerThanDescendants, "physics"
    )
    visual = _mesh(stage, "/" + name + "/Appearance", points, faces.tolist())
    UsdGeom.PrimvarsAPI(visual).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    ).Set(uv.tolist())
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(
        _material(stage, "/" + name + "/Print", [1, 1, 1], texfile)
    )
    shape = _mesh(stage, "/" + name + "/Collision/Hull", col, cf.tolist())
    shape.CreatePurposeAttr("guide")
    shape.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexHull")
    shape.GetPrim().AddAppliedSchema("PhysxConvexHullCollisionAPI")
    shape.GetPrim().CreateAttribute(
        "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int
    ).Set(255)
    stage.GetRootLayer().Save()
    # glTF uses Y up. The exporter converts the texture-coordinate vertical convention.
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image, metallicFactor=0, roughnessFactor=0.73
    )
    mesh = trimesh.Trimesh(
        vertices=points[:, [0, 2, 1]] * [1, 1, -1],
        faces=faces,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
    )
    glb = folder / "model.glb"
    glb.write_bytes(trimesh.Scene(mesh).export(file_type="glb"))
    doc, buf = glb_chunks(glb)
    view = doc["bufferViews"][doc["images"][0]["bufferView"]]
    offset = view.get("byteOffset", 0)
    (folder / texfile).write_bytes(buf[offset : offset + view["byteLength"]])

    def coords(v):
        return " ".join(map(str, np.asarray(v).ravel()))

    obj = folder / "surface.obj"
    with obj.open("w", encoding="utf-8") as fp:
        for v in points:
            fp.write("v " + coords(v) + "\n")
        for v in uv:
            fp.write("vt " + coords(v) + "\n")
        for face in faces + 1:
            fp.write("f " + " ".join(f"{i}/{i}" for i in face) + "\n")
    xml = ET.Element("mujoco", model=name)
    ET.SubElement(xml, "compiler", angle="radian", inertiafromgeom="false")
    assets = ET.SubElement(xml, "asset")
    ET.SubElement(assets, "texture", name="print", type="2d", file=texfile)
    ET.SubElement(assets, "material", name="print", texture="print", texuniform="false")
    ET.SubElement(assets, "mesh", name="surface", file="surface.obj")
    ET.SubElement(assets, "mesh", name="contact", vertex=coords(col), face=coords(cf))
    body = ET.SubElement(ET.SubElement(xml, "worldbody"), "body", name="Product")
    ET.SubElement(body, "freejoint")
    ET.SubElement(
        body, "inertial", mass=str(physics["mass_kg"]), pos=coords(com), diaginertia=coords(inertia)
    )
    ET.SubElement(
        body,
        "geom",
        name="surface",
        type="mesh",
        mesh="surface",
        material="print",
        contype="0",
        conaffinity="0",
    )
    friction = np.asarray(physics["mjcf_friction"], float)
    if friction.shape != (3,) or not np.isfinite(friction).all() or np.any(friction < 0):
        raise ValueError("expected MuJoCo sliding, torsional and rolling friction")
    ET.SubElement(
        body,
        "geom",
        name="contact",
        type="mesh",
        mesh="contact",
        rgba="0 0 0 0",
        group="3",
        friction=coords(friction),
    )
    ET.indent(xml)
    ET.ElementTree(xml).write(folder / "model.xml", encoding="utf-8", xml_declaration=True)
