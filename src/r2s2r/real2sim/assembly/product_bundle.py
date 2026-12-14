"""Stage portable photo-product exports and replace only their colour or contact geometry."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.importers.surface_mesh import metric_root, triangles


def usd_entry(folder: Path) -> Path:
    candidates = [p for p in folder.glob("model.usd*") if p.suffix in {".usda", ".usdc", ".usd"}]
    if len(candidates) != 1:
        raise ValueError(f"expected one model USD in {folder}")
    return candidates[0]


def glb_chunks(path: Path):
    """Read an embedded glTF 2 binary with one local buffer."""
    raw = path.read_bytes()
    if len(raw) < 28:
        raise ValueError(f"truncated GLB: {path}")
    magic, version, length, jsize, tag = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, length, tag) != (b"glTF", 2, len(raw), b"JSON") or jsize > len(raw) - 28:
        raise ValueError(f"invalid GLB header: {path}")
    doc = json.loads(raw[20 : 20 + jsize])
    size, tag = struct.unpack_from("<I4s", raw, 20 + jsize)
    binary = raw[28 + jsize :]
    if (
        tag != b"BIN\0"
        or size != len(binary)
        or len(doc["buffers"]) != 1
        or not 0 <= doc["buffers"][0]["byteLength"] <= len(binary)
        or any("uri" in entry for key in ("buffers", "images") for entry in doc.get(key, []))
    ):
        raise ValueError("embed all images and geometry in the GLB")
    return doc, binary


def glb_colours(doc, binary):
    """Identify the embedded byte range used by each base-colour texture."""
    colours = {}
    for material in doc.get("materials", []):
        mapping = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if mapping is None:
            continue
        image = doc["textures"][mapping["index"]]["source"]
        view = doc["bufferViews"][doc["images"][image]["bufferView"]]
        offset = view.get("byteOffset", 0)
        colours[image] = hashlib.sha256(binary[offset : offset + view["byteLength"]]).hexdigest()
    return colours


def replace_colour(path: Path, old_hash: str, png: Path):
    doc, binary = glb_chunks(path)
    matched = [i for i, h in glb_colours(doc, binary).items() if h == old_hash]
    if not matched:
        raise ValueError("the GLB has no bound colour texture matching the declared source image")
    binary = binary[: doc["buffers"][0]["byteLength"]]
    payload = png.read_bytes()
    if "EXT_meshopt_compression" in doc.get("extensionsUsed", []):
        raise ValueError("decode compressed buffer layouts before rebaking the GLB")
    views = doc["bufferViews"]
    targets = {doc["images"][i]["bufferView"] for i in matched}
    for target in sorted(targets, key=lambda i: views[i].get("byteOffset", 0), reverse=True):
        offset = views[target].get("byteOffset", 0)
        length = views[target]["byteLength"]
        end = offset + length
        if offset < 0 or end > len(binary):
            raise ValueError("invalid embedded colour image range")
        # Keep all subsequent accessors aligned and remove the superseded image bytes.
        replacement = payload + bytes((length - len(payload)) % 4)
        for i, other in enumerate(views):
            if i == target:
                continue
            start = other.get("byteOffset", 0)
            if start >= end:
                other["byteOffset"] = start + len(replacement) - length
            elif start + other["byteLength"] > offset:
                raise ValueError("the colour texture overlaps another GLB buffer view")
        binary = binary[:offset] + replacement + binary[end:]
        views[target]["byteLength"] = len(payload)
    for i in matched:
        doc["images"][i]["mimeType"] = "image/png"
    doc["buffers"][0]["byteLength"] = len(binary)
    binary += bytes(-len(binary) % 4)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(binary), len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )


def dependencies(folder: Path) -> list[Path]:
    """Resolve actual flat MJCF, composed USD and embedded GLB dependencies inside this product."""
    import mujoco
    from pxr import UsdUtils

    usd = usd_entry(folder)
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(usd))
    if missing:
        raise ValueError(f"unresolved USD dependencies: {missing}")
    paths = {Path(layer.realPath) for layer in layers} | {Path(p) for p in assets}
    glb = folder / "model.glb"
    glb_chunks(glb)
    xml = folder / "model.xml"
    doc = ET.parse(xml).getroot()
    if doc.findall(".//include"):
        raise ValueError("supply a flat standalone MJCF with relative resources")
    spec = mujoco.MjSpec.from_file(str(xml))
    for node in doc.findall("asset/*"):
        if any(k.startswith("file") and k != "file" for k in node.attrib):
            raise ValueError("multi-file textures must be exported as a single image")
        if "file" in node.attrib:
            path = Path(node.get("file"))
            directory = Path(spec.meshdir if node.tag == "mesh" else spec.texturedir)
            if path.is_absolute() or directory.is_absolute():
                raise ValueError("MJCF resource references must be relative")
            paths.add(folder / directory / path)
    files = sorted({p.resolve(strict=True) for p in paths | {xml, glb}})
    if not all(p.is_file() and p.is_relative_to(folder.resolve()) for p in files):
        raise ValueError("the product references a resource outside its own package")
    return files


def copy_product(source: Path, dest: Path):
    """Copy only active dependencies and verify that all references relocate."""
    files = dependencies(source)
    hashes = {p.relative_to(source).as_posix(): sha256_file(p) for p in files}
    dest.mkdir(parents=True, exist_ok=False)
    for path in files:
        target = dest / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    copied = dependencies(dest)
    if {p.relative_to(dest).as_posix(): sha256_file(p) for p in copied} != hashes:
        raise ValueError("export dependencies changed on relocation")
    return hashes


def _replace_usd(path, parts):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(path))
    root = metric_root(stage)
    colliders = [
        p
        for p in Usd.PrimRange(root)
        if p.HasAPI(UsdPhysics.CollisionAPI)
        and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
    ]
    if not colliders:
        raise ValueError("missing contact template")
    parent = colliders[0].GetParent()

    def signature(prim):
        mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
        return (
            str(mat.GetPath()),
            sorted(prim.GetAppliedSchemas()),
            {
                a.GetName(): str(a.Get())
                for a in prim.GetAttributes()
                if a.GetName().startswith(("physics:", "physx"))
            },
        )

    signature0 = signature(colliders[0])
    for prim in colliders:
        image = UsdGeom.Imageable(prim)
        if (
            prim.GetParent() != parent
            or not prim.IsA(UsdGeom.Mesh)
            or prim.GetChildren()
            or (image.ComputeVisibility() != "invisible" and image.ComputePurpose() != "guide")
            or UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "convexHull"
            or signature(prim) != signature0
        ):
            raise ValueError(
                "repair requires separate sibling convex meshes with identical contact settings"
            )
    cache = UsdGeom.XformCache()
    to_parent = np.asarray(cache.GetLocalToWorldTransform(root)) @ np.linalg.inv(
        np.asarray(cache.GetLocalToWorldTransform(parent))
    )
    template = Sdf.Layer.CreateAnonymous()
    flat = stage.Flatten(False)
    Sdf.CopySpec(flat, colliders[0].GetPath(), template, "/Template")
    # Disable old shapes in the new layer only. Referenced prims may live in another layer.
    for prim in colliders:
        prim.SetActive(False)
    for i, (points, faces) in enumerate(parts):
        target = parent.GetPath().AppendChild(f"SectionHull_{i:02d}")
        if stage.GetPrimAtPath(target):
            raise ValueError(f"repair prim already exists: {target}")
        Sdf.CreatePrimInLayer(stage.GetRootLayer(), target.GetParentPath())
        Sdf.CopySpec(template, "/Template", stage.GetRootLayer(), target)
        geom = UsdGeom.Mesh(stage.GetPrimAtPath(target))
        local = points @ to_parent[:3, :3] + to_parent[3, :3]
        center = (local.min(0) + local.max(0)) * 0.5
        scale = np.ptp(local, axis=0) * 0.05
        vertices = (local - center) / scale
        xf = np.diag([*scale, 1.0])
        xf[3, :3] = center
        geom.MakeMatrixXform().Set(Gf.Matrix4d(xf.tolist()))
        geom.GetPointsAttr().Set(vertices.tolist())
        geom.GetFaceVertexCountsAttr().Set([3] * len(faces))
        geom.GetFaceVertexIndicesAttr().Set(faces.ravel().tolist())
        geom.GetExtentAttr().Set([Gf.Vec3f(*vertices.min(0)), Gf.Vec3f(*vertices.max(0))])
    stage.GetRootLayer().Save()


def _replace_mjcf(path, parts):
    import mujoco

    doc = ET.parse(path).getroot()
    model = mujoco.MjModel.from_xml_path(str(path))
    body = doc.find("worldbody/body")
    geoms = body.findall("geom")
    if len(geoms) != model.ngeom or model.nbody != 2 or body.find("inertial") is None:
        raise ValueError("collision repair requires a single explicit inertial body and flat geoms")
    selected = [
        g for i, g in enumerate(geoms) if model.geom_contype[i] or model.geom_conaffinity[i]
    ]
    if not selected or any(g.get("type") != "mesh" or not g.get("mesh") for g in selected):
        raise ValueError("collision repair requires separate MJCF mesh contacts")
    spatial = {"name", "mesh", "pos", "quat", "euler", "axisangle", "xyaxes", "zaxis", "size"}
    settings = [{k: v for k, v in geom.attrib.items() if k not in spatial} for geom in selected]
    if any(x != settings[0] for x in settings):
        raise ValueError(
            "contact geoms with different material or solver settings need separate repair"
        )
    asset = doc.find("asset")
    removed = {node.get("mesh") for node in selected}
    for geom in selected:
        body.remove(geom)
    used = {geom.get("mesh") for geom in doc.iter("geom")}
    for node in list(asset.findall("mesh")):
        if node.get("name") in removed - used:
            asset.remove(node)
    for i, (points, faces) in enumerate(parts):
        name = f"SectionHull_{i:02d}"
        if any(node.get("name") == name for node in asset):
            raise ValueError(f"resource already exists: {name}")
        ET.SubElement(
            asset,
            "mesh",
            name=name,
            vertex=" ".join(map(str, points.ravel())),
            face=" ".join(map(str, faces.ravel())),
        )
        ET.SubElement(body, "geom", {**settings[0], "name": name, "mesh": name})
    ET.indent(doc)
    ET.ElementTree(doc).write(path, encoding="utf-8", xml_declaration=True)


def repair(folder: Path, mesh: str, axis: int, budget: int, cooking: dict | None = None) -> dict:
    """Fit one candidate to the frozen visible surface. Never edit the source package."""
    from pxr import Usd, UsdGeom

    from r2s2r.real2sim.assembly.product_collision import fit_sections, hull, split_cooked_parts

    usd = usd_entry(folder)
    stage = Usd.Stage.Open(str(usd))
    root = metric_root(stage)
    cache = UsdGeom.XformCache()
    if cooking:
        existing = {}
        for key in cooking:
            points, _, _ = triangles(
                stage.GetPrimAtPath(root.GetPath().AppendPath(key)), root, cache
            )
            v, f, _ = hull(points)
            existing[key] = (v, f)
        parts, receipt = split_cooked_parts(existing, cooking, axis, budget)
    else:
        points, faces, _ = triangles(stage.GetPrimAtPath(mesh), root, cache)
        parts, receipt = fit_sections(points, faces, axis, budget)
    _replace_usd(usd, parts)
    _replace_mjcf(folder / "model.xml", parts)
    return receipt
