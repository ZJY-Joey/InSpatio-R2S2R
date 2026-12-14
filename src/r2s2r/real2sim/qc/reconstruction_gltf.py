"""Preserve glTF alpha and provide a tangent basis for untextured Isaac meshes."""

import json
import math
import re
import struct
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path


def _document(glb):
    with glb.open("rb") as stream:
        header = stream.read(20)
        if (
            len(header) != 20
            or header[:4] != b"glTF"
            or header[16:20] != b"JSON"
            or struct.unpack_from("<II", header, 4) != (2, glb.stat().st_size)
        ):
            raise ValueError(f"Expected a GLB with a JSON chunk: {glb}")
        data = json.loads(stream.read(struct.unpack_from("<I", header, 12)[0]))
    for key in ("buffers", "images"):
        for resource in data.get(key, []):
            if "uri" in resource and not resource["uri"].startswith("data:"):
                raise ValueError("Supply a self-contained GLB with embedded buffers and textures")
    return data


def material_indices(data):
    return {
        p["material"]
        for mesh in data.get("meshes", [])
        for p in mesh["primitives"]
        if "material" in p
    }


def alpha(material):
    return material.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1] * 4)[3]


@contextmanager
def converter_source(glb):
    """Give an ambiguous converter input stable material names without changing the source."""
    from pxr import Tf

    data = _document(glb)
    materials = data.get("materials", [])
    names = [Tf.MakeValidIdentifier(m.get("name", "")) for m in materials]
    if not any(
        materials[i].get("alphaMode") == "BLEND"
        and alpha(materials[i]) != 1
        and (not materials[i].get("name") or names.count(names[i]) > 1)
        for i in material_indices(data)
    ):
        yield glb
        return
    for i, mat in enumerate(materials):
        mat["name"] = f"gltf_material_{i}"
    blob = glb.read_bytes()
    tail = blob[20 + struct.unpack_from("<I", blob, 12)[0] :]
    doc = json.dumps(data, ensure_ascii=False).encode()
    doc += b" " * (-len(doc) % 4)
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as stream:
        temp = Path(stream.name)
        stream.write(
            struct.pack("<4sIII4s", b"glTF", 2, 20 + len(doc) + len(tail), len(doc), b"JSON")
        )
        stream.write(doc)
        stream.write(tail)
    try:
        yield temp
    finally:
        temp.unlink(missing_ok=True)


def restore_blend_alpha(glb, stage):
    from pxr import Tf

    data = _document(glb)
    materials = data.get("materials", [])
    used = material_indices(data) if "meshes" in data else set(range(len(materials)))
    grouped = defaultdict(list)
    for index in sorted(used):
        material = materials[index]
        grouped[Tf.MakeValidIdentifier(material.get("name", ""))].append(material)
    changes = []
    for name, group in grouped.items():
        if not any(m.get("alphaMode") == "BLEND" and alpha(m) != 1 for m in group):
            continue
        targets = {
            (
                m.get("alphaMode", "OPAQUE"),
                m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1] * 4)[3],
            )
            for m in group
        }
        pattern = re.compile(re.escape(name) + r"(?:_\d+)?")
        candidates = [
            p
            for p in stage.Traverse()
            if p.GetAttribute("inputs:base_alpha")
            and (
                p.GetName() == name
                or (
                    len(group) > 1 and p.GetName() not in grouped and pattern.fullmatch(p.GetName())
                )
            )
        ]
        if not group[0].get("name") or len(targets) != 1 or not 1 <= len(candidates) <= len(group):
            raise ValueError(f"{glb}: ambiguous source material or MDL shader for {name}")
        target = next(iter(targets))[1]
        for shader in candidates:
            attr = shader.GetAttribute("inputs:base_alpha")
            if shader.GetAttribute("inputs:alpha_mode").Get() != 2:
                raise ValueError(f"{glb}: {name} lost its glTF BLEND mode")
            old = attr.Get()
            if not math.isclose(old, target, abs_tol=1e-6):
                attr.Set(target)
                changes.append(
                    {
                        "material": group[0]["name"],
                        "path": str(shader.GetPath()),
                        "converter_alpha": old,
                        "authored_alpha": target,
                    }
                )
    return changes


def _uv_free_meshes(stage):
    from pxr import Usd, UsdGeom

    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        existing = UsdGeom.PrimvarsAPI(prim).FindPrimvarWithInheritance("st")
        if not existing or not existing.HasValue():
            yield prim


def _materials(prim):
    from pxr import UsdShade

    binding = UsdShade.MaterialBindingAPI(prim)
    for part in [prim, *(s.GetPrim() for s in binding.GetMaterialBindSubsets())]:
        material, _ = UsdShade.MaterialBindingAPI(part).ComputeBoundMaterial()
        if material:
            yield material


def check_gltf_uv(stage) -> None:
    """Reject affected legacy products without modifying the USD under review."""
    for prim in _uv_free_meshes(stage):
        for material in _materials(prim):
            surface = material.ComputeSurfaceSource("mdl")
            shader = surface[0] if surface else None
            module = shader.GetSourceAsset("mdl") if shader else None
            if module and Path(module.path).parts[-2:] == ("gltf", "pbr.mdl"):
                raise ValueError(
                    f"Missing st on glTF mesh {prim.GetPath()}. Reconvert from the source GLB "
                    "before reviewing this product in RTX."
                )


def _supply_missing_uv(stage) -> int:
    """Give untextured triangles a valid local UV frame for Kit's glTF MDL."""
    from pxr import Sdf, Usd, UsdGeom

    changed = 0
    for prim in _uv_free_meshes(stage):
        # Triangle topology cannot recover the mapping of an authored texture.
        for material in _materials(prim):
            if any(
                attr.GetName().startswith("inputs:")
                and attr.GetTypeName() == Sdf.ValueTypeNames.Asset
                and attr.Get()
                for node in Usd.PrimRange(material.GetPrim())
                for attr in node.GetAuthoredAttributes()
            ):
                raise ValueError(f"Textured mesh has no st coordinates: {prim.GetPath()}")
        counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
        if not counts or any(n != 3 for n in counts):
            raise ValueError(f"Expected triangles for UV-free glTF mesh: {prim.GetPath()}")
        # Missing st can produce black side faces in Kit's glTF shader.
        # Per-corner coordinates keep shared vertices and normals intact.
        primvars = UsdGeom.PrimvarsAPI(prim)
        uv = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
        uv.Set([(0, 0), (1, 0), (0, 1)] * len(counts))
        changed += 1
    return changed


def convert(glb, destination, app):
    """Convert the source GLB with the installed native converter."""
    import omni.kit.app
    from pxr import Usd

    manager = omni.kit.app.get_app().get_extension_manager()
    manager.set_extension_enabled_immediate("omni.kit.asset_converter", True)
    import omni.kit.asset_converter as ac

    destination.parent.mkdir(parents=True, exist_ok=True)
    with converter_source(glb) as source:
        settings = ac.AssetConverterContext()
        settings.use_meter_as_world_unit = True
        settings.ignore_camera = settings.ignore_light = settings.ignore_animations = True
        task = ac.get_instance().create_converter_task(
            str(source), str(destination), None, settings
        )
        if not app.run_coroutine(task.wait_until_finished()):
            raise ValueError(f"GLB conversion failed: {task.get_status()}")
        stage = Usd.Stage.Open(str(destination))
        alpha_changes = restore_blend_alpha(source, stage)
        uv_changes = _supply_missing_uv(stage)
        if alpha_changes or uv_changes:
            stage.GetRootLayer().Save()
