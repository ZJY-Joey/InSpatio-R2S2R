"""Author declared optical surfaces and verify the bindings used by the renderer."""

import json
import math
from pathlib import Path

from r2s2r.real2sim.assembly.reconstruction import check_glass_parts
from r2s2r.real2sim.importers.station_rig import sha256_file

_DECLARATION = "r2s2r:glassParts"
MODULE_SHA256 = "cc3d21e95997fb16d9435982c4f0a14f3438b1705d2e2b3d3e75454e5b329d61"


def _geometry(root):
    from pxr import Usd, UsdGeom, UsdShade

    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        image = UsdGeom.Imageable(prim)
        if (
            image.ComputePurpose() not in ("default", "render")
            or image.ComputeVisibility() == "invisible"
        ):
            continue
        yield prim
        for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
            if subset.GetIndicesAttr().Get():
                yield subset.GetPrim()


def _surface(material):
    """Require a real MDL output, excluding the universal render-context fallback."""
    if (
        not material
        or not material.GetSurfaceOutput("mdl")
        or not material.GetSurfaceOutput("mdl").HasConnectedSource()
    ):
        return None
    shader, output, _ = material.ComputeSurfaceSource("mdl")
    if not shader or output != "out":
        return None
    asset = shader.GetSourceAsset("mdl")
    if (
        asset
        and asset.path == "OmniGlass.mdl"
        and shader.GetSourceAssetSubIdentifier("mdl") == "OmniGlass"
    ):
        return shader
    return None


def _bound(prim):
    from pxr import UsdShade

    return UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]


def has_glass(root):
    from pxr import UsdShade

    return any(
        _surface(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("full")[0])
        for prim in _geometry(root)
    )


def _values(params):
    from pxr import Gf, Sdf

    types = Sdf.ValueTypeNames
    return {
        "glass_color": (types.Color3f, Gf.Vec3f(*params["glass_color"])),
        "glass_ior": (types.Float, params["glass_ior"]),
        "depth": (types.Float, params["depth"]),
        "frosting_roughness": (types.Float, params["frosting_roughness"]),
        "thin_walled": (types.Bool, params["thin_walled"]),
    }


def _targets(root, parts):
    from pxr import UsdShade

    check_glass_parts(parts)
    visible = {str(p.GetPath()): p for p in _geometry(root)}
    for path, params in sorted(parts.items()):
        prim = visible.get(path)
        if not prim:
            raise ValueError(f"Missing visible glass geometry or material subset: {path}")
        if UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
            raise ValueError(f"Declare individual glass material subsets on {path}")
        yield prim, params


def author(stage, visual, parts):
    """Override only the selected geometry. Other users of a shared glTF material keep it."""
    from pxr import Sdf, UsdShade

    for i, (prim, params) in enumerate(_targets(visual, parts)):
        if prim.IsInstanceProxy():
            raise ValueError(f"Cannot author a glass binding inside an instance: {prim.GetPath()}")
        path = visual.GetParent().GetPath().AppendChild(f"Glass_{i}")
        if stage.GetPrimAtPath(path):
            raise ValueError(f"Reserved material path already exists: {path}")
        material = UsdShade.Material.Define(stage, path)
        mdl = UsdShade.Shader.Define(stage, path.AppendChild("IsaacOptics"))
        mdl.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
        mdl.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
        values = _values(params)
        for name, (kind, value) in values.items():
            mdl.CreateInput(name, kind).Set(value)
        material.CreateSurfaceOutput("mdl").ConnectToSource(
            mdl.CreateOutput("out", Sdf.ValueTypeNames.Token)
        )
        preview = UsdShade.Shader.Define(stage, path.AppendChild("Preview"))
        preview.CreateIdAttr("UsdPreviewSurface")
        for name, field in (
            ("diffuseColor", "glass_color"),
            ("roughness", "frosting_roughness"),
            ("ior", "glass_ior"),
        ):
            kind, value = values[field]
            preview.CreateInput(name, kind).Set(value)
        preview.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(params["preview_opacity"])
        material.CreateSurfaceOutput().ConnectToSource(
            preview.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        )
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    # Make a standalone shipment checkable even without its external work order.
    stage.GetDefaultPrim().SetCustomDataByKey(_DECLARATION, json.dumps(parts, sort_keys=True))


def _check_input(shader, name, kind, expected, path):
    from pxr import Sdf

    field = shader.GetInput(name)
    if field and field.GetTypeName() == kind:
        attr = field.GetAttr()
        actual = attr.Get()
        if actual is not None and not attr.GetConnections() and not attr.GetNumTimeSamples():
            if kind == Sdf.ValueTypeNames.Color3f:
                if actual == expected:
                    return
            elif math.isclose(actual, expected, rel_tol=1e-6):
                return
    raise ValueError(f"Invalid or changed glass input {name} on {path}")


def verify_parts(stage, parts):
    """Resolve every declared part on the active model, including inherited overrides."""
    from pxr import Sdf, UsdShade

    for prim, params in _targets(stage.GetDefaultPrim(), parts):
        path = prim.GetPath()
        binding = UsdShade.MaterialBindingAPI(prim)
        material = _bound(prim)
        shader = _surface(material)
        if not shader or any(
            binding.ComputeBoundMaterial(purpose)[0].GetPrim() != material.GetPrim()
            for purpose in ("full", "preview")
        ):
            raise ValueError(f"Expected an effective OmniGlass binding on {path}")
        resolved = shader.GetSourceAsset("mdl").resolvedPath
        if resolved and sha256_file(Path(resolved)) != MODULE_SHA256:
            raise ValueError(f"Unexpected OmniGlass module on {path}")
        preview = material.ComputeSurfaceSource()[0]
        if not preview or preview.GetIdAttr().Get() != "UsdPreviewSurface":
            raise ValueError(f"Expected UsdPreviewSurface on {path}")
        for name, (kind, value) in _values(params).items():
            _check_input(shader, name, kind, value, path)
        _check_input(preview, "opacity", Sdf.ValueTypeNames.Float, params["preview_opacity"], path)


def verify_file(entry, parts=None):
    from pxr import Usd

    stage = Usd.Stage.Open(str(Path(entry).resolve()))
    if not stage or not stage.GetDefaultPrim() or stage.GetCompositionErrors():
        raise ValueError(f"Cannot resolve glass bindings in {entry}")
    marker = stage.GetDefaultPrim().GetCustomDataByKey(_DECLARATION)
    if marker is not None:
        if not isinstance(marker, str):
            raise ValueError("Expected a JSON glass declaration on the product")
        embedded = json.loads(marker)
        check_glass_parts(embedded)
        if parts is not None and parts != embedded:
            raise ValueError("USD glass parts differ from the approved order")
        parts = embedded
    if parts is not None:
        verify_parts(stage, parts)
    return parts


def clean_legacy_overlay(layer):
    """Drop only the old, unshared PET fallback in a private flattened layer."""
    from pxr import Usd, UsdShade

    stage = Usd.Stage.Open(layer)
    materials = {}
    for prim in _geometry(stage.GetDefaultPrim()):
        material = _bound(prim)
        shader = _surface(material)
        if shader and shader.GetPrim().GetName() == "IsaacOptics":
            materials[material.GetPath()] = material

    removed = []
    for path, material in materials.items():
        output = material.GetSurfaceOutput("mtlx")
        node = path.AppendChild("Dielectric")
        if not output or output.GetAttr().GetConnections() != [node.AppendProperty("outputs:out")]:
            continue
        fallback = UsdShade.Shader.Get(stage, node)
        preview = material.ComputeSurfaceSource()[0]
        if not (preview and preview.GetIdAttr().Get() == "UsdPreviewSurface"):
            raise ValueError(f"Missing glass preview at {path}")
        if (
            not fallback
            or fallback.GetIdAttr().Get() != "ND_standard_surface_surfaceshader"
            or {i.GetBaseName() for i in fallback.GetInputs()}
            != {"base", "specular", "specular_IOR", "specular_roughness", "transmission"}
            or fallback.GetPrim().GetChildren()
            or any(i.HasConnectedSource() for i in fallback.GetInputs())
        ):
            continue
        # Only the old PET fallback mirrored the preview IOR and roughness with
        # these constants. Preserve distinct hand-authored MaterialX finishes.
        inputs = {i.GetBaseName(): i.Get() for i in fallback.GetInputs()}
        if (
            inputs["base"] != 0
            or inputs["specular"] != 1
            or not preview.GetInput("ior")
            or not preview.GetInput("roughness")
            or not isinstance(inputs["transmission"], float)
            or not math.isclose(inputs["transmission"], 0.98, abs_tol=1e-6)
            or inputs["specular_IOR"] != preview.GetInput("ior").Get()
            or inputs["specular_roughness"] != preview.GetInput("roughness").Get()
        ):
            continue
        # An independent MaterialX network may share the shader or this output.
        if any(
            target.HasPrefix(node) or target == output.GetAttr().GetPath()
            for p in stage.TraverseAll()
            for prop in p.GetAuthoredProperties()
            if prop.GetPath() != output.GetAttr().GetPath()
            for target in (
                prop.GetTargets() if isinstance(prop, Usd.Relationship) else prop.GetConnections()
            )
        ):
            continue
        material.GetPrim().RemoveProperty("outputs:mtlx:surface")
        stage.RemovePrim(node)
        removed.append(str(node))
    return sorted(removed)
