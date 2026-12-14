"""File-backed MDL resources take part in engineering approval and relocatable USD delivery."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from r2s2r.real2sim.qc import reconstruction_usd as usd

pytestmark = pytest.mark.fast
Usd = pytest.importorskip("pxr.Usd")
UsdShade = pytest.importorskip("pxr.UsdShade")
Sdf = pytest.importorskip("pxr.Sdf")


def write_stage(directory, shader):
    directory.mkdir()
    entry = directory / "tested.usda"
    stage = Usd.Stage.CreateNew(str(entry))
    product = stage.DefinePrim("/Product", "Xform")
    stage.SetDefaultPrim(product)
    material = UsdShade.Material.Define(stage, "/Product/Look")
    source = UsdShade.Shader.Define(stage, "/Product/Look/Shader")
    source.SetSourceAsset(Sdf.AssetPath(shader), "mdl")
    source.SetSourceAssetSubIdentifier("Printed", "mdl")
    output = source.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(output)
    UsdShade.MaterialBindingAPI.Apply(product).Bind(material)
    stage.GetRootLayer().Save()
    return entry


MODULE = """mdl 1.7;
import ::df::*;
import ::tex::*;
// texture_2d("unused.png")
/* import ::unused::*; */
export material Printed(
    uniform texture_2d label = texture_2d("../images/label.png", tex::gamma_srgb)
) = material(surface: material_surface(scattering: df::diffuse_reflection_bsdf(
    tint: tex::lookup_color(label, float2(0.5)))));
"""


def test_file_mdl_resources_relocate_and_affect_approval(tmp_path):
    root = tmp_path / "authored"
    # An edited Kit-named file is a product dependency even in a Kit-like directory.
    relative_module = "kit/mdl/core/Base/OmniGlass.mdl"
    entry = write_stage(root, relative_module)
    module = root / relative_module
    module.parent.mkdir(parents=True)
    module.write_text(MODULE)
    image = module.parent.parent / "images/label.png"
    image.parent.mkdir()
    Image.new("RGB", (1, 1), "red").save(image)
    inventory = usd.input_files(entry)
    key = image.relative_to(root).as_posix()
    assert inventory == {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [entry, module, image]
    }
    dest = tmp_path / "delivery"
    receipt = usd.publish(entry, dest, expected_files=inventory)
    assert receipt["source_files"] == inventory
    assert usd.publish(entry, dest, expected_files=inventory) == receipt
    Image.new("RGB", (1, 1), "blue").save(image)
    assert usd.signature(entry) != receipt["composed_sha256"]
    with pytest.raises(ValueError, match="approved submission"):
        usd.publish(entry, tmp_path / "changed", expected_files=inventory)

    shutil.rmtree(root)
    moved = dest.rename(tmp_path / "relocated")
    model = moved / "model.usdc"
    usd.verify(model, json.loads((moved / "usd-merge.json").read_bytes()))
    reopened = Usd.Stage.Open(str(model))
    source = UsdShade.Shader(reopened.GetPrimAtPath("/Product/Look/Shader")).GetSourceAsset("mdl")
    assert Path(source.resolvedPath) == moved / relative_module
    assert (Path(source.resolvedPath).parent / "../images/label.png").resolve() == moved / key
    with Image.open(moved / key) as label:
        assert label.getpixel((0, 0)) == (255, 0, 0)
    Image.new("RGB", (1, 1), "green").save(moved / key)
    with pytest.raises(ValueError, match="tested composed scene"):
        usd.verify(model, receipt)


def _glass_stage(root: Path) -> Path:
    """Author different MDL, universal and MaterialX render contexts on one material."""
    source = write_stage(root, "OmniGlass.mdl")
    stage = Usd.Stage.Open(str(source))
    material = UsdShade.Material.Get(stage, "/Product/Look")
    mdl = material.ComputeSurfaceSource("mdl")[0]
    mdl.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    preview = UsdShade.Shader.Define(stage, "/Product/Look/Preview")
    preview.CreateIdAttr("UsdPreviewSurface")
    material.CreateSurfaceOutput().ConnectToSource(
        preview.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    )
    shader = UsdShade.Shader.Define(stage, "/Product/Look/Dielectric")
    shader.CreateIdAttr("ND_standard_surface_surfaceshader")
    shader.CreateInput("transmission", Sdf.ValueTypeNames.Float).Set(0.98)
    material.CreateSurfaceOutput("mtlx").ConnectToSource(
        shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    )
    crate = root / "base.usdc"
    stage.GetRootLayer().Export(str(crate))
    return crate


@pytest.mark.parametrize("layered", [False, True])
def test_delivery_keeps_materialx_alongside_mdl_and_preview(tmp_path, layered):
    entry = _glass_stage(tmp_path / "source")
    if layered:
        layer = Sdf.Layer.CreateNew(str(entry.with_suffix(".usda")))
        layer.subLayerPaths = [entry.name]
        layer.defaultPrim = "Product"
        layer.Save()
        entry = Path(layer.realPath)
    destination = tmp_path / "delivery"
    receipt = usd.publish(entry, destination)
    model = destination / "model.usdc"
    assert receipt["merged"] is layered
    assert receipt["redundant_mtlx_outputs"] == 0
    assert receipt["composed_sha256"] == usd.signature(entry)
    assert usd.publish(entry, destination) == receipt
    if not layered:
        assert model.read_bytes() == entry.read_bytes()
    stage = Usd.Stage.Open(str(model))
    material = UsdShade.Material.Get(stage, "/Product/Look")
    assert material.ComputeSurfaceSource("mdl")[0].GetSourceAssetSubIdentifier("mdl") == "OmniGlass"
    assert material.ComputeSurfaceSource()[0].GetIdAttr().Get() == "UsdPreviewSurface"
    shader = material.ComputeSurfaceSource("mtlx")[0]
    assert shader.GetIdAttr().Get() == "ND_standard_surface_surfaceshader"
    assert shader.GetInput("transmission").Get() == pytest.approx(0.98)
    shader.GetInput("transmission").Set(0.5)
    stage.GetRootLayer().Save()
    assert usd.signature(model) != receipt["composed_sha256"]
    # Even an updated file checksum cannot hide a different surface from the scene check.
    with pytest.raises(ValueError, match="tested composed scene"):
        usd.verify(model, {**receipt, "usd_sha256": usd.digest(model)})


def test_previously_trimmed_delivery_requires_new_revision(tmp_path):
    entry = _glass_stage(tmp_path / "source")
    destination = tmp_path / "delivery"
    receipt = usd.publish(entry, destination)
    model = destination / "model.usdc"
    stage = Usd.Stage.Open(str(model))
    stage.GetPrimAtPath("/Product/Look").RemoveProperty("outputs:mtlx:surface")
    stage.RemovePrim("/Product/Look/Dielectric")
    stage.GetRootLayer().Save()
    receipt.update(
        redundant_mtlx_outputs=1,
        usd_sha256=usd.digest(model),
        composed_sha256=usd.signature(model),
    )
    (destination / "usd-merge.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="MaterialX"):
        usd.verify(model, receipt)
    with pytest.raises(ValueError, match="MaterialX"):
        usd.publish(entry, destination)
    # Older receipts without a count still have to match the complete source scene.
    del receipt["redundant_mtlx_outputs"]
    (destination / "usd-merge.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Destination differs"):
        usd.publish(entry, destination)
    assert usd.digest(model) == receipt["usd_sha256"]
    replacement = usd.publish(entry, tmp_path / "new-revision")
    assert replacement["composed_sha256"] == usd.signature(entry) != receipt["composed_sha256"]


def test_missing_texture_stops_delivery(tmp_path):
    root = tmp_path / "source"
    entry = write_stage(root, "looks/Printed.mdl")
    (root / "looks").mkdir()
    (root / "looks/Printed.mdl").write_text(MODULE)
    with pytest.raises(ValueError, match=r"Missing MDL resource.*label\.png"):
        usd.publish(entry, tmp_path / "delivery")
    assert not (tmp_path / "delivery").exists()


@pytest.mark.parametrize(
    "fragment",
    [
        "import ::vendor::paint::*;",
        "using .::paint import color_map;",
        "const texture_2d tex = texture_2d(filename);",
        'const texture_2d tex = texture_2d("/images/label.png");',
        'const texture_2d tex = texture_2d("images/tile.<UDIM>.png");',
        'const string filename = "images/label.png";',
    ],
)
def test_unsupported_mdl_fails_before_approval(tmp_path, fragment):
    entry = write_stage(tmp_path / "source", "Printed.mdl")
    (entry.parent / "Printed.mdl").write_text("mdl 1.7;\n" + fragment)
    with pytest.raises(ValueError, match="MDL"):
        usd.input_files(entry)
