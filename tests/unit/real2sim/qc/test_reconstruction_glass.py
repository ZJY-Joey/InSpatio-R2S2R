"""Glass is a binding on a visible part, independent of its name or glTF alpha."""

import json
import shutil

import pytest

from r2s2r.real2sim.qc import reconstruction_glass as glass
from r2s2r.real2sim.qc import reconstruction_usd as usd
from r2s2r.real2sim.qc.reconstruction_engineering import _compose

pytestmark = pytest.mark.fast
Usd = pytest.importorskip("pxr.Usd")
UsdGeom = pytest.importorskip("pxr.UsdGeom")
UsdPhysics = pytest.importorskip("pxr.UsdPhysics")
UsdShade = pytest.importorskip("pxr.UsdShade")
Sdf = pytest.importorskip("pxr.Sdf")

VISUAL = "/Bottle/NativeAppearance/Visual"
SHELL = VISUAL + "/Shell"
FILL = VISUAL + "/Liquid"
PARTS = {
    SHELL: {
        "glass_ior": 1.57,
        "glass_color": [0.83, 0.95, 1],
        "depth": 0.035,
        "frosting_roughness": 0.07,
        "thin_walled": False,
        "preview_opacity": 0.2,
    },
    FILL: {
        "glass_ior": 1.33,
        "glass_color": [0.8, 0.3, 0.1],
        "depth": 0.02,
        "frosting_roughness": 0.03,
        "thin_walled": False,
        "preview_opacity": 0.5,
    },
}


def _stage(path, root):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    return stage


def _material(stage, path):
    return UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()[0]


@pytest.fixture
def product(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    base = source / "base.usda"
    original = _stage(base, "/Bottle")
    UsdPhysics.RigidBodyAPI.Apply(original.GetDefaultPrim())
    UsdGeom.Cube.Define(original, "/Bottle/Visual")
    original.GetRootLayer().Save()
    visual = source / "visual.usdc"
    converted = _stage(visual, "/Root")
    shared = UsdShade.Material.Define(converted, "/Root/Shared")
    for name in ("Shell", "Liquid", "Label"):
        cube = UsdGeom.Cube.Define(converted, "/Root/" + name)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(shared)
    converted.GetRootLayer().Save()
    model = source / "model.usdc"
    _compose(base, "/Bottle/Visual", visual, model, {}, PARTS)
    return model


def test_two_parts_survive_relocation_without_turning_the_label_into_glass(product, tmp_path):
    folder = tmp_path / "delivered"
    receipt = usd.publish(product, folder)
    assert receipt["glass_parts"] == PARTS
    assert usd.publish(product, folder, glass_parts=PARTS) == receipt
    shutil.rmtree(product.parent)
    result = folder.rename(tmp_path / "moved") / "model.usdc"
    usd.verify(result, receipt)
    stage = Usd.Stage.Open(str(result))
    for path, params in PARTS.items():
        mat = _material(stage, path)
        shader = mat.ComputeSurfaceSource("mdl")[0]
        assert shader.GetSourceAsset("mdl").path == "OmniGlass.mdl"
        assert shader.GetInput("glass_ior").Get() == pytest.approx(params["glass_ior"])
        assert mat.ComputeSurfaceSource()[0].GetIdAttr().Get() == "UsdPreviewSurface"
    assert str(_material(stage, VISUAL + "/Label").GetPath()) == VISUAL + "/Shared"


@pytest.mark.parametrize(
    "change", ["orphan", "purpose", "wrong_ior", "preview", "missing", "liquid", "hidden", "module"]
)
def test_broken_active_binding_cannot_ship(product, tmp_path, change):
    stage = Usd.Stage.Open(str(product))
    part = stage.GetPrimAtPath(SHELL)
    mat = _material(stage, SHELL)
    shader = mat.ComputeSurfaceSource("mdl")[0]
    if change == "orphan":
        UsdShade.MaterialBindingAPI(part).Bind(_material(stage, VISUAL + "/Label"))
    elif change == "purpose":
        UsdShade.MaterialBindingAPI(part).Bind(
            _material(stage, VISUAL + "/Label"), materialPurpose="full"
        )
    elif change == "wrong_ior":
        shader.GetInput("glass_ior").Set(1.33)
    elif change == "preview":
        mat.GetPrim().RemoveProperty("outputs:surface")
    elif change == "missing":
        part.SetActive(False)
    elif change == "liquid":
        UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(FILL)).Bind(mat)
    elif change == "hidden":
        UsdGeom.Imageable(part).MakeInvisible()
    elif change == "module":
        shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match=r"Shell|Liquid"):
        usd.publish(product, tmp_path / "out", glass_parts=PARTS)
    with pytest.raises(ValueError, match=r"Shell|Liquid"):
        usd.publish(product, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_stale_order_or_misleading_module_name_fails(product, tmp_path):
    changed = {SHELL: PARTS[FILL], FILL: PARTS[FILL]}
    with pytest.raises(ValueError, match="approved order"):
        usd.publish(product, tmp_path / "out", glass_parts=changed)
    (product.parent / "OmniGlass.mdl").write_text("mdl 1.7;")
    with pytest.raises(ValueError, match="Unexpected OmniGlass"):
        usd.publish(product, tmp_path / "out", glass_parts=PARTS)


def test_engineer_requires_optics_when_replacing_a_glass_base(product):
    source = product.parent
    base = source / "base.usda"
    stage = Usd.Stage.Open(str(base))
    glass.author(stage, stage.GetPrimAtPath("/Bottle/Visual"), {"/Bottle/Visual": PARTS[SHELL]})
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="glass_parts"):
        _compose(base, "/Bottle/Visual", source / "visual.usdc", source / "new.usdc", {})


def test_only_declared_faces_get_glass(tmp_path):
    stage = _stage(tmp_path / "two.usda", "/Bottle")
    visual = UsdGeom.Xform.Define(stage, "/Bottle/Visual")
    mesh = UsdGeom.Mesh.Define(stage, "/Bottle/Visual/Mesh")
    mesh.CreateFaceVertexCountsAttr([3, 3])
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    label = UsdShade.Material.Define(stage, "/Bottle/Label")
    binding.Bind(label)
    selected = binding.CreateMaterialBindSubset("GlassFaces", [0])
    path = str(selected.GetPath())
    with pytest.raises(ValueError, match="subsets"):
        glass.author(stage, visual.GetPrim(), {str(mesh.GetPath()): PARTS[SHELL]})
    glass.author(stage, visual.GetPrim(), {path: PARTS[SHELL]})
    glass.verify_parts(stage, {path: PARTS[SHELL]})
    assert _material(stage, str(mesh.GetPath())).GetPath() == label.GetPath()


@pytest.mark.parametrize("variant", ["legacy", "shared", "custom"])
def test_old_overlay_only_loses_its_private_dielectric(tmp_path, variant):
    folder = tmp_path / "source"
    folder.mkdir()
    model = folder / "model.usdc"
    stage = _stage(model, "/Bottle")
    visible = UsdGeom.Xform.Define(stage, "/Bottle/Visual")
    part = UsdGeom.Cube.Define(stage, "/Bottle/Visual/Body")
    path = str(part.GetPath())
    glass.author(stage, visible.GetPrim(), {path: PARTS[SHELL]})
    mat = _material(stage, path)
    dielectric = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Dielectric"))
    dielectric.CreateIdAttr("ND_standard_surface_surfaceshader")
    for key, value in {
        "base": 0,
        "specular": 1,
        "specular_IOR": 1.57,
        "specular_roughness": 0.07,
        "transmission": 0.95 if variant == "custom" else 0.98,
    }.items():
        dielectric.CreateInput(key, Sdf.ValueTypeNames.Float).Set(value)
    output = dielectric.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mtlx").ConnectToSource(output)
    if variant == "shared":
        UsdShade.Material.Define(stage, "/Bottle/Other").CreateSurfaceOutput(
            "mtlx"
        ).ConnectToSource(output)
    stage.GetRootLayer().Save()
    # Stage units and up axis must be authored on the entry layer as well.
    overlay_stage = Usd.Stage.CreateNew(str(folder / "isaac.usda"))
    UsdGeom.SetStageMetersPerUnit(overlay_stage, 1)
    UsdGeom.SetStageUpAxis(overlay_stage, "Z")
    overlay = overlay_stage.GetRootLayer()
    overlay.subLayerPaths = ["model.usdc"]
    overlay.defaultPrim = "Bottle"
    overlay.Save()
    before = model.read_bytes()
    with pytest.raises(ValueError, match=r"isaac\.usda"):
        usd.publish(model, tmp_path / "wrong")
    destination = tmp_path / "delivered"
    receipt = usd.publish(folder, destination)
    assert receipt == json.loads((destination / "usd-merge.json").read_bytes())
    keep = variant != "legacy"
    assert receipt["removed_legacy_dielectrics"] == ([] if keep else [str(dielectric.GetPath())])
    assert model.read_bytes() == before
    entry = destination / "model.usdc"
    usd.verify(entry, receipt)
    result = Usd.Stage.Open(str(entry))
    glass.verify_parts(result, {path: PARTS[SHELL]})
    assert bool(result.GetPrimAtPath(dielectric.GetPath())) == keep
    assert bool(_material(result, path).GetSurfaceOutput("mtlx")) == keep
