"""Engineering composition preserves asset units and shader connections on relocation."""

import pytest

from r2s2r.real2sim.qc.reconstruction_composition import reference_model
from r2s2r.real2sim.qc.reconstruction_engineering import _compose
from r2s2r.real2sim.qc.reconstruction_usd import publish

pytestmark = pytest.mark.fast
Usd = pytest.importorskip("pxr.Usd")
UsdGeom = pytest.importorskip("pxr.UsdGeom")
UsdPhysics = pytest.importorskip("pxr.UsdPhysics")
UsdShade = pytest.importorskip("pxr.UsdShade")
Sdf = pytest.importorskip("pxr.Sdf")


def _stage(path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def _physics(path, kilograms=1.0):
    stage = _stage(path)
    UsdPhysics.SetStageKilogramsPerUnit(stage, kilograms)
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.25 / kilograms)
    UsdGeom.Cube.Define(stage, "/Asset/Visual")
    contact = UsdGeom.Cube.Define(stage, "/Asset/Contact")
    contact.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(contact.GetPrim())
    stage.GetRootLayer().Save()


def _external_material(path):
    stage = _stage(path)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/V").GetPrim())
    surface = UsdGeom.Cube.Define(stage, "/V/M")
    material = UsdShade.Material.Define(stage, "/Looks/Red")
    UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(material)
    shader = UsdShade.Shader.Define(stage, "/Nodes/Red")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.27)
    material.CreateSurfaceOutput().ConnectToSource(
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    )
    stage.GetRootLayer().Save()
    return stage


def test_engineering_rejects_grams_before_writing_candidate(tmp_path):
    base = tmp_path / "base.usda"
    _physics(base, 0.001)
    entry = tmp_path / "entry.usda"
    with pytest.raises(ValueError, match="kilogramsPerUnit=1"):
        _compose(base, "/Asset/Visual", tmp_path / "visual.usda", entry, {})
    assert not entry.exists()


def test_engineering_and_delivery_keep_external_material_and_surface_shader(tmp_path):
    base = tmp_path / "base.usda"
    visual = tmp_path / "visual.usda"
    entry = tmp_path / "entry.usda"
    _physics(base)
    _external_material(visual)
    _compose(base, "/Asset/Visual", visual, entry, {})
    shipment = tmp_path / "shipment"
    publish(entry, shipment)
    for path in (entry, shipment / "model.usdc"):
        stage = Usd.Stage.Open(str(path))
        assert UsdPhysics.GetStageKilogramsPerUnit(stage) == 1
        assert UsdPhysics.MassAPI(stage.GetDefaultPrim()).GetMassAttr().Get() == 0.25
        surface = stage.GetPrimAtPath("/Asset/NativeAppearance/Visual/M")
        material, _ = UsdShade.MaterialBindingAPI(surface).ComputeBoundMaterial()
        shader = material.ComputeSurfaceSource()[0]
        assert shader.GetIdAttr().Get() == "UsdPreviewSurface"
        assert shader.GetInput("roughness").Get() == pytest.approx(0.27)


def test_rejects_external_material_scope_with_geometry(tmp_path):
    path = tmp_path / "visual.usda"
    stage = _external_material(path)
    UsdGeom.Sphere.Define(stage, "/Looks/OtherProduct")
    stage.GetRootLayer().Save()
    target = Usd.Stage.CreateInMemory()
    with pytest.raises(ValueError, match="dedicated top-level material scope"):
        reference_model(stage.GetDefaultPrim(), target.OverridePrim("/Specimen"), str(path))
