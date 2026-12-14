"""Texture-coordinate handling after native glTF conversion."""

import numpy as np
import pytest

from r2s2r.real2sim.qc.reconstruction_gltf import _supply_missing_uv, check_gltf_uv

pytestmark = pytest.mark.fast
Usd = pytest.importorskip("pxr.Usd")
UsdGeom = pytest.importorskip("pxr.UsdGeom")
UsdShade = pytest.importorskip("pxr.UsdShade")
Sdf = pytest.importorskip("pxr.Sdf")


def _mesh(stage, path):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 1, 3, 2])
    return mesh.GetPrim()


def test_only_uv_free_faces_get_a_tangent_frame():
    stage = Usd.Stage.CreateInMemory()
    blank = _mesh(stage, "/Plain")
    mapped = _mesh(stage, "/Printed")
    st = UsdGeom.PrimvarsAPI(mapped).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    )
    original = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
    st.Set(original)
    st.SetIndices([2, 3, 0, 1])

    assert _supply_missing_uv(stage) == 1
    uv = UsdGeom.PrimvarsAPI(blank).GetPrimvar("st")
    assert uv.GetInterpolation() == "faceVarying"
    triangles = np.array(uv.Get()).reshape(2, 3, 2)
    assert np.all(np.abs(np.linalg.det(triangles[:, 1:] - triangles[:, :1])) > 0)
    assert st.GetInterpolation() == "vertex"
    assert np.array_equal(st.Get(), original)
    assert list(st.GetIndices()) == [2, 3, 0, 1]
    assert _supply_missing_uv(stage) == 0


@pytest.mark.parametrize("on_subset", [False, True])
def test_missing_texture_coordinates_are_never_replaced_with_placeholder_uvs(on_subset):
    stage = Usd.Stage.CreateInMemory()
    mesh = _mesh(stage, "/Printed")
    material = UsdShade.Material.Define(stage, "/Looks/Print")
    shader = UsdShade.Shader.Define(stage, "/Looks/Print/Texture")
    shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("label.png")
    target = mesh
    if on_subset:
        binding = UsdShade.MaterialBindingAPI.Apply(mesh)
        target = binding.CreateMaterialBindSubset("Label", [0]).GetPrim()
    UsdShade.MaterialBindingAPI.Apply(target).Bind(material)
    with pytest.raises(ValueError, match="Textured mesh"):
        _supply_missing_uv(stage)
    assert not UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")


def test_legacy_gltf_shader_requires_reconversion_without_editing_the_reviewed_asset():
    stage = Usd.Stage.CreateInMemory()
    mesh = _mesh(stage, "/Body")
    material = UsdShade.Material.Define(stage, "/Looks/Paint")
    shader = UsdShade.Shader.Define(stage, "/Looks/Paint/Shader")
    shader.SetSourceAsset(Sdf.AssetPath("gltf/pbr.mdl"), "mdl")
    material.CreateSurfaceOutput("mdl").ConnectToSource(
        shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    )
    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(material)
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(ValueError, match="Reconvert"):
        check_gltf_uv(stage)
    assert stage.GetRootLayer().ExportToString() == before
    assert _supply_missing_uv(stage) == 1
    check_gltf_uv(stage)
