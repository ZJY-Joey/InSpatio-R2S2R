"""Exercise the public object converter with a synthetic, off-centre rigid body."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from r2s2r.real2sim.assembly.mujoco_object import export_object


@pytest.mark.fast
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"object_id": "../invalid"}, "ID mismatch"),
        ({"dynamic_friction": -0.01}, "friction"),
        ({"dynamic_friction": None}, "friction"),
        ({"needs_contact_priors": True}, "contact review"),
        ({"contact_binding_conflict": True}, "contact review"),
        ({"optical_review_required": True}, "optics"),
        ({"entry_sha256": "0" * 64}, "digest mismatch"),
    ],
)
def test_invalid_object_rejected_before_opening_usd(tmp_path, change, message):
    folder = tmp_path / "obj_000123"
    folder.mkdir()
    (folder / "model.usdc").write_bytes(b"untrusted")
    row = {"object_id": folder.name, "dynamic_friction": 0.3, **change}
    with pytest.raises(ValueError, match=message):
        export_object(folder, row, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.fixture
def sample(tmp_path: Path):
    pytest.importorskip("pxr.Usd")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    folder = tmp_path / "obj_000123"
    folder.mkdir()
    path = folder / "model.usdc"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Body").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass = UsdPhysics.MassAPI.Apply(root)
    mass.CreateMassAttr(0.25)
    mass.CreateCenterOfMassAttr((0.01, 0.005, 0.02))
    mass.CreateDiagonalInertiaAttr((0.0001, 0.00012, 0.00015))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(0.8, 0.6, 0, 0))
    for name in ("Visual", "Contact"):
        mesh = UsdGeom.Mesh.Define(stage, "/Body/" + name)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreatePointsAttr([(0, 0, 0), (0.04, 0, 0), (0, 0.02, 0), (0, 0, 0.08)])
        mesh.CreateFaceVertexCountsAttr([3] * 4)
        mesh.CreateFaceVertexIndicesAttr([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3])
        if name == "Contact":
            mesh.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        else:
            material = UsdShade.Material.Define(stage, "/Body/Material")
            shader = UsdShade.Shader.Define(stage, "/Body/Material/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.4, 0.7, 0.1))
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.25)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    row = {
        "object_id": folder.name,
        "entry_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "mass_kg": 0.25,
        "colliders": 1,
        "dynamic_friction": 0.33,
        "uses_omniglass": True,
    }
    out = tmp_path / "out"
    out.mkdir()
    return folder, row, out


@pytest.mark.mujoco
def test_standalone_and_archived_body(sample):
    import mujoco

    folder, row, out = sample
    record = export_object(folder, row, out)
    target = out / folder.name
    assert json.loads((target / "verify.json").read_bytes()) == record
    assert record["source_sha256"] == row["entry_sha256"]
    assert record["xml_sha256"] == hashlib.sha256((target / "model.xml").read_bytes()).hexdigest()
    assert record["warnings"] and record["visuals"] == record["colliders"] == 1
    assert record["bounds"]["3"]["size_mm"] == pytest.approx([40, 20, 80])
    prefix = folder.name + "/sim/"
    with ZipFile(target / "product.zip") as archive:
        assert all(name.startswith(prefix) for name in archive.namelist())
        files = {name.removeprefix(prefix): archive.read(name) for name in archive.namelist()}
    assert all((target / name).read_bytes() == blob for name, blob in files.items())
    model = mujoco.MjSpec.from_string(files.pop("model.xml").decode(), assets=files).compile()
    assert model.nq == 7
    assert model.body("Product").mass[0] == pytest.approx(row["mass_kg"])
    assert np.allclose(model.body("Product").ipos, [0.01, 0.005, 0.02])
    assert record["inertia_error_kg_m2"] < 1e-8
    assert model.mat_rgba[0, 3] == pytest.approx(0.25)
    assert model.geom("V0").contype[0] == 0
    assert model.geom("Hull0").friction[0] == pytest.approx(row["dynamic_friction"])


@pytest.mark.mujoco
@pytest.mark.parametrize("change", [{"mass_kg": 1.25}, {"colliders": 2}])
def test_catalog_physics_mismatch_rejected(sample, change):
    folder, row, out = sample
    with pytest.raises(ValueError, match=r"invalid mass|hull count"):
        export_object(folder, {**row, **change}, out)
    assert not (out / folder.name).exists()
