"""Object asset records: the hull that stands for an asset's shape, and the record's checks."""

from __future__ import annotations

import numpy as np
import pytest

from r2s2r.real2sim.assembly.primitives import box_hull
from r2s2r.real2sim.importers import object_asset

pytestmark = pytest.mark.fast

PHYSICS = {"mass_kg": 0.2, "static_friction": 0.6, "dynamic_friction": 0.5, "restitution": 0.0}


def test_support_points_keep_a_shape_and_drop_its_inside():
    rng = np.random.default_rng(0)
    corners = box_hull([0.2, 0.1, 0.06])
    cloud = np.vstack([corners, rng.uniform(-0.02, 0.02, (500, 3))])
    kept = object_asset.support_points(cloud)
    assert sorted(map(tuple, kept.round(9))) == sorted(map(tuple, corners.round(9)))
    ball = rng.normal(size=(4000, 3))
    ball = 0.05 * ball / np.linalg.norm(ball, axis=1, keepdims=True)
    hull = object_asset.support_points(ball)
    assert len(hull) < len(ball)
    for direction in rng.normal(size=(50, 3)):  # the silhouette from any side is kept
        direction /= np.linalg.norm(direction)
        assert (hull @ direction).max() == pytest.approx((ball @ direction).max(), abs=2e-4)
    assert hull.min(axis=0) == pytest.approx(ball.min(axis=0)) and hull.max(
        axis=0
    ) == pytest.approx(ball.max(axis=0))


def test_a_record_knows_its_layers_and_refuses_a_changed_asset(tmp_path):
    usd = tmp_path / "elsewhere/carton.usda"
    usd.parent.mkdir()
    usd.write_text("#usda 1.0\n")
    folder = tmp_path / "objects/carton"
    physics = {
        **PHYSICS,
        "source": dict.fromkeys(PHYSICS, "prior"),
        "in_asset": {"rigid_body": False, "colliders": 0},
    }
    written = object_asset.write_record(
        folder, "carton", usd, box_hull([0.2, 0.1, 0.06]), physics, "external", 180.0, [usd]
    )
    assert (
        written["usd"] == "../../elsewhere/carton.usda"
        and written["spec"] == object_asset.OBJECT_SPEC
    )
    assert written["extent_m"] == [[-0.1, -0.05, -0.03], [0.1, 0.05, 0.03]]
    record = object_asset.load(folder)
    assert record["name"] == "carton" and record["yaw_symmetry_deg"] == 180.0
    assert record["physics"]["source"]["mass_kg"] == "prior"
    usd.write_text("#usda 1.0\n# someone edited the asset\n")
    with pytest.raises(ValueError, match="changed since its record"):
        object_asset.load(folder)


def test_only_enabled_colliders_choose_the_effective_material(tmp_path):
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    path = tmp_path / "model.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    root = UsdGeom.Xform.Define(stage, "/Product").GetPrim()
    stage.SetDefaultPrim(root)
    active = UsdGeom.Cube.Define(stage, "/Product/Active")
    active.CreateSizeAttr(0.08)
    UsdPhysics.CollisionAPI.Apply(active.GetPrim())
    spare = UsdGeom.Cube.Define(stage, "/Product/Spare").GetPrim()
    enabled = UsdPhysics.CollisionAPI.Apply(spare).CreateCollisionEnabledAttr(False)
    for prim, name, friction in [(root, "/Shared", 0.73), (spare, "/Other", 0.5)]:
        material = UsdShade.Material.Define(stage, name)
        UsdPhysics.MaterialAPI.Apply(material.GetPrim()).CreateStaticFrictionAttr(friction)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")

    def inspect():
        stage.GetRootLayer().Save()
        return object_asset.inspect_usd(str(path), str(tmp_path / "record"), "block", PHYSICS)

    record = inspect()
    assert record["physics"]["static_friction"] == pytest.approx(0.73)
    assert record["physics"]["in_asset"]["colliders"] == 1
    assert np.allclose(record["extent_m"], [[-0.04] * 3, [0.04] * 3])
    enabled.Set(True)
    with pytest.raises(ValueError, match="share one physics material"):
        inspect()
    enabled.Set(False)
    stage.RemovePrim("/Shared")
    with pytest.raises(ValueError, match="Unresolved material binding"):
        inspect()
