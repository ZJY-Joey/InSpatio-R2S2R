"""References used by the native physics trials."""

import numpy as np
import pytest

from r2s2r.real2sim.qc.reconstruction_motion import (
    STANDARD_TABLE,
    _impact_pose,
    _mount_workcell,
    _physics_reference,
    _push_force,
    _set_body_pose,
    _striker,
)

pytestmark = pytest.mark.fast
Usd = pytest.importorskip("pxr.Usd")
UsdGeom = pytest.importorskip("pxr.UsdGeom")
UsdPhysics = pytest.importorskip("pxr.UsdPhysics")
UsdShade = pytest.importorskip("pxr.UsdShade")
Gf = pytest.importorskip("pxr.Gf")


def _source_stage(path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    return stage


def test_standard_bench_has_a_collidable_top_at_zero():
    stage = Usd.Stage.CreateInMemory()
    assert _mount_workcell(stage, STANDARD_TABLE, None) == {"/Workcell/Table"}
    table = UsdGeom.Cube(stage.GetPrimAtPath("/Workcell/Table"))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = cache.ComputeWorldBound(table.GetPrim()).ComputeAlignedRange()
    assert tuple(bounds.GetMin()) == pytest.approx((-0.5, -0.5, -0.05))
    assert tuple(bounds.GetMax()) == pytest.approx((0.5, 0.5, 0), abs=1e-9)


def test_single_collider_at_reference_root_keeps_its_geometry(tmp_path):
    path = tmp_path / "root.usda"
    source = _source_stage(path)
    root = UsdGeom.Cube.Define(source, "/Bench").GetPrim()
    source.SetDefaultPrim(root)
    UsdPhysics.CollisionAPI.Apply(root)
    source.GetRootLayer().Save()

    stage = Usd.Stage.CreateInMemory()
    assert _mount_workcell(stage, path, None) == {"/Workcell"}
    assert stage.GetPrimAtPath("/Workcell").IsA(UsdGeom.Cube)


def test_explicit_support_excludes_other_workcell_colliders(tmp_path):
    path = tmp_path / "custom.usda"
    source = _source_stage(path)
    source.SetDefaultPrim(UsdGeom.Xform.Define(source, "/Bench").GetPrim())
    for name in ("Support", "Wall", "Disabled"):
        cube = UsdGeom.Cube.Define(source, "/Bench/" + name)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(name != "Disabled")
    source.GetRootLayer().Save()

    stage = Usd.Stage.CreateInMemory()
    assert _mount_workcell(stage, path, "/Workcell/Support") == {"/Workcell/Support"}
    with pytest.raises(ValueError, match="ambiguous"):
        _mount_workcell(stage, path, None)
    with pytest.raises(ValueError, match="enabled workcell collider"):
        _mount_workcell(stage, path, "/Workcell/Disabled")


@pytest.mark.parametrize("prim_path", [None, "/Body"])
def test_referenced_rigid_cube_keeps_root_collision_geometry(tmp_path, prim_path):
    path = tmp_path / "asset.usdc"
    source = _source_stage(path)
    cube = UsdGeom.Cube.Define(source, "/Body")
    cube.CreateSizeAttr(0.08)
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if prim_path is None:
        source.SetDefaultPrim(cube.GetPrim())
    source.GetRootLayer().Save()

    stage = Usd.Stage.CreateInMemory()
    target = _physics_reference(stage, "/Target", path, prim_path)
    assert target.IsA(UsdGeom.Cube)
    assert UsdGeom.Cube(target).GetSizeAttr().Get() == pytest.approx(0.08)
    assert target.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.CollisionAPI(target).GetCollisionEnabledAttr().Get()


@pytest.mark.parametrize(
    ("meters", "up", "kilograms"), [(0.01, "Z", 1), (1, "Y", 1), (1, "Z", 0.001)]
)
def test_rejects_incompatible_source_before_composition(tmp_path, meters, up, kilograms):
    path = tmp_path / "asset.usda"
    source = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(source, meters)
    UsdGeom.SetStageUpAxis(source, up)
    UsdPhysics.SetStageKilogramsPerUnit(source, kilograms)
    source.SetDefaultPrim(UsdGeom.Cube.Define(source, "/Body").GetPrim())
    source.GetRootLayer().Save()

    stage = Usd.Stage.CreateInMemory()
    with pytest.raises(ValueError, match="metersPerUnit=1, upAxis=Z and kilogramsPerUnit=1"):
        _physics_reference(stage, "/Target", path)
    assert not stage.GetPrimAtPath("/Target")


def test_external_friction_material_survives_multiple_station_mounts(tmp_path):
    path = tmp_path / "source.usda"
    source = _source_stage(path)
    cube = UsdGeom.Cube.Define(source, "/Body").GetPrim()
    source.SetDefaultPrim(cube)
    UsdPhysics.CollisionAPI.Apply(cube)
    UsdPhysics.RigidBodyAPI.Apply(cube)
    surface = UsdShade.Material.Define(source, "/Surface")
    UsdPhysics.MaterialAPI.Apply(surface.GetPrim()).CreateStaticFrictionAttr(0.73)
    UsdShade.MaterialBindingAPI.Apply(cube).Bind(surface, materialPurpose="physics")
    source.GetRootLayer().Save()
    station = Usd.Stage.CreateInMemory()
    for target in ("/B0", "/B1"):
        prim = _physics_reference(station, target, path)
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        assert UsdPhysics.MaterialAPI(
            material.GetPrim()
        ).GetStaticFrictionAttr().Get() == pytest.approx(0.73)


def test_explicit_body_rejects_inherited_binding_outside_reference(tmp_path):
    path = tmp_path / "nested.usda"
    source = _source_stage(path)
    parent = UsdGeom.Xform.Define(source, "/Product").GetPrim()
    cube = UsdGeom.Cube.Define(source, "/Product/Body").GetPrim()
    UsdPhysics.CollisionAPI.Apply(cube)
    material = UsdShade.Material.Define(source, "/Looks/Contact")
    UsdShade.MaterialBindingAPI.Apply(parent).Bind(material, materialPurpose="physics")
    source.GetRootLayer().Save()
    with pytest.raises(ValueError, match=r"Bind .* inside /Product/Body"):
        _physics_reference(Usd.Stage.CreateInMemory(), "/B0", path, "/Product/Body")


def test_rigid_trial_pose_replaces_translation_and_rotation_without_rescaling():
    station = Usd.Stage.CreateInMemory()
    cube = UsdGeom.Cube.Define(station, "/Target")
    cube.AddTranslateOp().Set((0.5, 0.8, 1))
    cube.AddRotateZOp().Set(45)
    pose = Gf.Matrix4d().SetTranslate((1, 0, 0))
    _set_body_pose(cube.GetPrim(), pose)
    assert cube.GetLocalTransformation() == pose
    cube.AddScaleOp().Set((2, 0.5, 1))
    before = cube.GetLocalTransformation()
    with pytest.raises(ValueError, match="Bake scale"):
        _set_body_pose(cube.GetPrim(), pose)
    assert cube.GetLocalTransformation() == before


@pytest.mark.parametrize(
    "pose",
    [
        Gf.Matrix4d().SetScale((2, 1, 1)),
        Gf.Matrix4d().SetScale((-1, 1, 1)),
        Gf.Matrix4d().SetTranslate((float("nan"), 0, 0)),
        Gf.Matrix4d().SetTranslate((1, 0, 0)).GetTranspose(),
    ],
)
def test_invalid_trial_pose_cannot_replace_an_authored_transform(pose):
    stage = Usd.Stage.CreateInMemory()
    target = UsdGeom.Cube.Define(stage, "/Body")
    target.AddTranslateOp().Set((1, 2, 3))
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(ValueError, match="/Body"):
        _set_body_pose(target.GetPrim(), pose)
    assert stage.GetRootLayer().ExportToString() == before


def test_scene_rotation_and_position_are_not_broadcast():
    body = {"rotation": [[0, -1, 0], [1, 0, 0], [0, 0, 1]], "pos": [1, 2, 3]}
    assert tuple(_impact_pose(body).Transform((1, 0, 0))) == pytest.approx((1, 3, 3))
    for invalid in ({"rotation": [1, 0, 0]}, {"pos": [1]}):
        with pytest.raises(ValueError, match="3x3 rotation"):
            _impact_pose(body | invalid)


def test_invalid_striker_position_is_rejected_before_mounting():
    stage = Usd.Stage.CreateInMemory()
    with pytest.raises(ValueError, match="striker position"):
        _striker(stage, [0, 0, float("inf")], [1, 0], push=True)
    assert not stage.GetPrimAtPath("/Striker")


@pytest.mark.parametrize("axis", [(1, 0), (0, 1), (-1, 0), (0.6, -0.8)])
def test_push_face_and_force_follow_the_declared_direction(axis):
    stage = Usd.Stage.CreateInMemory()
    direction = np.array(axis)
    start = [0.1, 0.2, 0.03]
    striker = _striker(stage, start, direction, push=True)
    pose = striker.GetLocalTransformation()
    assert tuple(pose.ExtractTranslation()) == pytest.approx(start)
    assert tuple(pose.TransformDir((1, 0, 0))) == pytest.approx((*direction * 0.018, 0))
    force = _push_force(direction, start, start, None, 0.01, 0.01)
    assert force == pytest.approx((*direction * 0.754, 0))
    # Moving along the axis at 0.1 m/s adds damping. Sideways drift should have no effect.
    xy = start[:2] + 0.001 * direction + 0.02 * np.array([-axis[1], axis[0]])
    force = _push_force(direction, start, (*xy, 0.03), start, 0.01, 0.01)
    assert force == pytest.approx((*direction * (580 * 0.0003 - 2.8), 0))


def test_explicit_pose_accepts_rigid_ancestor_and_detects_lost_parent_scale(tmp_path):
    path = tmp_path / "nested.usda"
    source = _source_stage(path)
    parent = UsdGeom.Xform.Define(source, "/Product")
    parent.AddRotateZOp().Set(90)
    cube = UsdGeom.Cube.Define(source, "/Product/Body")
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    source.GetRootLayer().Save()
    station = Usd.Stage.CreateInMemory()
    mounted = _physics_reference(station, "/B0", path, "/Product/Body")
    assert mounted.IsA(UsdGeom.Cube)
    parent.AddScaleOp().Set((0.25, 1, 1))
    source.GetRootLayer().Save()
    with pytest.raises(ValueError, match="Bake scale"):
        _physics_reference(station, "/B1", path, "/Product/Body")
    assert not station.GetPrimAtPath("/B1")
