"""Compose a reviewed native-converted GLB on a rigid engineering base."""

import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.qc import reconstruction_glass as glass
from r2s2r.real2sim.qc.reconstruction_composition import reference_model, require_physics_units
from r2s2r.real2sim.qc.reconstruction_gltf import convert
from r2s2r.real2sim.qc.reconstruction_usd import collider_budget, input_files, visual_branch


def _compose(physics, mount, installed, entry, identity, glass_parts=None):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    base = Usd.Stage.Open(str(physics))
    require_physics_units(base)
    root = base.GetDefaultPrim()
    old = visual_branch(base, mount)
    if glass_parts is None and glass.has_glass(old):
        raise ValueError("Replacing an OmniGlass visual requires glass_parts in the order")
    path = old.GetPath()
    for prim in base.Traverse(Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Gprim) and not prim.GetPath().HasPrefix(path):
            im = UsdGeom.Imageable(prim)
            if (
                im.ComputePurpose() in ("default", "render")
                and im.ComputeVisibility() != "invisible"
            ):
                raise ValueError(f"Geometry outside the specified visual branch: {prim.GetPath()}")
    visual = Usd.Stage.Open(str(installed))
    if not visual.GetDefaultPrim():
        raise ValueError("Native visual is missing its default prim.")
    for prim in visual.Traverse(Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Native visual carries physics at {prim.GetPath()}")
    look_path = root.GetPath().AppendChild("NativeAppearance")
    if base.GetPrimAtPath(look_path):
        raise ValueError(f"Reserved visual mount already exists: {look_path}")
    meters = UsdGeom.GetStageMetersPerUnit(base)
    up = UsdGeom.GetStageUpAxis(base)
    stage = Usd.Stage.CreateNew(str(entry))
    layer = stage.GetRootLayer()
    layer.subLayerPaths.append("./" + physics.relative_to(entry.parent).as_posix())
    stage.SetDefaultPrim(stage.GetPrimAtPath(root.GetPath()))
    UsdGeom.SetStageUpAxis(stage, up)
    UsdGeom.SetStageMetersPerUnit(stage, meters)
    UsdPhysics.SetStageKilogramsPerUnit(stage, UsdPhysics.GetStageKilogramsPerUnit(base))
    stage.OverridePrim(path).SetActive(False)
    look = UsdGeom.Xform.Define(stage, look_path)
    src_up = UsdGeom.GetStageUpAxis(visual)
    if src_up != up:
        look.AddRotateXOp().Set(90.0 if up == "Z" else -90.0)
    scale = UsdGeom.GetStageMetersPerUnit(visual) / meters
    if scale != 1:
        look.AddScaleOp().Set(Gf.Vec3f(scale))
    child = stage.OverridePrim(look_path.AppendChild("Visual"))
    reference_model(
        visual.GetDefaultPrim(), child, "./" + installed.relative_to(entry.parent).as_posix()
    )
    if glass_parts is not None:
        glass.author(stage, child, glass_parts)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    before = cache.ComputeWorldBound(old).ComputeAlignedRange()
    after = cache.ComputeWorldBound(look.GetPrim()).ComputeAlignedRange()
    if (
        before.IsEmpty()
        or after.IsEmpty()
        or not all(
            math.isclose(a, b, abs_tol=1e-5 / meters, rel_tol=1e-4)
            for corners in ((before.GetMin(), after.GetMin()), (before.GetMax(), after.GetMax()))
            for a, b in zip(*corners, strict=True)
        )
    ):
        raise ValueError(
            f"Native and engineering visual bounds differ: {before} / {after}. Check origin, axes and units."
        )
    layer.customLayerData = {"appearanceSources": identity}
    layer.Save()
    if glass_parts is not None:
        glass.verify_file(entry, glass_parts)


def engineer(
    asset_id,
    model,
    model_sha256,
    material_record_sha256,
    base,
    mount,
    output,
    app,
    glass_parts=None,
):
    model, base, output = Path(model), Path(base), Path(output)
    if sha256_file(model) != model_sha256:
        raise ValueError("Material model differs from its checkpoint")
    base_files = input_files(base)
    with TemporaryDirectory(dir=output) as scratch:
        candidate = Path(scratch) / "candidate"
        base_copy = candidate / "physics" / base.name
        for name in base_files:
            src = (base.parent / name).resolve(strict=True)
            src.relative_to(base.parent)
            dst = base_copy.parent / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        if input_files(base_copy) != base_files:
            raise ValueError("Physics dependencies did not reopen in the candidate directory")
        visual = candidate / "visual" / "model.usdc"
        convert(model, visual, app)
        entry = candidate / "model.usdc"
        identity = {
            "model": model_sha256,
            "base": base_files[base.name],
            "material": material_record_sha256,
            "mount": mount,
        }
        _compose(base_copy, mount, visual, entry, identity, glass_parts)
        files = input_files(entry)
        for name in files:
            (entry.parent / name).resolve(strict=True).relative_to(candidate)
        budget = collider_budget(entry)
        if sha256_file(model) != model_sha256 or input_files(base) != base_files:
            raise ValueError("Engineering inputs changed during composition")
        candidate.rename(output / "candidate")
    return {
        "spec": "r2s2r.reconstruction.engineering/v1",
        "status": "PASS",
        "asset_id": asset_id,
        "model": "candidate/model.usdc",
        "glb_sha256": model_sha256,
        "usd_sha256": files[entry.name],
        "input_files": files,
        "colliders": budget,
        "physics_files": base_files,
        "visual_prim": mount,
        "material_record_sha256": material_record_sha256,
    }
