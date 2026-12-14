"""Read-only structural and provenance checks on a composed Stage-2 delivery."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from r2s2r.contracts.collect_assets import RobotKinematicsFile
from r2s2r.real2sim.assembly.station_layer import OPTICAL_TO_USD
from r2s2r.real2sim.importers.station_rig import sha256_file

_ROOT_API_TYPE = re.compile(r"ArticulationRootAPI(?:_[0-9]+)?$")


def _inspect_articulation_roots(arm):
    from pxr import Usd, UsdPhysics

    roots, unresolved = [], []
    for prim in Usd.PrimRange(arm, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            roots.append(str(prim.GetPath()))
        # Prim type info preserves composed, authored identifiers even without their plugin.
        for token in prim.GetPrimTypeInfo().GetAppliedAPISchemas():
            schema_type = token.partition(":")[0]
            if _ROOT_API_TYPE.search(schema_type) and token not in prim.GetAppliedSchemas():
                unresolved.append({"prim": str(prim.GetPath()), "schema": token})
    status = "PASS" if len(roots) == 1 else "FAIL"
    if unresolved and len(roots) <= 1:
        status = "UNVERIFIED"
    return status, roots, unresolved


def inspect_bundle(manifest: str | Path) -> dict:
    """Inspect the actual mount, not the plan. Return individual errors and all measured paths."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

    path = Path(manifest).resolve()
    root = path.parent.parent
    data = json.loads(path.read_text())
    errors = []
    unverified = []
    listed = {r["path"]: r["sha256"] for r in data["files"]}
    actual = {
        f.relative_to(root).as_posix() for f in path.parent.rglob("*") if f.is_file() and f != path
    }
    if actual != set(listed):
        errors.append({"file_inventory": sorted(actual.symmetric_difference(listed))})
    for f in actual & set(listed):
        if (
            not (root / f).resolve().is_relative_to(path.parent)
            or sha256_file(root / f) != listed[f]
        ):
            errors.append({"invalid_digest_or_path": f})
    stages, arms, cameras, dependencies, dangling = {}, {}, {}, {}, []
    for name, scene in data["scenes"].items():
        scene_path = root / scene["usd"]
        mounts = json.loads((root / scene["mounts"]).read_text())["robots"]
        stages[name] = (scene_path, "/World")
        for robot, mount in mounts.items():
            robot_data = data["robots"][robot]
            stages[robot] = (root / robot_data["usd"], "/Robot")
            mounted = scene_path.parent / mount["usd"]
            stages[f"{name}/{robot}"] = (mounted, "/World")
            stage = Usd.Stage.Open(str(mounted))
            kin = json.loads((root / robot_data["kinematics"] / "robot.json").read_text())
            rig = json.loads((root / robot_data["calibration"] / "camera_rig.json").read_text())
            paths = json.loads(
                (root / robot_data["usd"]).with_name("collect_paths.json").read_text()
            )
            for side, arm in kin["arms"].items():
                arm_path = f"/World/Robot/{arm['prim']}"
                top = stage.GetPrimAtPath(arm_path)
                if not top:
                    errors.append({"missing_arm": arm_path})
                    continue
                prims = list(Usd.PrimRange(top))
                root_status, roots, unresolved = _inspect_articulation_roots(top)
                if unresolved:
                    unverified.append(
                        {
                            "mount": f"{name}/{robot}",
                            "arm": side,
                            "unresolved_root_schemas": unresolved,
                        }
                    )
                fingers = {}
                for rel in paths["arms"][side]["finger_rels"]:
                    p = stage.GetPrimAtPath("/World/Robot/" + rel)
                    authored = p.GetPrimTypeInfo().GetAppliedAPISchemas() if p else ()
                    fingers[rel] = {
                        "rigid": bool(p and p.HasAPI(UsdPhysics.RigidBodyAPI)),
                        "contact_report": "PhysxContactReportAPI" in authored,
                        "direct_child": bool(p and p.GetParent() == top),
                    }
                joints = [p for p in prims if p.IsA(UsdPhysics.Joint)]
                for p in joints:
                    for key in ("physics:body0", "physics:body1"):
                        for target in p.GetRelationship(key).GetTargets():
                            body = stage.GetPrimAtPath(target)
                            if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                                dangling.append([str(p.GetPath()), key, str(target)])
                arms[side] = {
                    "root_status": root_status,
                    "roots": roots,
                    "fingers": fingers,
                    "joints": len(joints),
                }
                if (
                    root_status == "FAIL"
                    or len(fingers) != RobotKinematicsFile.model_validate(kin).finger_count
                    or not all(all(f.values()) for f in fingers.values())
                    or not joints
                ):
                    errors.append({"arm_contract": side})
            cache = UsdGeom.XformCache()
            for key, cam in rig["cameras"].items():
                cam_path = cam["profiles"]["vga"]["prim_path"]
                p = stage.GetPrimAtPath(cam_path)
                if not p or not p.IsA(UsdGeom.Camera):
                    errors.append({"missing_camera": cam_path})
                    continue
                measured = np.array(cache.GetLocalToWorldTransform(p)).T @ OPTICAL_TO_USD
                delta = np.linalg.inv(cam["T_world_optical"]) @ measured
                angle = float(
                    np.rad2deg(np.arccos(np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1, 1)))
                )
                position = float(np.linalg.norm(delta[:3, 3]))
                cameras[key] = {
                    "path": cam_path,
                    "position_error_m": position,
                    "rotation_error_deg": angle,
                }
                if position > 1e-5 or angle > 0.05:
                    errors.append({"camera_transform": key})
            if len(cameras) != len(kin["arms"]) + 1:
                errors.append({"camera_count": len(cameras)})
    for bucket in ("objects", "containers"):
        for name, item in data[bucket].items():
            if item.get("constructor_only"):
                continue
            stages[name] = (root / item["usd"], f"/{name}")
            source = item.get("physics", {}).get("source")
            sources = list(source.values()) if isinstance(source, dict) else [source]
            if not sources or any(v not in ("measured", "prior") for v in sources):
                errors.append({"missing_physics_source": name})
    for key, (f, default) in stages.items():
        stage = Usd.Stage.Open(str(f))
        if not stage.GetDefaultPrim() or str(stage.GetDefaultPrim().GetPath()) != default:
            errors.append({"default_prim": key})
        if stage.GetCompositionErrors():
            errors.append(
                {"composition": key, "details": list(map(str, stage.GetCompositionErrors()))}
            )
        layers, assets, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(f)))
        external = sorted(
            str(x)
            for x in [*(layer.realPath for layer in layers), *assets]
            if x and not Path(str(x)).resolve().is_relative_to(path.parent)
        )
        dependencies[key] = {"missing": list(map(str, missing)), "external": external}
        if missing or external:
            errors.append({"dependencies": key})
    if dangling:
        errors.append({"invalid_joint_targets": len(dangling)})
    return {
        "profile": "collect_bundle_structure/v1",
        "status": "FAIL" if errors else ("UNVERIFIED" if unverified else "PASS"),
        "openusd_version": list(Usd.GetVersion()),
        "unverified": unverified,
        "manifest_sha256": sha256_file(path),
        "files": len(actual),
        "arms": arms,
        "cameras": cameras,
        "dependencies": dependencies,
        "invalid_joint_targets": dangling,
        "errors": errors,
    }
