"""Native PhysX measurements on the reconstructed engineering USD."""

import hashlib
import json
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.station_rig import sha256_file as digest
from r2s2r.real2sim.qc.reconstruction_checks import (
    ANGULAR_HZ,
    BASE_TRIALS,
    LEVER_ARM_M,
    LOCAL_SPEC,
    PROBE_MASS_G,
    PROBE_RADIUS_M,
    PROBE_TRIALS,
    WORKCELL_HZ,
    angular_error,
    angular_passed,
    probe_fit,
    trial_checks,
)
from r2s2r.real2sim.qc.reconstruction_composition import reference_model, require_physics_units
from r2s2r.real2sim.qc.reconstruction_usd import input_files

STANDARD_TABLE = Path(__file__).with_name("reconstruction_table.usda")


def containment_probe_fit(hull_m):
    """Check the necessary outer bounds for the station's sphere and rim criteria."""
    return probe_fit((1000 * np.ptp(hull_m, axis=0)).tolist())


def _interfaces():
    from omni.physx import get_physx_interface, get_physx_simulation_interface
    from pxr import UsdUtils

    return UsdUtils.StageCache.Get(), get_physx_simulation_interface(), get_physx_interface()


def state(phys, name):
    from scipy.spatial.transform import Rotation

    raw = phys.get_rigidbody_transformation(name)
    if not raw["ret_val"]:
        raise ValueError(f"PhysX has no rigid body {name}")
    return np.asarray(raw["position"]), Rotation.from_quat(raw["rotation"])


def _physics_reference(stage, path, source, prim_path=None):
    """Mount a source in station units, preserving the referenced prim's schema."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    source = str(Path(source).resolve(strict=True))
    asset = Usd.Stage.Open(source)
    require_physics_units(asset)
    selected = asset.GetDefaultPrim() if prim_path is None else asset.GetPrimAtPath(prim_path)
    if not selected or not selected.IsActive() or not selected.IsDefined():
        raise ValueError(f"{source}: cannot mount {prim_path or 'default prim'} at {path}")
    if not selected.GetParent().IsPseudoRoot():
        # An explicit impact subprim may inherit a binding from outside the mounted hierarchy.
        for node in Usd.PrimRange(selected, Usd.TraverseInstanceProxies()):
            if node.HasAPI(UsdPhysics.CollisionAPI):
                _, binding = UsdShade.MaterialBindingAPI(node).ComputeBoundMaterial("physics")
                if binding and not binding.GetPath().HasPrefix(selected.GetPath()):
                    raise ValueError(
                        f"Bind {binding.GetPath()} inside {selected.GetPath()} before mounting it"
                    )
        if not UsdGeom.Xformable(selected).GetResetXformStack():
            parent_matrix = UsdGeom.XformCache().GetParentToWorldTransform(selected)
            _require_rigid_transform(parent_matrix, selected.GetPath())
    prim = stage.OverridePrim(path)
    reference_model(selected, prim, source)
    return prim


def _require_rigid_transform(matrix, path):
    values = np.asarray(matrix)
    if (
        values.shape != (4, 4)
        or not np.isfinite(values).all()
        or not np.array_equal(values[:, 3], [0, 0, 0, 1])
    ):
        raise ValueError(f"Expected a finite affine USD transform for {path}")
    basis = values[:3, :3]
    if not np.allclose(basis.T @ basis, np.eye(3), rtol=0, atol=1e-6) or np.linalg.det(basis) <= 0:
        raise ValueError(f"Bake scale, shear or reflection into the geometry before posing {path}")


def _set_body_pose(prim, pose):
    """Replace a rigid world pose while keeping the collider's authored dimensions."""
    from pxr import UsdGeom

    xform = UsdGeom.Xformable(prim)
    _require_rigid_transform(xform.GetLocalTransformation(), prim.GetPath())
    _require_rigid_transform(pose, prim.GetPath())
    xform.MakeMatrixXform().Set(pose)


def _mount_workcell(stage, scene_path, support_prim):
    """Compose the fixture without overriding its root type and resolve its contact shapes."""
    from pxr import Usd, UsdGeom, UsdPhysics

    root = _physics_reference(stage, "/Workcell", scene_path)
    colliders = {
        str(prim.GetPath())
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        if prim.IsA(UsdGeom.Gprim)
        and prim.HasAPI(UsdPhysics.CollisionAPI)
        and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    }
    if support_prim is not None:
        if not isinstance(support_prim, str) or support_prim not in colliders:
            raise ValueError(f"support_prim must name an enabled workcell collider: {support_prim}")
        return {support_prim}
    if len(colliders) == 1:
        return colliders
    # Frozen fixtures may use several table shapes and additional surrounding geometry.
    named = {path for path in colliders if "table" in path.lower()}
    if named:
        return named
    raise ValueError("Workcell requires an enabled support collider; set support_prim if ambiguous")


def trial(entry, scene_path, table_z, usd, kind, offset=0.0, trial_lift_m=0.0):
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation

    cache, sim, phys = _interfaces()
    dt = 1 / WORKCELL_HZ
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    supports = _mount_workcell(stage, scene_path, entry.get("support_prim"))
    physics = UsdPhysics.Scene.Define(stage, "/Physics")
    physics.CreateGravityDirectionAttr((0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim()).CreateEnableGPUDynamicsAttr(False)
    target = _physics_reference(stage, "/Target", usd)
    if not target.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError("Referenced model lost its rigid body API")
    hull = np.asarray(entry["hull_m"], dtype=float)
    pose = np.array(entry["default_pose"], dtype=float)
    pose[2, 3] += trial_lift_m
    rx = Rotation.from_matrix(pose[:3, :3])
    if kind == "tilted_drop":
        rx = rx * Rotation.from_euler("y", 15, degrees=True)
        pose[:3, :3] = rx.as_matrix()
        pose[2, 3] = table_z + 0.12 - np.min(rx.apply(hull)[:, 2])
    _set_body_pose(target, Gf.Matrix4d(*pose.T.ravel()))
    PhysxSchema.PhysxContactReportAPI.Apply(target).CreateThresholdAttr(0)
    start_gap = (np.min(rx.apply(hull)[:, 2]) + pose[2, 3] - table_z) * 1000
    radius = PROBE_RADIUS_M
    if kind == "containment":
        sphere = UsdGeom.Sphere.Define(stage, "/Probe")
        sphere.CreateRadiusAttr(radius)
        extent = np.ptp(hull, axis=0)
        start = rx.apply([offset * extent[0], 0, hull[:, 2].max() + 0.05 + radius]) + pose[:3, 3]
        sphere.AddTranslateOp().Set(Gf.Vec3d(*start))
        probe = sphere.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(probe)
        UsdPhysics.CollisionAPI.Apply(probe)
        UsdPhysics.MassAPI.Apply(probe).CreateMassAttr(PROBE_MASS_G / 1000)
        PhysxSchema.PhysxContactReportAPI.Apply(probe).CreateThresholdAttr(0)
    contacts = set()
    probe_table_separation = []

    def contact(headers, data):
        for h in headers:
            if h.num_contact_data:
                pair = tuple(
                    sorted(
                        str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0, h.collider1)
                    )
                )
                if any(s.startswith(("/Target", "/Probe")) for s in pair):
                    contacts.add(pair)
                if "/Probe" in pair and not supports.isdisjoint(pair):
                    for index in range(
                        h.contact_data_offset,
                        h.contact_data_offset + h.num_contact_data,
                    ):
                        probe_table_separation.append(1000 * float(data[index].separation))

    sub = sim.subscribe_contact_report_events(contact)
    sid = cache.Insert(stage)
    if not sim.attach_stage(sid.ToLongInt()):
        cache.Erase(sid)
        raise ValueError("Cannot attach stage")
    pos_tail, rot_tail, probe_tail, gap_tail = [], [], [], []
    min_gap = float("inf")
    minimum_probe_table_gap = float("inf")
    probe_four_seconds = []
    steps = 1440 if kind == "containment" else 480
    try:
        for i in range(steps):
            sim.simulate(dt, i * dt)
            sim.fetch_results()
            pos, rot = state(phys, "/Target")
            gap = (np.min(hull @ rot.as_matrix()[2, :]) + pos[2] - table_z) * 1000
            min_gap = min(gap, min_gap)
            if kind == "containment":
                point, _ = state(phys, "/Probe")
                minimum_probe_table_gap = min(
                    minimum_probe_table_gap, (point[2] - radius - table_z) * 1000
                )
                if 420 <= i < 480:
                    probe_four_seconds.append(rot.inv().apply(point - pos))
            if i >= steps - 60:
                pos_tail.append(pos)
                rot_tail.append(rot.as_quat())
                gap_tail.append(float(gap))
                if kind == "containment":
                    probe_tail.append(rot.inv().apply(point - pos))
        drift = float(np.max(np.linalg.norm(np.array(pos_tail) - pos_tail[-1], axis=1)) * 1000)
        turn = float(
            np.max(
                np.degrees(2 * np.arccos(np.clip(np.abs(np.array(rot_tail) @ rot_tail[-1]), 0, 1)))
            )
        )
        tilt = float(np.degrees(np.arccos(np.clip(rot.as_matrix()[2, 2], -1, 1))))

        details = {}
        if probe_tail:
            local = np.array(probe_tail)
            lo, hi = hull.min(0), hull.max(0)
            margin = np.minimum(hi - (local + radius), (local - radius) - lo)
            drift4 = float(
                1000
                * np.max(
                    np.linalg.norm(np.array(probe_four_seconds) - probe_four_seconds[-1], axis=1)
                )
            )
            details = {
                "probe_diameter_mm": 2000 * radius,
                "probe_mass_g": PROBE_MASS_G,
                "probe_start_offset_fraction": offset,
                "probe_min_enclosure_margin_mm": float(1000 * margin.min()),
                "probe_min_rim_clearance_mm": float(1000 * (hi[2] - radius - local[:, 2]).min()),
                "probe_tail_drift_at_4s_mm": drift4,
                "probe_settled_at_4s": drift4 <= 1,
                "probe_tail_drift_at_12s_mm": float(
                    1000 * np.max(np.linalg.norm(local - local[-1], axis=1))
                ),
                "min_geometric_probe_table_clearance_mm": float(minimum_probe_table_gap),
                "min_reported_probe_table_separation_mm": min(probe_table_separation, default=None),
                "probe_final_center_local_mm": (local[-1] * 1000).tolist(),
            }
        result = dict(
            trial=kind,
            duration_s=steps * dt,
            start_support_gap_mm=float(start_gap),
            tail_drift_mm=drift,
            tail_rotation_deg=turn,
            tail_max_abs_gap_mm=max(map(abs, gap_tail)),
            final_tilt_deg=tilt,
            end_gap_mm=gap_tail[-1],
            min_gap_mm=float(min_gap),
            support_colliders=sorted(supports),
            contacts=[list(pair) for pair in sorted(contacts)],
            **details,
        )
        checks = trial_checks(result)
        return dict(result, checks=checks, passed=all(checks.values()))
    finally:
        sim.detach_stage()
        cache.Erase(sid)
        del sub


def angular_trial(usd):
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics

    cache, sim, phys = _interfaces()
    dt = 1 / ANGULAR_HZ
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    scene = UsdPhysics.Scene.Define(stage, "/Scene")
    scene.CreateGravityMagnitudeAttr(0)
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateEnableGPUDynamicsAttr(False)
    for i in range(3):
        p = _physics_reference(stage, "/B" + str(i), usd)
        _set_body_pose(p, Gf.Matrix4d().SetTranslate((i * 0.5, 0, 0)))
    mass = UsdPhysics.MassAPI(p)
    com = np.array(mass.GetCenterOfMassAttr().Get(), dtype=float)
    # Gf matrices use row vectors; use columns for conventional I=R D R^T.
    rot = np.array(Gf.Matrix3d(Gf.Quatd(mass.GetPrincipalAxesAttr().Get()))).T
    tensor = rot @ np.diag(mass.GetDiagonalInertiaAttr().Get()) @ rot.T
    mass_kg = mass.GetMassAttr().Get()
    sid = cache.Insert(stage)
    if not sim.attach_stage(sid.ToLongInt()):
        cache.Erase(sid)
        raise ValueError("PhysX could not attach the stage")
    try:
        sim.simulate(dt, 0)
        sim.fetch_results()
        expected = []
        for i in range(3):
            unit = np.eye(3)[i]
            torque = 1 / np.linalg.norm(np.linalg.solve(tensor, unit))
            r = LEVER_ARM_M * np.eye(3)[(i + 1) % 3]
            impulse = (torque / LEVER_ARM_M) * np.eye(3)[(i + 2) % 3]
            start = com + np.array([i * 0.5, 0.0, 0.0])
            path = "/B" + str(i)
            before = phys.get_rigidbody_transformation(path)
            if not before["ret_val"] or not np.allclose(
                np.abs(before["rotation"]), [0, 0, 0, 1], atol=1e-6
            ):
                raise ValueError(f"Unexpected initial rigid pose for {path}")
            sim.apply_force_at_pos(
                sid.ToLongInt(),
                PhysicsSchemaTools.sdfPathToInt(path),
                tuple(impulse),
                tuple(start + r),
                "Impulse",
            )
            expected.append(
                (
                    np.linalg.solve(tensor, np.cross(r, impulse)),
                    impulse / mass_kg,
                    start,
                )
            )
        sim.simulate(dt, dt)
        sim.fetch_results()
        results = []
        for i, (omega, velocity, start) in enumerate(expected):
            st = phys.get_rigidbody_transformation("/B" + str(i))
            if not st["ret_val"]:
                raise ValueError("Missing angular response body")
            q = np.array(st["rotation"], dtype=float)
            if q[3] < 0:
                q = -q
            xyz = q[:3]
            n = np.linalg.norm(xyz)
            measured = xyz * (2 * np.arctan2(n, q[3]) / (max(n, 1e-15) * dt))
            rotated = com + 2 * np.cross(xyz, np.cross(xyz, com) + q[3] * com)
            move = np.array(st["position"]) + rotated - start
            result = {
                "axis": "xyz"[i],
                "expected_rad_s": omega.tolist(),
                "observed_rad_s": measured.tolist(),
                "com_displacement_error_um": float(np.linalg.norm(move - velocity * dt) * 1e6),
            }
            result["angular_error_fraction"] = angular_error(result)
            result["passed"] = angular_passed(result)
            results.append(result)
        return results
    finally:
        sim.detach_stage()
        cache.Erase(sid)


def local(asset_id, usd, workcell, container=False):
    usd, workcell = Path(usd), Path(workcell)
    spec_bytes = workcell.read_bytes()
    spec = json.loads(spec_bytes)
    pose = np.asarray(spec["default_pose"], dtype=float)
    hull = np.asarray(spec["hull_m"], dtype=float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1)
        or hull.ndim != 2
        or hull.shape[1] != 3
        or len(hull) < 4
        or not np.isfinite(hull).all()
        or not np.isfinite(spec["table_top_z_m"])
    ):
        raise ValueError("Workcell needs a finite rigid pose, 3-D hull and table height")
    if "scene" in spec:
        scene = (workcell.parent / spec["scene"]).resolve(strict=True)
    else:
        if spec["table_top_z_m"] != 0:
            raise ValueError(
                "The standard table has table_top_z_m = 0; supply a scene for other heights"
            )
        scene = STANDARD_TABLE
    models, workcell_layers = input_files(usd), input_files(scene)
    tasks = BASE_TRIALS + (PROBE_TRIALS if container else ())
    trials = [
        trial(spec, scene, spec["table_top_z_m"], usd, kind, offset) for kind, offset in tasks
    ]
    angular = angular_trial(usd)
    if (
        models != input_files(usd)
        or workcell_layers != input_files(scene)
        or spec_bytes != workcell.read_bytes()
    ):
        raise ValueError("Physics inputs changed during simulation")
    return {
        "spec": LOCAL_SPEC,
        "asset_id": asset_id,
        "usd_sha256": models[usd.name],
        "input_files": models,
        "workcell_sha256": hashlib.sha256(spec_bytes).hexdigest(),
        "scene_files": workcell_layers,
        "workcell_hz": WORKCELL_HZ,
        "angular_hz": ANGULAR_HZ,
        "lever_arm_m": LEVER_ARM_M,
        "container": container,
        **({"containment_probe_fit": containment_probe_fit(hull)} if container else {}),
        "trials": trials,
        "angular_response": angular,
        "status": "PASS" if all(row["passed"] for row in [*trials, *angular]) else "FAIL",
    }


def load_scene(path):
    payload = path.read_bytes()
    scene = json.loads(payload)
    declared = scene.get("scene_sha256")
    if declared is None:
        scene["scene_sha256"] = hashlib.sha256(payload).hexdigest()
        return scene
    original = path.with_suffix(".json")
    if not original.is_file():
        raise ValueError(f"Projected scene requires the original document: {original.name}")
    data = original.read_bytes()
    if hashlib.sha256(data).hexdigest() != declared:
        raise ValueError("Original scene digest differs from the projected input")
    expected = json.loads(data)
    for body in expected["bodies"]:
        body.pop("hulls", None)
    expected["scene_sha256"] = declared
    if expected != scene:
        raise ValueError("Projected input differs from the frozen scene")
    return scene


def _impact_pose(body):
    """Convert the scene's column-vector rotation to a USD row-vector transform."""
    from pxr import Gf

    rotation = np.asarray(body["rotation"], dtype=float)
    position = np.asarray(body["pos"], dtype=float)
    if rotation.shape != (3, 3) or position.shape != (3,):
        raise ValueError("An impact body needs a 3x3 rotation and a 3-vector position")
    transform = np.eye(4)
    transform[:3, :3] = rotation.T
    transform[3, :3] = position
    return Gf.Matrix4d(*transform.ravel())


def _striker(stage, start, direction, push):
    from pxr import UsdGeom

    if np.shape(start) != (3,) or not np.isfinite(start).all():
        raise ValueError("Expected a finite 3-vector for the striker position")
    if push:
        shape = UsdGeom.Cube.Define(stage, "/Striker")
        shape.CreateSizeAttr(1)
        shape.AddTranslateOp().Set(tuple(start))
        shape.AddRotateZOp().Set(float(np.degrees(np.arctan2(direction[1], direction[0]))))
        shape.AddScaleOp().Set((0.018, 0.12, 0.045))
    else:
        shape = UsdGeom.Sphere.Define(stage, "/Striker")
        shape.CreateRadiusAttr(0.015)
        shape.AddTranslateOp().Set(tuple(start))
    return shape


def _push_force(direction, start, position, previous, elapsed, dt):
    """Track travel along the declared push axis, ignoring lateral drift."""
    xy = np.asarray(position)[:2]
    travel = (xy - start[:2]) @ direction
    speed = 0 if previous is None else (xy - previous[:2]) @ direction / dt
    target = min(0.18, elapsed * 0.13)
    force = np.clip(580 * (target - travel) - 28 * speed, -28, 28)
    return (float(force * direction[0]), float(force * direction[1]), 0.0)


def impact(scene, assets):
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    cache, sim, phys = _interfaces()
    source = Path(scene)
    s = load_scene(source)
    if (
        not all(np.isfinite(s[k]) and s[k] > 0 for k in ("fps", "dt", "striker_mass"))
        or s["dt"] * s["fps"] > 1
        or not isinstance(s["steps"], int)
        or s["steps"] <= 0
        or not isinstance(s["launch_step"], int)
        or not 0 <= s["launch_step"] < s["steps"]
    ):
        raise ValueError("Specify positive impact timing and a launch step inside the trial")
    assets = Path(assets).resolve(strict=True)
    direction = np.asarray(s.get("striker_direction_xy", [1, 0]), dtype=float)
    if direction.shape != (2,) or not np.isclose(np.linalg.norm(direction), 1, rtol=0, atol=1e-8):
        raise ValueError("Expected a horizontal unit impact direction")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    scene = UsdPhysics.Scene.Define(stage, "/Scene")
    scene.CreateGravityMagnitudeAttr(9.81)
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateEnableGPUDynamicsAttr(False)
    cube = UsdGeom.Cube.Define(stage, "/Table")
    cube.CreateSizeAttr(1)
    cube.AddTranslateOp().Set((0, 0, -0.025))
    cube.AddScaleOp().Set((2, 2, 0.05))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    push = s.get("action") == "push"
    striker = _striker(stage, s["striker_pos"], direction, push)
    UsdPhysics.RigidBodyAPI.Apply(striker.GetPrim())
    UsdPhysics.MassAPI.Apply(striker.GetPrim()).CreateMassAttr(s["striker_mass"])
    UsdPhysics.CollisionAPI.Apply(striker.GetPrim())
    PhysxSchema.PhysxContactReportAPI.Apply(striker.GetPrim()).CreateThresholdAttr(0)
    for obj in [cube, striker]:
        mat = UsdPhysics.MaterialAPI.Apply(stage.DefinePrim("/Contact", "Material"))
        mat.CreateDynamicFrictionAttr(0.33)
        mat.CreateStaticFrictionAttr(0.46)
        mat.CreateRestitutionAttr(0.035)

        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(
            UsdShade.Material(mat.GetPrim()), materialPurpose="physics"
        )
        col = PhysxSchema.PhysxCollisionAPI.Apply(obj.GetPrim())
        col.CreateContactOffsetAttr(0.00035)
        col.CreateRestOffsetAttr(0)
    paths = []
    snapshots = {}
    for i, p in enumerate(s["bodies"]):
        path = "/B" + str(i)
        paths.append(path)
        aid = p["aid"]
        folder = assets / aid
        folder = folder.resolve(strict=True)
        folder.relative_to(assets)
        dependencies = s["dependencies"][aid]
        if "asset.usdc" not in dependencies:
            raise ValueError(f"Missing engineering USD digest for {aid}")
        entry = folder / "asset.usdc"
        actual = input_files(entry)
        if any(dependencies.get(key) != value for key, value in actual.items()):
            raise ValueError(f"Impact scene omits or changes dependencies of {aid}")
        snapshots[entry] = actual
        for name, expected in dependencies.items():
            dependency = (folder / name).resolve(strict=True)
            dependency.relative_to(folder)
            if digest(dependency) != expected:
                raise ValueError(f"Changed impact dependency for {aid}: {name}")
        obj = _physics_reference(stage, path, entry, p["prim"])
        _set_body_pose(obj, _impact_pose(p))
    body_indices = {path: i + 1 for i, path in enumerate(paths)}
    contacts = set()
    step = -1

    def after_contact(headers, data):
        if step < s["launch_step"]:
            return
        for header in headers:
            if not header.num_contact_data:
                continue
            first, second = (
                str(PhysicsSchemaTools.intToSdfPath(actor))
                for actor in (header.actor0, header.actor1)
            )
            if first == "/Striker" and second in body_indices:
                contacts.add(body_indices[second])
            elif second == "/Striker" and first in body_indices:
                contacts.add(body_indices[first])

    subscription = sim.subscribe_contact_report_events(after_contact)
    paths.append("/Striker")
    sid = cache.Insert(stage)
    if not sim.attach_stage(sid.ToLongInt()):
        cache.Erase(sid)
        raise ValueError("PhysX could not attach impact stage")

    def frame():
        poses = []
        for path in paths:
            state = phys.get_rigidbody_transformation(path)
            if not state["ret_val"]:
                raise ValueError(f"Missing rigid body {path}")
            poses.append([*state["position"], *state["rotation"]])
        return poses

    try:
        frames = []
        previous = None
        for step in range(s["steps"]):
            if push and step >= s["launch_step"]:
                pos = tuple(phys.get_rigidbody_transformation("/Striker")["position"])
                elapsed = (step - s["launch_step"]) * s["dt"]
                force = _push_force(direction, s["striker_pos"], pos, previous, elapsed, s["dt"])
                previous = pos
                sim.apply_force_at_pos(
                    sid.ToLongInt(),
                    PhysicsSchemaTools.sdfPathToInt("/Striker"),
                    force,
                    pos,
                    "Force",
                )
            elif step == s["launch_step"] and s.get("action") != "inverted":
                pos = phys.get_rigidbody_transformation("/Striker")["position"]
                sim.apply_force_at_pos(
                    sid.ToLongInt(),
                    PhysicsSchemaTools.sdfPathToInt("/Striker"),
                    (*map(float, direction * s["striker_mass"] * s["striker_velocity"]), 0.0),
                    tuple(pos),
                    "Impulse",
                )
            sim.simulate(s["dt"], step * s["dt"])
            sim.fetch_results()
            if step == 0 or (step + 1) % round(1 / (s["fps"] * s["dt"])) == 0:
                frames.append(frame())
        if load_scene(source) != s or any(
            input_files(path) != value for path, value in snapshots.items()
        ):
            raise ValueError("Impact scene changed during simulation")
        return {
            "scene_sha256": s["scene_sha256"],
            "spec": "r2s2r.reconstruction.impact/v1",
            "status": "PASS" if contacts else "FAIL",
            "hit_assets": sorted({s["bodies"][i - 1]["aid"] for i in contacts}),
            "frames": frames,
            "striker_contacts": sorted(contacts),
            "first_frame_s": s["dt"],
            "dependencies": s["dependencies"],
        }
    finally:
        sim.detach_stage()
        cache.Erase(sid)
        del subscription
