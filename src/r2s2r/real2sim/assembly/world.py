"""The world of one episode: the station layer plus the task's objects at their start poses.

A task file (``r2s2r.world_task/v0``) lists the objects of a recorded task: for each the asset
folder (``r2s2r.real2sim.importers.object_asset``), how it is found in RGB (a cue) and whether its
size is fitted, then the numbers the grasp detection and the audit use. Nothing here knows which
objects a task has. ``compose`` writes ``objects.usda`` (references to the assets at the
registered poses, and whatever physics an asset lacks) and ``world.usda`` (objects over station),
and on request the small-perturbation variants of the robustness check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from r2s2r.real2sim.assembly.silhouette import Cue
from r2s2r.real2sim.importers import object_asset
from r2s2r.real2sim.importers.station_rig import relative
from r2s2r.real2sim.importers.usd_reference import mount_object

TASK_SPEC = "r2s2r.world_task/v0"
# When a gripper counts as closing on, and as holding, an object (openings in metres).
GRASP_DEFAULTS = {
    "closing_below_m": 0.045,  # the command drops below this: the jaw closes on something
    "plateau_drop_m": 0.002,  # the closing starts where the command leaves its open plateau
    "hold_opening_m": [0.030, 0.058],  # measured opening while an object is held
    "hold_command_gap_m": 0.004,  # ... and the command asks for at least this much less
    "hold_min_s": 0.3,
    "hold_merge_s": 0.15,
    "support_radius_m": 0.035,  # released this close to another object: placed onto it
}
# Thresholds of the replay audit (millimetres unless named otherwise). Never relax one to make a
# replay pass; change it only with a reason that holds for every episode.
AUDIT_DEFAULTS = {
    "settle_drift_mm": 0.5,
    "hold_fraction": 0.5,
    "real_lift_gate_mm": 30.0,
    "lift_mm": 25.0,
    "stack_level_mm": 12.0,
    "stack_offset_mm": 15.0,
    "tilt_deg": 10.0,
    "never_held_mm": 10.0,
    "max_speed_m_s": 2.0,
    "sink_mm": 2.0,
    "joint_rmse_deg": 3.0,
    "fingertip_below_table_mm": 1.0,
}
# The robustness check, fixed before any result: per object 2 mm in a random direction and a
# random turn within 2 deg (four seeds), friction and mass 25 % down and up, half the step.
VARIANTS = {
    **{f"pose{seed}": {"kind": "pose", "seed": seed} for seed in (1, 2, 3, 4)},
    "mu-25": {"kind": "friction", "scale": 0.75},
    "mu+25": {"kind": "friction", "scale": 1.25},
    "m-25": {"kind": "mass", "scale": 0.75},
    "m+25": {"kind": "mass", "scale": 1.25},
    "half_step": {"kind": "physics_hz", "scale": 2.0},
}


@dataclass(frozen=True)
class WorldObject:
    name: str
    folder: Path
    record: dict
    hull: np.ndarray
    period_deg: float  # the object looks the same after a turn by this much about its z axis
    cue: Cue | None
    fit_scale: bool

    @property
    def period(self) -> float:
        return float(np.radians(self.period_deg))


class Task:
    """A task file with its objects' asset records loaded."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("spec") != TASK_SPEC:
            raise ValueError(f"{path}: expected spec {TASK_SPEC}, found {data.get('spec')!r}")
        self.final_state = data.get("final_state", "single_stack")
        self.grasp = {**GRASP_DEFAULTS, **data.get("grasp", {})}
        self.audit = {**AUDIT_DEFAULTS, **data.get("audit", {})}
        unknown = (set(data.get("grasp", {})) - set(GRASP_DEFAULTS)) | (
            set(data.get("audit", {})) - set(AUDIT_DEFAULTS)
        )
        if unknown:
            raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
        self.objects: dict[str, WorldObject] = {}
        for name, entry in data["objects"].items():
            folder = (self.path.parent / entry["asset"]).resolve()
            record = object_asset.load(folder)
            cue = Cue(entry["cue"], self.path.parent) if "cue" in entry else None
            self.objects[name] = WorldObject(
                name,
                folder,
                record,
                np.array(record["hull_m"], float),
                float(record["yaw_symmetry_deg"]),
                cue,
                bool(entry.get("fit_scale", False)),
            )


def perturbed(final: dict[str, dict], seed: int) -> tuple[dict[str, dict], dict[str, dict]]:
    """Every object's start pose moved 2 mm in its own random direction and turned by a random
    angle within 2 deg; objects are drawn in their order, so a seed means the same everywhere."""
    rng = np.random.default_rng(seed)
    moved, detail = {}, {}
    for name, pose in final.items():
        angle, turn = rng.uniform(0, 2 * np.pi), rng.uniform(-2.0, 2.0)
        shift = 0.002 * np.array([np.cos(angle), np.sin(angle)])
        moved[name] = {
            **pose,
            "x": pose["x"] + shift[0],
            "y": pose["y"] + shift[1],
            "yaw_deg": pose["yaw_deg"] + turn,
        }
        detail[name] = {
            "dxy_mm": (1000 * shift).round(3).tolist(),
            "dyaw_deg": round(float(turn), 3),
        }
    return moved, detail


def compose(station: str, task: str, poses: str, out_dir: str, variants: bool = False) -> dict:
    """Write the episode's world into ``out_dir``: ``objects.usda``, ``world.usda`` and
    ``world.json``; with ``variants`` also ``world_<variant>.usda``, the override layers under
    ``variants/`` and the perturbed start poses ``poses_<variant>.json``. Runs where OpenUSD's
    Python is available (Isaac Sim's Python)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdSemantics, UsdShade

    out, station_path = Path(out_dir), Path(station)
    out.mkdir(parents=True, exist_ok=True)
    station_record = json.loads(station_path.read_text(encoding="utf-8"))
    objects = Task(task).objects
    start = json.loads(Path(poses).read_text(encoding="utf-8"))
    final = {name: start["objects"][name]["final"] for name in objects}

    def new_stage(path: Path, sublayers: list[str] | None = None):
        stage = Usd.Stage.CreateNew(str(path))
        if sublayers:
            stage.GetRootLayer().subLayerPaths = sublayers
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = (
            stage.DefinePrim("/World")
            if sublayers
            else UsdGeom.Xform.Define(stage, "/World").GetPrim()
        )
        stage.SetDefaultPrim(root)
        return stage

    def world_file(path: Path, sublayers: list[str]) -> int:
        """A world that only stacks layers; returns its number of composition errors."""
        stage = new_stage(path, sublayers)  # kept until its layer is saved
        stage.GetRootLayer().Save()
        return len(Usd.Stage.Open(str(path)).GetCompositionErrors())

    def turn(yaw_deg: float):
        half = np.radians(yaw_deg) / 2
        return Gf.Quatd(float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))

    layer, physics = new_stage(out / "objects.usda"), {}
    for name, item in objects.items():
        source = item.folder / item.record["usd"]
        prim = mount_object(
            layer, f"/World/Objects/{name}", Usd.Stage.Open(str(source)), relative(source, out)
        )
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()  # the pose below replaces whatever transform the asset's root has
        xform.AddTranslateOp().Set(Gf.Vec3d(final[name]["x"], final[name]["y"], final[name]["z"]))
        xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(turn(final[name]["yaw_deg"]))
        UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr().Set([name])
        # What the asset does not author comes from its record, in this layer only.
        values, added = item.record["physics"], []
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI.Apply(prim)
            added.append("rigid body")
        if not (prim.HasAPI(UsdPhysics.MassAPI) and UsdPhysics.MassAPI(prim).GetMassAttr().Get()):
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(values["mass_kg"]))
            added.append("mass")
        shapes, colliders = object_asset.geometry(prim)
        if not colliders:
            mode = item.record.get("collider_mode", "convexHull")
            for shape in shapes:
                UsdPhysics.CollisionAPI.Apply(shape)
                if shape.IsA(UsdGeom.Mesh):
                    UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr(mode)
                    if mode == "convexDecomposition":
                        shape.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
                        shape.CreateAttribute(
                            "physxConvexDecompositionCollision:maxConvexHulls",
                            Sdf.ValueTypeNames.Int,
                        ).Set(64)
                        shape.CreateAttribute(
                            "physxConvexDecompositionCollision:hullVertexLimit",
                            Sdf.ValueTypeNames.Int,
                        ).Set(64)
                        shape.CreateAttribute(
                            "physxConvexDecompositionCollision:voxelResolution",
                            Sdf.ValueTypeNames.Int,
                        ).Set(1000000)
                        shape.CreateAttribute(
                            "physxConvexDecompositionCollision:shrinkWrap",
                            Sdf.ValueTypeNames.Bool,
                        ).Set(True)
            added.append(f"{mode} colliders")
        material = object_asset.physics_material(colliders or shapes)
        if material is None:
            made = UsdShade.Material.Define(layer, f"/World/Objects/{name}/ScenePhysics")
            api = UsdPhysics.MaterialAPI.Apply(made.GetPrim())
            api.CreateStaticFrictionAttr(float(values["static_friction"]))
            api.CreateDynamicFrictionAttr(float(values["dynamic_friction"]))
            api.CreateRestitutionAttr(float(values["restitution"]))
            binding = UsdShade.MaterialBindingAPI.Apply(prim)
            binding.Bind(made, UsdShade.Tokens.weakerThanDescendants, "physics")
            material = made.GetPrim()
            added.append("friction material")
        # Offline USD can compose the authored token without loading the PhysX schema plugin.
        if "PhysxContactReportAPI" not in prim.GetPrimTypeInfo().GetAppliedAPISchemas():
            prim.AddAppliedSchema("PhysxContactReportAPI")
            prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
            added.append("contact report")
        physics[name] = {
            "prim": str(prim.GetPath()),
            "material": str(material.GetPath()),
            "mass_kg": float(UsdPhysics.MassAPI(prim).GetMassAttr().Get()),
            "static_friction": float(
                UsdPhysics.MaterialAPI(material).GetStaticFrictionAttr().Get()
            ),
            "dynamic_friction": float(
                UsdPhysics.MaterialAPI(material).GetDynamicFrictionAttr().Get()
            ),
            "added_in_world_layer": added,
        }
    layer.GetRootLayer().Save()
    station_usd = relative(station_path.with_name(station_record["usd"]), out)
    world_file(out / "world.usda", ["./objects.usda", station_usd])
    errors = [str(e) for e in Usd.Stage.Open(str(out / "world.usda")).GetCompositionErrors()]
    record = {
        "world": "world.usda",
        "station": relative(station_path, out),
        "task": relative(task, out),
        "poses": relative(poses, out),
        "objects": physics,
        "composition_errors": errors,
        "variants": {},
    }
    for name, variant in VARIANTS.items() if variants else ():
        entry = {**variant, "world": "world.usda", "poses": record["poses"], "detail": {}}
        if variant["kind"] != "physics_hz":
            (out / "variants").mkdir(exist_ok=True)
            over = Usd.Stage.Open(Sdf.Layer.CreateNew(str(out / "variants" / f"{name}.usda")))
            if variant["kind"] == "pose":
                moved, entry["detail"] = perturbed(final, variant["seed"])
                for key, pose in moved.items():
                    prim = over.OverridePrim(f"/World/Objects/{key}")
                    spot = Gf.Vec3d(pose["x"], pose["y"], pose["z"])
                    prim.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set(spot)
                    prim.CreateAttribute("xformOp:orient", Sdf.ValueTypeNames.Quatd).Set(
                        turn(pose["yaw_deg"])
                    )
                shifted = json.loads(json.dumps(start))
                for key, pose in moved.items():
                    shifted["objects"][key]["final"] = pose
                shifted["variant"] = {"name": name, **variant, "detail": entry["detail"]}
                entry["poses"] = f"poses_{name}.json"
                (out / entry["poses"]).write_text(
                    json.dumps(shifted, indent=1) + "\n", encoding="utf-8"
                )
            for key, values in physics.items():
                if variant["kind"] == "friction":
                    prim = over.OverridePrim(values["material"])
                    for attribute in ("static_friction", "dynamic_friction"):
                        value = float(values[attribute] * variant["scale"])
                        usd_name = (
                            "physics:staticFriction"
                            if attribute.startswith("static")
                            else "physics:dynamicFriction"
                        )
                        prim.CreateAttribute(usd_name, Sdf.ValueTypeNames.Float).Set(value)
                        entry["detail"].setdefault(key, {})[attribute] = round(value, 4)
                elif variant["kind"] == "mass":
                    value = float(values["mass_kg"] * variant["scale"])
                    over.OverridePrim(values["prim"]).CreateAttribute(
                        "physics:mass", Sdf.ValueTypeNames.Float
                    ).Set(value)
                    entry["detail"][key] = {"mass_kg": round(value, 4)}
            over.GetRootLayer().Save()
            entry["world"] = f"world_{name}.usda"
            layers = [f"./variants/{name}.usda", "./world.usda"]
            entry["composition_errors"] = world_file(out / entry["world"], layers)
        record["variants"][name] = entry
    (out / "world.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record
