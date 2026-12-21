"""The station layer of a world: the robots at their calibrated bases, the calibrated cameras
and the table.

``describe`` merges a station calibration (``r2s2r.real2sim.importers.station_rig``), the robot
descriptions and the station's simulation config into one record, ``station.json``
(``r2s2r.world_station/v0``): everything the later steps read. ``author`` writes the OpenUSD layer
from that record (it needs OpenUSD's Python, which Isaac Sim provides).

Physics and looks are kept apart. The only physical values written onto a robot are the
position-drive stiffness and damping of its joints. The config may also say how the robot's
visual materials look (``robot.looks``): those are overrides of surface inputs in this layer; the
robot's own files, its kinematics, geometry, colliders and masses stay as imported.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.robot_description import Arm, Description
from r2s2r.real2sim.importers.station_rig import Rig, relative, sha256_file

STATION_SPEC = "r2s2r.world_station/v0"
# Optical frame (x right, y down, z forward) to a USD camera (x right, y up, looking along -z).
OPTICAL_TO_USD = np.diag([1.0, -1.0, -1.0, 1.0])
TABLE_DEFAULTS = {
    "z_m": 0.0,
    "size_m": [2.0, 2.0],
    "thickness_m": 0.025,
    "floor_drop_m": 0.74,
    "static_friction": 0.9,
    "dynamic_friction": 0.8,
    "restitution": 0.0,
}
LIGHT_DEFAULTS = {"dome": 300.0, "panel": 1500.0}
SURROUNDINGS_DEFAULTS = {"floor_rgb": [0.2, 0.2, 0.2], "panels": []}
# What a look rule may set, and the input of a preview surface it goes to.
LOOK_INPUTS = {"diffuse": "diffuseColor", "roughness": "roughness", "metallic": "metallic"}


def bases_frame(bases: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The frame the arm bases define on the table plane, which a table bolted to the arms keeps
    whatever frame a calibration session chose: the origin midway between the bases, x along the
    line of the bases from the first arm to the last (the world's x for a single arm), y a
    quarter turn counter-clockwise from x seen from above. Origin, x and y in the world frame."""
    points = np.array([pose[:2, 3] for pose in bases.values()])
    along = points[-1] - points[0] if len(points) > 1 else np.array([1.0, 0.0])
    x = along / np.linalg.norm(along) if np.linalg.norm(along) > 1e-9 else np.array([1.0, 0.0])
    return points.mean(axis=0), x, np.array([-x[1], x[0]])


def canonical_frame(
    bases: dict[str, np.ndarray],
    table_z: float = 0.0,
    origin_in_bases_m: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Rigid ``T_canonical_world`` (4x4): maps points from the calibration world frame into a
    repeatable station frame anchored to the arm bases (x from first arm to last, y forward on the
    table, z up with the table plane at z = 0, origin at ``origin_in_bases_m`` in ``bases_frame``).
    """
    origin, x, y = bases_frame(bases)
    dx, dy = float(origin_in_bases_m[0]), float(origin_in_bases_m[1])
    world_origin = np.array([*(origin + dx * x + dy * y), float(table_z)], float)
    world_from_canonical = np.eye(4)
    world_from_canonical[:2, 0] = x
    world_from_canonical[:2, 1] = y
    world_from_canonical[:3, 3] = world_origin
    return np.linalg.inv(world_from_canonical)


def in_world(points, frame: str, bases: dict[str, np.ndarray]) -> list[list[float]]:
    """Points on the table plane, given in ``frame`` ("world" or "bases"), in the world frame."""
    points = np.asarray(points, float).reshape(-1, 2)
    if frame == "bases":
        origin, x, y = bases_frame(bases)
        points = origin + points[:, :1] * x + points[:, 1:] * y
    elif frame != "world":
        raise ValueError(f"table frame: 'world' or 'bases', not {frame!r}")
    return points.tolist()


def table_corners(bases: dict[str, np.ndarray], size) -> list[list[float]]:
    """A table rectangle centred between the arm bases: its first side runs along the line of
    the bases (the x axis for a single arm). Four corners, counter-clockwise seen from above; a
    texture's top edge runs from the first to the second."""
    a, b = size[0] / 2, size[1] / 2
    return in_world([[-a, -b], [a, -b], [a, b], [-a, b]], "bases", bases)


def look_rules(rules) -> list[dict]:
    """The robot looks of a simulation config, checked. A rule selects visual materials of the
    robot with ``material`` (a pattern for the material's name) and ``prim`` (a pattern for the
    material's path below the robot) and gives at least one of ``diffuse`` (linear RGB),
    ``roughness`` and ``metallic``, each within 0..1."""
    checked = []
    for rule in rules:
        unknown = sorted(set(rule) - {"material", "prim", "notes", *LOOK_INPUTS})
        values = {key: np.asarray(rule[key], float) for key in LOOK_INPUTS if key in rule}
        if unknown or not values:
            raise ValueError(f"robot look {rule}: unknown keys {unknown}, or nothing to set")
        for key, value in values.items():
            shaped = value.shape == ((3,) if key == "diffuse" else ())
            if not shaped or value.min() < 0 or value.max() > 1:
                raise ValueError(f"robot look {rule}: {key} is out of 0..1 or has the wrong size")
        checked.append({key: value for key, value in rule.items() if key != "notes"})
    return checked


def selects(rule: dict, path: str, name: str) -> bool:
    """Whether a look rule selects the material called ``name`` at ``path`` below its robot.
    Shell-style patterns, case-sensitive; a pattern that is not given selects everything."""
    return fnmatchcase(name, rule.get("material", "*")) and fnmatchcase(path, rule.get("prim", "*"))


def describe(
    rig: Rig,
    simulation: dict,
    urdfs: dict[str, Path],
    robot_usds: dict[str, Path],
    out_dir: Path,
    table_texture: str | None = None,
) -> dict:
    """The station record. ``urdfs`` and ``robot_usds`` give each arm's description and its
    imported USD; paths are stored relative to ``out_dir``, where ``station.json`` goes."""
    robot, names = simulation["robot"], simulation["cameras"]
    arms = {}
    for arm, world_from_base in rig.bases.items():
        wrist = rig.cameras[arm].link
        gripper = robot["gripper"]
        binding = {
            "base_link": robot["base_link"],
            "wrist_link": wrist,
            "fingers": gripper["fingers"],
            "tool_link": gripper["tool_link"],
            "tool_point_m": gripper["tool_point_m"],
        }
        for optional in (
            "tcp_point_m",
            "max_opening_m",
            "palm_link",
            "palm_decomposition",
            "finger_contact",
        ):
            if optional in gripper:
                binding[optional] = gripper[optional]
        model = Arm(Description(urdfs[arm]), world_from_base, binding)  # checks the binding
        drives = robot["drives"][arm]
        missing = [name for name in model.dof_names if name not in drives]
        if missing:
            raise ValueError(f"simulation config: no drive gains for {missing} of arm {arm}")
        arms[arm] = {
            **binding,
            "urdf": relative(urdfs[arm], out_dir),
            "urdf_sha256": sha256_file(urdfs[arm]),
            "usd": relative(robot_usds[arm], out_dir),
            "world_from_base": np.asarray(world_from_base, float).tolist(),
            "world_from_root": model.world_from_root.tolist(),
            "joints": list(model.joints),
            "finger_links": list(model.finger_links),
            "drives": {name: drives[name] for name in model.dof_names},
        }
    cameras = {}
    for name, camera in rig.cameras.items():
        cameras[names[name]] = {
            "name": name,
            "role": "front" if camera.arm is None else "wrist",
            "arm": camera.arm,
            "link": camera.link,
            "K": camera.kmat.tolist(),
            "size": list(camera.size),
            "pose": camera.pose.tolist(),
        }
    table = {**TABLE_DEFAULTS, **simulation.get("table", {}), "texture": table_texture}
    frame = table.pop("frame", "world")  # of the corners and of the panels' feet
    if "corners_m" in table:
        table["corners_m"] = in_world(table["corners_m"], frame, rig.bases)
    else:
        table["corners_m"] = table_corners(rig.bases, table["size_m"])
    corners = np.array(table["corners_m"])
    if len(corners) != 4 or np.linalg.det(corners[[1, 3]] - corners[0]) <= 0:
        raise ValueError("table corners_m: four corners, counter-clockwise seen from above")
    surroundings = {**SURROUNDINGS_DEFAULTS, **simulation.get("surroundings", {})}
    panels = [
        {
            "foot_m": in_world(panel["foot_m"], frame, rig.bases),
            "height_m": float(panel["height_m"]),
            "rgb": [float(c) for c in panel["rgb"]],
        }
        for panel in surroundings["panels"]
    ]
    record = {
        "spec": STATION_SPEC,
        "source": rig.source,
        "physics_hz": int(simulation.get("physics_hz", 250)),
        "table": table,
        "surroundings": {"floor_rgb": list(surroundings["floor_rgb"]), "panels": panels},
        "lights": {**LIGHT_DEFAULTS, **simulation.get("lights", {})},
        "looks": look_rules(robot.get("looks", [])),
        "arms": arms,
        "cameras": cameras,
        "dataset": simulation["dataset"],
    }
    if "collect" in simulation:
        record["collect"] = simulation["collect"]
    return record


@dataclass(frozen=True)
class View:
    key: str  # the dataset camera key
    role: str  # "front" (fixed in the world) or "wrist"
    arm: str | None
    link: str | None
    kmat: np.ndarray
    size: tuple[int, int]
    pose: np.ndarray  # world_from_camera (front) or link_from_camera (wrist)


class Station:
    """A station record with the arms' kinematics loaded: what registration and the audit use."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.record = json.loads(self.path.read_text(encoding="utf-8"))
        if self.record.get("spec") != STATION_SPEC:
            raise ValueError(f"{path}: expected spec {STATION_SPEC}")
        folder = self.path.parent
        self.table_z = float(self.record["table"]["z_m"])
        self.arms = {
            name: Arm(Description(folder / arm["urdf"]), np.array(arm["world_from_base"]), arm)
            for name, arm in self.record["arms"].items()
        }
        self.views = {
            key: View(
                key,
                c["role"],
                c["arm"],
                c["link"],
                np.array(c["K"], float),
                (int(c["size"][0]), int(c["size"][1])),
                np.array(c["pose"], float),
            )
            for key, c in self.record["cameras"].items()
        }
        self.front = next(key for key, view in self.views.items() if view.role == "front")

    def wrist_view(self, arm: str) -> View:
        return next(view for view in self.views.values() if view.arm == arm)

    def camera_poses(self, key: str, rows=None) -> np.ndarray:
        """World-from-camera poses (N, 4, 4) of a view; a wrist view needs its arm's rows."""
        view = self.views[key]
        if view.arm is None:
            return view.pose[None]
        return self.arms[view.arm].link(view.link, rows) @ view.pose

    def table_mask(self, key: str) -> np.ndarray:
        """The pixels of a fixed view whose rays meet the table top inside the table's outline."""
        from r2s2r.real2sim.assembly.silhouette import on_plane

        view = self.views[key]
        width, height = view.size
        grid = np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1).reshape(-1, 2)
        hit = on_plane(view.kmat, view.pose, grid, self.table_z)
        ahead = (hit - view.pose[:3, 3]) @ view.pose[:3, 2] > 0
        corners = np.array(self.record["table"]["corners_m"], float)
        u, v = corners[1] - corners[0], corners[3] - corners[0]
        s, t = (hit[:, :2] - corners[0]) @ u / (u @ u), (hit[:, :2] - corners[0]) @ v / (v @ v)
        inside = ahead & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
        return inside.reshape(height, width)


def table_texture(
    image, kmat, world_from_camera, corners, z: float, texel: float = 0.002
) -> np.ndarray:
    """The table top as a texture, rectified from an image of the empty table taken by the
    calibrated fixed camera. ``corners`` are the table's four corners as in the station record;
    parts of the table the image does not show take the nearest image colour."""
    import cv2

    from r2s2r.real2sim.assembly.silhouette import project

    corners = np.asarray(corners, float)
    width = round(float(np.linalg.norm(corners[1] - corners[0])) / texel)
    height = round(float(np.linalg.norm(corners[3] - corners[0])) / texel)
    seen = project(kmat, world_from_camera, np.c_[corners, np.full(4, z)])[0]
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    homography = cv2.getPerspectiveTransform(seen.astype(np.float32), target)
    return cv2.warpPerspective(image, homography, (width, height), borderMode=cv2.BORDER_REPLICATE)


def author_camera(stage, path: str, view: dict):
    """Author an optical camera with its full pinhole intrinsics and parent-relative pose."""
    from pxr import Gf, UsdGeom

    camera = UsdGeom.Camera.Define(stage, path)
    (fx, _, cx), (_, fy, cy) = view["K"][0], view["K"][1]
    (width, height), focal = view["size"], 18.0
    camera.CreateFocalLengthAttr(focal)
    camera.CreateHorizontalApertureAttr(width * focal / fx)
    camera.CreateVerticalApertureAttr(height * focal / fy)
    camera.CreateHorizontalApertureOffsetAttr((width / 2 - cx) * focal / fx)
    camera.CreateVerticalApertureOffsetAttr((cy - height / 2) * focal / fy)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
    pose = np.array(view["pose"], float) @ OPTICAL_TO_USD
    camera.MakeMatrixXform().Set(Gf.Matrix4d(*pose.T.ravel()))
    return camera


def author(station: str) -> dict:
    """Write ``station.usda`` next to a station record and note the prims it made in the record.
    Runs where OpenUSD's Python is available (Isaac Sim's Python)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdSemantics, UsdShade, Vt

    path = Path(station)
    record = json.loads(path.read_text(encoding="utf-8"))
    out = path.with_name("station.usda")
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())

    def matrix(prim, pose) -> None:
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(
            Gf.Matrix4d(*np.asarray(pose, float).T.ravel())
        )

    def label(prim_path: str, name: str) -> None:
        UsdSemantics.LabelsAPI.Apply(stage.OverridePrim(prim_path), "class").CreateLabelsAttr().Set(
            [name]
        )

    def find(root, name: str):
        """The outermost prim called ``name`` under ``root``."""
        return next((p for p in Usd.PrimRange(root) if p.GetName() == name and p != root), None)

    def look(
        prim_path: str,
        rgb=None,
        texture: str | None = None,
        roughness: float = 0.6,
        matte: bool = False,
    ):
        material = UsdShade.Material.Define(stage, prim_path)
        shader = UsdShade.Shader.Define(stage, prim_path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        if matte:  # its colour only, without the glare of the lights
            shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
            shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0))
        colour = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        if texture:
            reader = UsdShade.Shader.Define(stage, prim_path + "/st")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            image = UsdShade.Shader.Define(stage, prim_path + "/Image")
            image.CreateIdAttr("UsdUVTexture")
            image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
            image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                reader.ConnectableAPI(), "result"
            )
            image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            colour.ConnectToSource(image.ConnectableAPI(), "rgb")
        else:
            colour.Set(Gf.Vec3f(*[float(c) for c in rgb]))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    def quad(prim_path: str, corners, uv=None):
        mesh = UsdGeom.Mesh.Define(stage, prim_path)
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in c]) for c in corners]))
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        a, b, c = (np.asarray(corners[i], float) for i in range(3))
        normal = np.cross(b - a, c - b)
        mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*(normal / np.linalg.norm(normal)))] * 4))
        if uv:
            primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            )
            primvar.Set(Vt.Vec2fArray([Gf.Vec2f(*t) for t in uv]))
        return mesh

    def box(prim_path: str, centre, axes, size, purpose=None):
        cube = UsdGeom.Cube.Define(stage, prim_path)
        cube.CreateSizeAttr(1.0)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([axes[i] * size[i] for i in range(3)])
        pose[:3, 3] = centre
        matrix(cube.GetPrim(), pose)
        if purpose:
            cube.CreatePurposeAttr(purpose)
        return cube

    def restyle(robot, rules: list[dict]) -> list[int]:
        """Set what the look rules give on the surface inputs of the robot's visual materials
        they select, in this layer; how many materials each rule changed. A part that is an
        instance becomes an ordinary prim first, because nothing can be changed inside one."""
        found = [
            prim.GetPath()
            for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies())
            if prim.IsA(UsdShade.Material)
        ]
        counts, below = [0] * len(rules), len(str(robot.GetPath())) + 1
        for material in found:
            chosen = [
                i
                for i, rule in enumerate(rules)
                if selects(rule, str(material)[below:], material.name)
            ]
            surface = UsdShade.Material(stage.GetPrimAtPath(material)).ComputeSurfaceSource()[0]
            if not chosen or not surface:  # not selected, or not a visual material
                continue
            if surface.GetIdAttr().Get() != "UsdPreviewSurface":
                raise ValueError(f"{material}: only a UsdPreviewSurface can take a look")
            for prefix in material.GetPrefixes():  # outermost first
                if stage.GetPrimAtPath(prefix).IsInstance():
                    stage.GetPrimAtPath(prefix).SetInstanceable(False)
            shader = UsdShade.Shader(stage.GetPrimAtPath(surface.GetPath()))
            for i in chosen:  # in the config's order: a later rule wins
                counts[i] += 1
                for key, name in LOOK_INPUTS.items():
                    if key not in rules[i]:
                        continue
                    colour = key == "diffuse"
                    kind = Sdf.ValueTypeNames.Color3f if colour else Sdf.ValueTypeNames.Float
                    value = shader.GetInput(name) or shader.CreateInput(name, kind)
                    if value.HasConnectedSource():  # a texture fed it
                        value.GetAttr().SetConnections([])
                    value.Set(Gf.Vec3f(*rules[i][key]) if colour else float(rules[i][key]))
        return counts

    prims = {"robots": {}, "cameras": {}}
    # Robots: the imported descriptions at the calibrated bases. Drive gains are the only
    # physical values written; looks are overrides of visual materials.
    for name, arm in record["arms"].items():
        prim_path = f"/World/Robots/{name}"
        if not (path.parent / arm["usd"]).is_file():
            raise FileNotFoundError(
                f"robot USD of arm {name} not found: {path.parent / arm['usd']}"
            )
        robot = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
        robot.GetReferences().AddReference(arm["usd"])
        # Isaac Sim's importer offers a robot's physics as variants (PhysX, MuJoCo, none) and,
        # depending on its version, selects none: choose the asset's own PhysX variant.
        variants = robot.GetVariantSets()
        unselected = variants.HasVariantSet("Physics") and not variants.GetVariantSelection(
            "Physics"
        )
        if unselected and "physx" in variants.GetVariantSet("Physics").GetVariantNames():
            variants.SetSelection("Physics", "physx")
        matrix(robot, arm["world_from_root"])
        label(prim_path, "robot")
        joints = {p.GetName(): p for p in Usd.PrimRange(robot) if p.IsA(UsdPhysics.Joint)}
        for joint, gains in arm["drives"].items():
            if joint not in joints:
                raise ValueError(f"robot USD of arm {name} has no joint called {joint}")
            kind = "linear" if joints[joint].IsA(UsdPhysics.PrismaticJoint) else "angular"
            drive = UsdPhysics.DriveAPI.Apply(joints[joint], kind)
            drive.CreateStiffnessAttr().Set(float(gains["stiffness"]))
            drive.CreateDampingAttr().Set(float(gains["damping"]))
            if gains.get("max_force") is not None:
                drive.CreateMaxForceAttr().Set(float(gains["max_force"]))
        base, wrist = find(robot, arm["base_link"]), find(robot, arm["wrist_link"])
        if base is None or wrist is None:
            raise ValueError(f"robot USD of arm {name} lacks the base or the wrist link prim")
        prims["robots"][name] = {
            "prim": prim_path,
            "base": str(base.GetPath()),
            "wrist": str(wrist.GetPath()),
            "joints": {joint: str(joints[joint].GetPath()) for joint in arm["drives"]},
            "looks": restyle(robot, record["looks"]),
        }
    for i, rule in enumerate(record["looks"]):
        if not any(robot["looks"][i] for robot in prims["robots"].values()):
            raise ValueError(f"robot look {rule} selects no visual material of any robot")
    # Cameras: the factory intrinsics at the calibrated poses.
    for key, view in record["cameras"].items():
        parent = "/World/Cameras" if view["arm"] is None else prims["robots"][view["arm"]]["wrist"]
        author_camera(stage, f"{parent}/{key}", view)
        prims["cameras"][key] = f"{parent}/{key}"
    # Table: a slab whose top is the calibrated plane; friction is a prior.
    table = record["table"]
    z, slab = float(table["z_m"]), float(table["thickness_m"])
    corners = np.c_[np.array(table["corners_m"], float), np.full(4, z)]
    u, v = corners[1] - corners[0], corners[3] - corners[0]
    if np.cross(u, v)[2] <= 0:
        raise ValueError("table corners must run counter-clockwise seen from above")
    size = (float(np.linalg.norm(u)), float(np.linalg.norm(v)), slab)
    axes = (u / size[0], v / size[1], np.array([0.0, 0.0, 1.0]))
    centre = corners.mean(axis=0)
    top = quad("/World/Table/Top", corners, uv=[(0, 1), (1, 1), (1, 0), (0, 0)])
    wood = look(
        "/World/Looks/TableTop",
        rgb=(0.45, 0.33, 0.22),
        texture=table.get("texture"),
        roughness=0.55,
        matte=bool(table.get("texture")),  # a photograph holds its own highlights
    )
    UsdShade.MaterialBindingAPI.Apply(top.GetPrim()).Bind(wood)
    label("/World/Table/Top", "table")
    body = box("/World/Table/Body", centre - [0, 0, slab / 2 + 0.0005], axes, size)
    edge = look("/World/Looks/TableEdge", rgb=(0.36, 0.26, 0.18))
    UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(edge)
    collider = box("/World/Table/Collider", centre - [0, 0, slab / 2], axes, size, purpose="guide")
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    bases = [Sdf.Path(robot["base"]) for robot in prims["robots"].values()]
    UsdPhysics.FilteredPairsAPI.Apply(collider.GetPrim()).CreateFilteredPairsRel().SetTargets(bases)
    physics = UsdShade.Material.Define(stage, "/World/Looks/TablePhysics")
    api = UsdPhysics.MaterialAPI.Apply(physics.GetPrim())
    api.CreateStaticFrictionAttr(float(table["static_friction"]))
    api.CreateDynamicFrictionAttr(float(table["dynamic_friction"]))
    api.CreateRestitutionAttr(float(table["restitution"]))
    binding = UsdShade.MaterialBindingAPI.Apply(collider.GetPrim())
    binding.Bind(physics, UsdShade.Tokens.weakerThanDescendants, "physics")
    floor_z = z - float(table["floor_drop_m"])
    floor = quad(
        "/World/Floor", [(-3, -3, floor_z), (3, -3, floor_z), (3, 3, floor_z), (-3, 3, floor_z)]
    )
    surroundings = record["surroundings"]
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(
        look("/World/Looks/Floor", rgb=surroundings["floor_rgb"], matte=True)
    )
    label("/World/Floor", "floor")
    # Panels: upright rectangles from the floor to a height above the table. Pictures only:
    # they stop light and sight, not objects.
    for i, panel in enumerate(surroundings["panels"]):
        (x0, y0), (x1, y1) = panel["foot_m"]
        top = z + panel["height_m"]
        wall = quad(
            f"/World/Surroundings/Panel{i}",
            [(x0, y0, floor_z), (x1, y1, floor_z), (x1, y1, top), (x0, y0, top)],
        )
        wall.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(wall.GetPrim()).Bind(
            look(f"/World/Looks/Panel{i}", rgb=panel["rgb"], matte=True)
        )
    # Lights: soft room light and two panels above the table.
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(float(record["lights"]["dome"]))
    dome.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    for i, offset in enumerate((-0.35, 0.35)):
        panel = UsdLux.RectLight.Define(stage, f"/World/Lights/Panel{i}")
        panel.CreateWidthAttr(0.6)
        panel.CreateHeightAttr(1.2)
        panel.CreateIntensityAttr(float(record["lights"]["panel"]))
        pose = np.eye(4)
        pose[:3, 3] = centre + offset * axes[0] + [0.0, 0.0, 1.8]
        matrix(panel.GetPrim(), pose)  # a rect light emits along its -z: straight down
    stage.GetRootLayer().Save()
    errors = [str(e) for e in Usd.Stage.Open(str(out)).GetCompositionErrors()]
    record.update({"usd": out.name, "prims": prims})
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return {"usd": str(out), "prims": prims, "composition_errors": errors}
