"""Add the public station's fixed scenery and detachable shallow basket to MuJoCo."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.surface_mesh import metric_root, triangles

# The RGB-D reference controller uses flat colours and a single overhead light.
_SCENE_COLOURS = {
    "Table": "0.49 0.31 0.18 1",
    "Backdrop": "0.17 0.17 0.17 1",
    "LeftWall": "0.68 0.68 0.68 1",
}
_BIN_PARTS = ("Floor", "WallXp", "WallXn", "WallYp", "WallYn")


def _numbers(values) -> str:
    return " ".join(f"{x:.12g}" for x in values)


def _box(prim, cache) -> dict[str, np.ndarray]:
    """Convert a USD cube's full affine transform into MJCF pose and half extents."""
    from pxr import UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation

    if (
        not prim
        or not prim.IsA(UsdGeom.Cube)
        or not prim.HasAPI(UsdPhysics.CollisionAPI)
        or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    ):
        raise ValueError(f"Missing station collision cube: {prim}")
    root = prim.GetStage().GetDefaultPrim()
    transform = np.asarray(cache.ComputeRelativeTransform(prim, root)[0])
    axes = transform[:3, :3]
    scale = np.linalg.norm(axes, axis=1)
    half = scale * (UsdGeom.Cube(prim).GetSizeAttr().Get() / 2)
    if not np.isfinite(transform).all() or not np.isfinite(half).all() or not np.all(half > 0):
        raise ValueError(f"Invalid box dimensions at {prim.GetPath()}")
    rotation = axes.T / scale
    if np.linalg.det(rotation) <= 0 or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7):
        raise ValueError(f"Expected orthogonal right-handed axes at {prim.GetPath()}")
    return {
        "pos": transform[3, :3],
        "quat": np.roll(Rotation.from_matrix(rotation).as_quat(), 1),
        "size": half,
    }


def _add_box(parent: ET.Element, box: dict[str, np.ndarray], **attrs: str) -> None:
    ET.SubElement(parent, "geom", type="box", **attrs, **{k: _numbers(v) for k, v in box.items()})


def _add_scene(world: ET.Element, stage) -> None:
    from pxr import UsdGeom

    root = metric_root(stage)
    cache = UsdGeom.XformCache()
    for name, colour in _SCENE_COLOURS.items():
        box = _box(root.GetChild(name), cache)
        # In the MuJoCo task, the side panel and backdrop are visual only.
        _add_box(
            world,
            box,
            name=name,
            group="2",
            contype="0",
            conaffinity="0",
            mass="0",
            rgba=colour,
        )
        if name == "Table":
            _add_box(
                world,
                box,
                name="table_collision",
                group="3",
                condim="4",
                friction="0.5 0.006 0.001",
            )
    light = stage.GetPrimAtPath(root.GetPath().AppendPath("Lights/Softbox"))
    if not light:
        raise ValueError("Missing station softbox")
    position = cache.ComputeRelativeTransform(light, root)[0].ExtractTranslation()
    ET.SubElement(world, "light", name="overhead", pos=_numbers(position))


def _basket(stage, meshes: Path) -> ET.Element:
    from pxr import UsdGeom, UsdPhysics

    root = metric_root(stage)
    mass = UsdPhysics.MassAPI(root).GetMassAttr().Get()
    if UsdPhysics.GetStageKilogramsPerUnit(stage) != 1 or not (mass and 0 < mass < np.inf):
        raise ValueError("The basket must have a positive explicit mass in kg")
    cache = UsdGeom.XformCache()
    colliders = root.GetChild("Colliders")
    if not colliders or {p.GetName() for p in colliders.GetChildren()} != set(_BIN_PARTS):
        raise ValueError("Expected a basket with one floor and four walls")
    boxes = {name: _box(colliders.GetChild(name), cache) for name in _BIN_PARTS}
    vertices, faces, _ = triangles(root.GetChild("Visual"), root, cache)
    mesh = meshes / "basket_shallow.obj"
    with mesh.open("x", encoding="ascii") as stream:
        for point in vertices:
            stream.write(f"v {_numbers(point)}\n")
        for a, b, c in faces + 1:
            stream.write(f"f {a} {b} {c}\n")

    model = ET.Element("mujoco", model="basket_shallow")
    ET.SubElement(model, "compiler", angle="radian", meshdir="meshes")
    ET.SubElement(
        ET.SubElement(model, "asset"), "mesh", name="basket", file=mesh.name, inertia="shell"
    )
    # The backend adds the free joint when it attaches this body to the workcell.
    body = ET.SubElement(ET.SubElement(model, "worldbody"), "body", name="bin_shallow")
    ET.SubElement(
        body,
        "geom",
        name="bin_shallow_visual",
        type="mesh",
        mesh="basket",
        contype="0",
        conaffinity="0",
        group="2",
        mass="0",
        rgba="0.93 0.91 0.86 1",
    )
    # The asset specifies total mass but no inertia tensor. At uniform density
    # MuJoCo can infer the centre of mass and inertia from the five collision boxes.
    density = mass / sum(8 * np.prod(box["size"]) for box in boxes.values())
    for name, box in boxes.items():
        _add_box(
            body,
            box,
            name=f"bin_shallow_{name}",
            group="3",
            condim="4",
            mass=str(8 * np.prod(box["size"]) * density),
            friction="0.5 0.004 0.0005",
        )
    return model


def build_workcell(station: Path, assets: Path) -> None:
    """Write workcell.xml and bin_shallow.xml beside a freshly generated robot.xml."""
    from pxr import Usd

    source = station / "assets"
    workcell = ET.parse(assets / "robot.xml").getroot()
    world = workcell.find("worldbody")
    if world is None:
        raise ValueError("Missing worldbody in robot.xml")
    workcell.set("model", "dual_arm_workcell")
    _add_scene(world, Usd.Stage.Open(str(source / "scenes/workcell_sh/scene.usdc")))
    basket = _basket(Usd.Stage.Open(str(source / "objects/basket/shallow.usdc")), assets / "meshes")
    for name, model in (("workcell.xml", workcell), ("bin_shallow.xml", basket)):
        ET.indent(model)
        with (assets / name).open("xb") as stream:
            ET.ElementTree(model).write(stream, encoding="utf-8")
