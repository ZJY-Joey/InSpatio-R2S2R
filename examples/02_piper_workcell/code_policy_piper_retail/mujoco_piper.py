"""Build the PiPER kinematics and simulation model from the public station export."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.robot_description import Description
from r2s2r.real2sim.importers.surface_mesh import metric_root, triangles


def _numbers(values):
    return " ".join(f"{float(x):.12g}" for x in values)


def _pose(matrix):
    from scipy.spatial.transform import Rotation

    xyzw = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return {"pos": _numbers(matrix[:3, 3]), "quat": _numbers(np.roll(xyzw, 1))}


def _camera(parent, name, camera):
    """Convert the OpenCV optical frame and pixel coordinates to MuJoCo conventions."""
    key = "T_link_optical" if "parent_link" in camera else "T_world_optical"
    pose = np.asarray(camera[key]) @ np.diag([1, -1, -1, 1])
    resolution = np.array(camera["resolution"])
    k = np.array(camera["K"])
    ET.SubElement(
        parent,
        "camera",
        name=name,
        resolution=_numbers(resolution),
        sensorsize=_numbers(resolution * 6e-6),
        focalpixel=_numbers(k.diagonal()[:2]),
        principalpixel=_numbers(resolution / 2 - k[:2, 2]),
        **_pose(pose),
    )


def _mesh(directory, library, name, parts, collision):
    """Combine a link's same-colour CAD parts. Keep contact meshes separate."""
    with (directory / f"{name}.obj").open("x", encoding="ascii") as out:
        for points, _ in parts:
            np.savetxt(out, points, fmt="v %.10g %.10g %.10g")
        start = 1
        for points, faces in parts:
            np.savetxt(out, faces + start, fmt="f %d %d %d")
            start += len(points)
    ET.SubElement(
        library,
        "mesh",
        name=name,
        file=f"{name}.obj",
        inertia="convex" if collision else "shell",
    )
    return {"type": "mesh", "mesh": name}


def _relative(prim, link, cache):
    return np.linalg.solve(
        np.asarray(cache.GetLocalToWorldTransform(link)).T,
        np.asarray(cache.GetLocalToWorldTransform(prim)).T,
    )


def _visual_mesh(prim, link, cache):
    """Triangulate the wrist optics' bevel quads and end caps for rendering only."""
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    if np.all(counts == 3):
        return triangles(prim, link, cache)[:2]

    transform = _relative(prim, link, cache)
    points = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3].T + transform[:3, 3]
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    starts = np.cumsum(counts) - counts
    faces = indices[
        [
            [i, j, j + 1]
            for i, n in zip(starts, counts, strict=True)
            for j in range(i + 1, i + n - 1)
        ]
    ]
    if (mesh.GetOrientationAttr().Get() == "leftHanded") != (np.linalg.det(transform[:3, :3]) < 0):
        faces = faces[:, ::-1]
    return points, faces


def _link_geometry(directory, library, body, link, cache, finger):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    visuals = defaultdict(list)
    contacts = []
    for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        # USD may bind CollisionAPI to the enclosing transform of an STL mesh.
        collider = prim if prim.HasAPI(UsdPhysics.CollisionAPI) else prim.GetParent()
        if collider.HasAPI(UsdPhysics.CollisionAPI):
            if not UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get():
                continue
            if prim.IsA(UsdGeom.Cube):
                transform = _relative(prim, link, cache)
                scale = np.linalg.norm(transform[:3, :3], axis=0)
                transform[:3, :3] /= scale
                size = _numbers(scale * UsdGeom.Cube(prim).GetSizeAttr().Get() / 2)
                contacts.append({"type": "box", "size": size, **_pose(transform)})
            else:
                name = f"{body.attrib['name']}_collision_{len(contacts)}"
                contacts.append(
                    _mesh(directory, library, name, [triangles(prim, link, cache)[:2]], True)
                )
        elif UsdGeom.Imageable(prim).ComputeVisibility() != "invisible":
            mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            shader = mat.ComputeSurfaceSource()[0]
            colour = _numbers(shader.GetInput("diffuseColor").Get())
            visuals[colour].append(_visual_mesh(prim, link, cache))
    if not contacts or not visuals:
        raise ValueError(f"Missing collision or visual geometry on {link.GetPath()}")
    for i, (colour, parts) in enumerate(visuals.items()):
        name = f"{body.attrib['name']}_visual_{i}"
        ET.SubElement(
            body,
            "geom",
            name=name,
            group="2",
            rgba=f"{colour} 1",
            mass="0",
            contype="0",
            conaffinity="0",
            **_mesh(directory, library, name, parts, False),
        )
    for i, shape in enumerate(contacts):
        ET.SubElement(
            body,
            "geom",
            name=f"{body.attrib['name']}_collision_{i}",
            group="3",
            mass="0",
            condim="4",
            friction="1 0.01 0.001" if finger else "0.6 0.006 0.001",
            **shape,
        )


def _inertia(body, link):
    from pxr import UsdPhysics

    mass = UsdPhysics.MassAPI(link)
    quat = mass.GetPrincipalAxesAttr().Get()
    ET.SubElement(
        body,
        "inertial",
        mass=str(mass.GetMassAttr().Get()),
        pos=_numbers(mass.GetCenterOfMassAttr().Get()),
        diaginertia=_numbers(mass.GetDiagonalInertiaAttr().Get()),
        quat=_numbers([quat.GetReal(), *quat.GetImaginary()]),
    )


def _drive(actuator, prefix, joint, usd_joint):
    from pxr import UsdPhysics

    slide = joint.kind == "prismatic"
    drive = UsdPhysics.DriveAPI.Get(usd_joint, "linear" if slide else "angular")
    # The USD angular drive uses degrees, MuJoCo uses radians.
    factor = 1 if slide else 180 / math.pi
    limit = drive.GetMaxForceAttr().Get()
    name = prefix + joint.name
    ET.SubElement(
        actuator,
        "position",
        name=f"act_{name}",
        joint=name,
        ctrlrange=_numbers(joint.limits),
        forcerange=_numbers([-limit, limit]),
        kp=str(factor * drive.GetStiffnessAttr().Get()),
        kv=str(factor * drive.GetDampingAttr().Get()),
    )


def build_robot(station: Path, assets: Path) -> None:
    """Write a dual-arm MJCF and its meshes to a fresh task's assets directory."""
    from pxr import Usd, UsdGeom, UsdPhysics

    robot = station / "assets/robots/piper_dual"
    kinematics = robot / "kinematics"
    arms = json.loads((kinematics / "robot.json").read_bytes())["arms"]
    cameras = json.loads((assets / "camera_calibration.json").read_bytes())["cameras"]
    constraints = json.loads((assets / "robot_constraints.json").read_bytes())
    tool = json.loads((assets / "tool_frames.json").read_bytes())
    pinch = tool[tool["grasp_frame"]]
    stage = Usd.Stage.Open(str(robot / "robot.usdc"))
    root = metric_root(stage)
    if stage.GetCompositionErrors() or UsdPhysics.GetStageKilogramsPerUnit(stage) != 1:
        raise ValueError("Expected a resolved PiPER asset with masses in kilograms")
    cache = UsdGeom.XformCache()
    directory = assets / "meshes"
    directory.mkdir(exist_ok=True)
    xml = ET.Element("mujoco", model="piper_dual")
    ET.SubElement(xml, "compiler", angle="radian", meshdir="meshes", usethread="false")
    ET.SubElement(xml, "option", timestep="0.004", integrator="implicitfast", cone="elliptic")
    library = ET.SubElement(xml, "asset")
    world = ET.SubElement(xml, "worldbody")
    contact = ET.SubElement(xml, "contact")
    equality = ET.SubElement(xml, "equality")
    actuator = ET.SubElement(xml, "actuator")
    bodies = {}
    for side in ("left", "right"):
        arm = arms[side]
        prefix = f"{side}_"
        usd_arm = root.GetChild(arm["prim"])
        desc = Description(kinematics / arm["urdf"])
        jaw = constraints[side]["gripper"]
        for name in desc.subtree_links(desc.root):
            joint = desc.joints.get(name)
            link = usd_arm.GetChild(name)
            parent = bodies[prefix + joint.parent] if joint else world
            transform = joint.origin if joint else np.asarray(arm["base_pose"])
            body = ET.SubElement(parent, "body", name=prefix + name, **_pose(transform))
            bodies[prefix + name] = body
            slide = joint is not None and joint.kind == "prismatic"
            if joint:
                _inertia(body, link)
                if joint.kind != "fixed":
                    ET.SubElement(
                        body,
                        "joint",
                        name=prefix + joint.name,
                        type="slide" if slide else "hinge",
                        range=_numbers(joint.limits),
                        axis=_numbers(joint.axis),
                    )
                    if joint.name != jaw["follower_joint"]:
                        _drive(
                            actuator, prefix, joint, usd_arm.GetChild("joints").GetChild(joint.name)
                        )
            _link_geometry(directory, library, body, link, cache, slide)
        ET.SubElement(
            bodies[prefix + pinch["parent"]],
            "site",
            name=prefix + "pinch",
            pos=_numbers(pinch["translation_m"]),
            quat=_numbers(pinch["quaternion_wxyz"]),
            size="0.008",
            group="4",
        )
        for pair in constraints[side]["excluded_pairs"]:
            first, second = pair["links"]
            ET.SubElement(contact, "exclude", body1=prefix + first, body2=prefix + second)
        ET.SubElement(
            equality,
            "joint",
            name=prefix + "jaw_mimic",
            joint1=prefix + jaw["follower_joint"],
            joint2=prefix + jaw["master_joint"],
            polycoef="0 -1 0 0 0",
        )
    for name, camera in cameras.items():
        parent = bodies[camera["parent_link"]] if "parent_link" in camera else world
        _camera(parent, name, camera)
    ET.indent(xml)
    with (assets / "robot.xml").open("xb") as stream:
        ET.ElementTree(xml).write(stream)
