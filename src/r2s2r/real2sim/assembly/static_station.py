"""Build a frozen OpenUSD inspection scene. No drives, collision or physics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from r2s2r.real2sim.assembly.station_layer import TABLE_DEFAULTS, author_camera
from r2s2r.real2sim.importers.robot_description import Arm, Description, load_simulation
from r2s2r.real2sim.importers.station_rig import load_calibration, sha256_file


def placement(xyz, yaw_deg=0.0):
    angle = np.radians(yaw_deg)
    c, s = np.cos(angle), np.sin(angle)
    pose = np.eye(4)
    pose[:2, :2] = [[c, -s], [s, c]]
    pose[:3, 3] = xyz
    return pose


def props(layout: dict, seated: bool):
    """Boxes in world coordinates. Cell (0,0) starts at the tray's local origin."""
    tray, block = layout["tray"], layout["block"]
    length, width, height = tray["size_m"]
    wall, bottom = tray["wall_m"], tray["bottom_m"]
    rows, cols = tray["rows"], tray["columns"]
    i, j = layout["goal_cell_zero_based"]
    if not (0 <= i < rows and 0 <= j < cols):
        raise ValueError("Goal cell outside the tray")
    pitch = (np.array([length, width]) - wall) / [rows, cols]
    if min(wall, bottom, height - bottom, *(pitch - wall), *block["size_m"]) <= 0:
        raise ValueError("Invalid box or tray dimensions")
    origin = placement([*tray["near_corner_xy_m"], 0], tray["yaw_deg"])

    def part(name, center, size):
        return (name, origin @ placement(center), size, tray["rgb"])

    yield part("Base", [length / 2, width / 2, bottom / 2], [length, width, bottom])
    z = (bottom + height) / 2
    for index in range(rows + 1):
        x = wall / 2 + index * pitch[0]
        yield part(f"Row_{index}", [x, width / 2, z], [wall, width, height - bottom])
    for index in range(cols + 1):
        y = wall / 2 + index * pitch[1]
        yield part(f"Column_{index}", [length / 2, y, z], [length, wall, height - bottom])
    size = block["size_m"]
    if seated:
        if np.any(size[:2] >= pitch - wall):
            raise ValueError("Block does not fit the requested axis-aligned static preview")
        xy = wall / 2 + pitch * [i + 0.5, j + 0.5]
        pose = origin @ placement([*xy, bottom + size[2] / 2])
    else:
        pose = placement([*block["center_xy_m"], size[2] / 2], block["yaw_deg"])
    yield "Block", pose, size, block["rgb"]


def build(out: Path, urdf: Path, layout_file: Path) -> dict:
    """Use nominal link visuals, anchoring the static carrier to the measured FK."""
    from pxr import Gf, Usd, UsdGeom, UsdLux, Vt

    layout = json.loads(layout_file.read_text(encoding="utf-8"))
    reg = json.loads((out / "registration.json").read_text(encoding="utf-8"))
    frame = reg["frames"][0]
    sim = load_simulation(out / "simulation.json")
    rig = load_calibration(out / "calibration.json", {"arm": urdf})
    robot = sim["robot"]
    binding = {
        **robot["gripper"],
        "base_link": robot["base_link"],
        "wrist_link": rig.cameras["arm"].link,
    }
    model = Arm(Description(urdf), rig.bases["arm"], binding)
    if list(model.joints) != reg["joints"]:
        raise ValueError("Joint order differs from registration")
    row = [*frame["q_rad"], 0.0]
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.GetRootLayer().customLayerData = {
        "status": "provisional",
        "source": frame["source"],
        "scope": "Static visuals only. Carrier uses factory FK. No fingers, drives or contacts.",
    }

    def transform(node, pose):
        node.MakeMatrixXform().Set(Gf.Matrix4d(*np.asarray(pose, float).T.ravel()))

    def box(path, pose, size, rgb):
        obj = UsdGeom.Cube.Define(stage, path)
        obj.CreateSizeAttr(1.0)
        transform(obj, pose @ np.diag([*size, 1.0]))
        obj.CreateDisplayColorAttr([Gf.Vec3f(*map(float, rgb))])

    table = sim["table"]
    length, width = table["size_m"]
    thick = table.get("thickness_m", TABLE_DEFAULTS["thickness_m"])
    if table["z_m"] != 0 or not np.allclose(
        table["corners_m"], [[0, 0], [length, 0], [length, width], [0, width]]
    ):
        raise ValueError("Expected the table corner origin at z=0")
    box(
        "/World/Table",
        placement([length / 2, width / 2, -thick / 2]),
        [length, width, thick],
        [0.32, 0.30, 0.27],
    )
    box(
        "/World/Floor",
        placement([0, 0, -table["floor_drop_m"] - 0.01]),
        [8, 8, 0.02],
        [0.055, 0.065, 0.08],
    )
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(380)
    light = UsdLux.DistantLight.Define(stage, "/World/Key")
    light.CreateIntensityAttr(1500)
    light.CreateAngleAttr(10)
    light.AddRotateXYZOp().Set(Gf.Vec3f(28, -25, 18))
    carrier = reg["carrier"]
    measured = np.array(frame["T_table_base"]) @ frame["T_base_tool0"] @ reg["T_tool0_carrier"]
    for link, element in model.description.links.items():
        if link != carrier and element.find("visual") is None:
            continue
        pose = measured if link == carrier else model.link(link, row)[0]
        path = f"/World/Robot/{link}"
        transform(UsdGeom.Xform.Define(stage, path), pose)
        for i, mesh in enumerate(model.description.visual_meshes(link)):
            usd = UsdGeom.Mesh.Define(stage, f"{path}/Part_{i}")
            usd.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(mesh.vertices, np.float32)))
            usd.CreateFaceVertexCountsAttr(
                Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, np.int32))
            )
            usd.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(np.array(mesh.faces.flatten(), np.int32))
            )
            usd.CreateSubdivisionSchemeAttr("none")
            material = getattr(mesh.visual, "material", mesh.visual)
            color = (np.array(material.main_color[:3]) / 255) ** 2.2
            usd.CreateDisplayColorAttr([Gf.Vec3f(*map(float, color))])
    cameras = {}
    for key, cam in rig.cameras.items():
        name = sim["cameras"][key]
        parent = "/World" if not cam.link else f"/World/Robot/{cam.link}"
        view = {"K": cam.kmat.tolist(), "pose": cam.pose.tolist(), "size": list(cam.size)}
        author_camera(stage, f"{parent}/{name}", view)
        cameras[name] = {"path": f"{parent}/{name}", "size": view["size"]}
    # An extra inspection view, deliberately kept out of the two-camera rig.
    eye = np.array([2.1, -1.65, 1.65])
    forward = np.array([0.73, 0.5, 0.35]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    overview = placement(eye)
    overview[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
    author_camera(
        stage,
        "/World/Overview",
        {"pose": overview, "size": [960, 640], "K": [[945, 0, 480], [0, 945, 320], [0, 0, 1]]},
    )
    cameras["overview"] = {"path": "/World/Overview", "size": [960, 640]}
    if not stage.GetRootLayer().Export(str(out / "empty.usdc")):
        raise OSError("Failed to export static stage")
    scenes = {}
    for name in ["empty", "start", "goal"]:
        scenes[name] = []
        if name != "empty":
            for key, pose, size, rgb in props(layout, name == "goal"):
                box(f"/World/Props/{key}", pose, size, rgb)
                scenes[name].append({"name": key, "pose": pose.tolist(), "size_m": list(size)})
            if not stage.GetRootLayer().Export(str(out / f"{name}.usdc")):
                raise OSError("Failed to export prop stage")
            stage.RemovePrim("/World/Props")
    record = {
        "spec": "static_preview/v0",
        "status": "provisional",
        "source": frame["source"],
        "parents": {
            p.name: sha256_file(p)
            for p in [
                layout_file,
                out / "registration.json",
                out / "calibration.json",
                out / "simulation.json",
            ]
        },
        "layout": layout,
        "unmeasured_slab_m": thick,
        "cameras": cameras,
        "scenes": scenes,
    }
    (out / "preview.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return record
