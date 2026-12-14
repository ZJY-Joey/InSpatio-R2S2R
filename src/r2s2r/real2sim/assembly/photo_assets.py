"""Author metric carton and open-bin assets from a phone fit using OpenUSD."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.object_asset import write_record
from r2s2r.real2sim.importers.station_rig import relative, sha256_file


def _mesh(stage, path, points, faces):
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(np.asarray(points, dtype=np.float32).tolist())
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    return mesh


def _material(stage, path, rgb, texture=None):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    colour = sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    colour.Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.73)
    if texture:
        uv = UsdShade.Shader.Define(stage, path + "/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st = uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        img = UsdShade.Shader.Define(stage, path + "/Texture")
        img.CreateIdAttr("UsdUVTexture")
        img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
        img.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        img.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
        colour.ConnectToSource(img.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    material.CreateSurfaceOutput().ConnectToSource(
        sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    )
    return material


def _jpeg_source_label(texture: dict) -> str | None:
    """Classify the visible texels after later sources have overwritten earlier ones."""
    visible = [s for s in texture.get("sources", []) if s["assigned_texels"] > 0]
    estimates = [s for s in visible if "material_estimate" in s]
    if not estimates:
        return None
    if (
        len(estimates) == len(visible)
        and len({s["photo_sha256"] for s in estimates}) == 1
        and texture["unobserved_texels"] == 0
    ):
        return "single_jpeg_estimate"
    return "mixed_photo_estimate"


def _carton(stage, root, asset, folder):
    from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade

    length, width, height = asset["size_m"]
    ring = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * [length, width]
    points = np.vstack([np.c_[ring, np.zeros(4)], np.c_[ring, np.full(4, height)]])
    faces = {
        "bottom": [3, 2, 1, 0],
        "top": [7, 4, 5, 6],
        "minus_y": [4, 0, 1, 5],
        "plus_x": [1, 2, 6, 5],
        "plus_y": [2, 3, 7, 6],
        "minus_x": [7, 3, 0, 4],
    }
    direct = _mesh(stage, root + "/Hull", points, list(faces.values()))
    direct.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(direct.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(direct.GetPrim()).CreateApproximationAttr("convexHull")
    for face, indices in faces.items():
        surface = _mesh(stage, root + "/Faces/" + face, points[indices], [[0, 1, 2, 3]])
        tex = asset["textures"].get(face)
        if tex:
            # Projective source quads start at their upper left.
            uv = [(0, 1), (0, 0), (1, 0), (1, 1)]
            UsdGeom.PrimvarsAPI(surface).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            ).Set(uv)
        mat = _material(
            stage,
            root + "/Looks/" + face,
            asset["rgb"],
            relative(folder.parent / tex["file"], folder) if tex else None,
        )
        if tex and (label := _jpeg_source_label(tex)):
            mat.GetPrim().SetCustomDataByKey("r2s2r:appearanceSource", label)
            mat.GetPrim().SetCustomDataByKey("r2s2r:crossLightValidated", False)
        UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(mat)
    return points, None


def _ring(length, width, radius):
    ring = []
    for n, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        c = np.array([sx * (length / 2 - radius), sy * (width / 2 - radius)])
        for a in np.linspace(n * np.pi / 2, (n + 1) * np.pi / 2, 7):
            ring.append(c + radius * np.array([np.cos(a), np.sin(a)]))
    return np.asarray(ring)


def _prism(stage, path, lower, upper):
    from pxr import UsdPhysics

    count = len(lower)
    faces = [list(reversed(range(count))), list(range(count, 2 * count))]
    faces += [[i, (i + 1) % count, (i + 1) % count + count, i + count] for i in range(count)]
    mesh = _mesh(stage, path, np.vstack([lower, upper]), faces)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")


def _bin(stage, root, asset):
    from pxr import UsdShade

    length, width, height = asset["size_m"]
    shape = asset["shape_prior"]
    wall, floor, base = shape["wall_m"], shape["base_m"], shape["bottom_scale"]
    radius = width * shape["corner_radius_fraction"]
    outer = _ring(length, width, radius)
    inner = _ring(length - 2 * wall, width - 2 * wall, radius - wall)
    if min(radius - wall, width / 2 - wall, height - floor) <= 0 or not 0 < base <= 1:
        raise ValueError("bin wall or floor leaves no open cavity")

    def at(ring, z):
        return np.c_[ring * (base + (1 - base) * z / height), np.full(len(ring), z)]

    _prism(stage, root + "/Base", at(outer, 0), at(outer, floor))
    for i, start in enumerate(outer):
        j = (i + 1) % len(outer)
        end = outer[j]
        # Hand holes in the two straight short-end walls. Each solid piece is its own hull.
        is_end = abs(start[0] - end[0]) < 1e-8 and np.linalg.norm(end - start) > width * 0.4
        span = width * shape["handle_width_fraction"] / max(np.linalg.norm(end - start), 1e-9)
        span = min(span, 0.95)
        cuts = [0, (1 - span) / 2, (1 + span) / 2, 1] if is_end else [0, 1]
        bottom, top = shape["handle_bottom_fraction"], shape["handle_top_fraction"]
        end_name = "positive_x" if start[0] > 0 else "negative_x"
        fitted = asset.get("handle_refinement", {}).get(end_name)
        if is_end and fitted:
            half = fitted["width_fraction"] / 2
            edges = width * (fitted["center_y_fraction"] + np.array([-half, half]))
            a0, a1 = sorted((edges - start[1]) / (end[1] - start[1]))
            bottom, top = fitted["bottom_fraction"], fitted["top_fraction"]
            if not (0 < a0 < a1 < 1 and floor < height * bottom < height * top < height):
                raise ValueError(f"fitted opening exceeds {end_name} wall")
            cuts = [0, a0, a1, 1]
        for k, (a, b) in enumerate(pairwise(cuts)):
            section = np.array(
                [
                    start + (end - start) * a,
                    start + (end - start) * b,
                    inner[i] + (inner[j] - inner[i]) * b,
                    inner[i] + (inner[j] - inner[i]) * a,
                ]
            )
            bands = [(floor, height)]
            if is_end and k == 1:
                bands = [
                    (floor, height * bottom),
                    (height * top, height),
                ]
            for m, (lo, hi) in enumerate(bands):
                _prism(stage, f"{root}/Wall_{i}_{k}_{m}", at(section, lo), at(section, hi))
    mat = _material(stage, root + "/Looks/Plastic", asset["rgb"])
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(root)).Bind(mat)
    return np.vstack([at(outer, 0), at(outer, height)]), {
        "inner_half_extent_m": ((np.array([length, width]) / 2 - wall) * base).tolist(),
        "rim_height_m": height,
        "floor_top_m": floor,
    }


def author(fit: str) -> dict:
    """Write one independent asset and its provenance per fitted product."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    path = Path(fit).resolve()
    spec = json.loads(path.read_text())
    task = {"spec": "r2s2r.world_task/v0", "objects": {}}
    poses = {"objects": {}}
    for name, asset in spec["assets"].items():
        folder = path.parent / name
        folder.mkdir(exist_ok=True)
        usd = folder / "source.usda"
        stage = Usd.Stage.CreateNew(str(usd))
        root = "/" + name
        prim = UsdGeom.Xform.Define(stage, root).GetPrim()
        stage.SetDefaultPrim(prim)
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
        if asset["kind"] == "carton":
            hull, container = _carton(stage, root, asset, folder)
        elif asset["kind"] == "open_bin":
            hull, container = _bin(stage, root, asset)
        else:
            raise ValueError(f"unknown photo primitive {asset['kind']}")
        phys = asset["physics"]
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(phys["mass_kg"])
        material = UsdShade.Material.Define(stage, root + "/PhysicsMaterial")
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(phys["static_friction"])
        api.CreateDynamicFrictionAttr(phys["dynamic_friction"])
        api.CreateRestitutionAttr(phys["restitution"])
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, "physics"
        )
        stage.GetRootLayer().Save()
        write_record(
            folder,
            name,
            usd,
            hull,
            phys,
            "phone-fit:" + sha256_file(path),
            360,
            [usd],
            role="container" if container else "object",
            container=container,
        )
        task["objects"][name] = {"asset": name}
        x, y, yaw = asset["pose_xy_yaw_rad"]
        c, s = np.cos(yaw), np.sin(yaw)
        pose = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]])
        poses["objects"][name] = {
            "final": {"matrix": (spec["world_from_bases_frame"] @ pose).tolist()}
        }
    for filename, data in (("task", task), ("poses", poses)):
        (path.parent / f"{filename}.json").write_text(json.dumps(data, indent=2))
    return {"objects": list(task["objects"]), "fit_sha256": sha256_file(path)}
