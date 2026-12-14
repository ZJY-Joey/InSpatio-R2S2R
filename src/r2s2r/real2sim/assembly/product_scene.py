"""A relocatable tabletop for reviewing the selected products at the registered phone poses."""

from pathlib import Path

import numpy as np

from r2s2r.real2sim.assembly.product_bundle import usd_entry
from r2s2r.real2sim.importers.surface_mesh import pinhole_camera


def world_from_asset(pose: list[float]) -> np.ndarray:
    """Place a product on the shared z=0 support in metres."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]])


def table_rectangle(corners_m: list) -> tuple:
    """Return the centre, side lengths and yaw of the registered rectangle."""
    p = np.asarray(corners_m, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError("table corners_m must contain four finite world XY points")
    u, v = p[1] - p[0], p[3] - p[0]
    w, h = np.linalg.norm(u), np.linalg.norm(v)
    if (
        u[0] * v[1] <= u[1] * v[0]
        or abs(u @ v) > 1e-6 * w * h
        or not np.allclose(p[2], p[0] + u + v, atol=1e-6, rtol=0)
    ):
        raise ValueError("table corners_m must form a counter-clockwise rectangle")
    return p.mean(axis=0), (w, h), np.degrees(np.arctan2(u[1], u[0]))


def _camera(stage, index, k, optical, size):
    from pxr import Gf, UsdGeom

    path = f"/World/Views/View_{index}"
    cam = UsdGeom.Camera.Define(stage, path)
    xf = np.linalg.inv(optical) @ np.diag([1, -1, -1, 1])
    cam.AddTransformOp().Set(Gf.Matrix4d(xf.T.tolist()))
    width, height = size
    if not np.isclose(k[0, 1], 0) or not np.isclose(k[1, 0], 0):
        raise ValueError("the render camera requires undistorted pinhole views without skew")
    cam.CreateFocalLengthAttr(35.0)
    cam.CreateHorizontalApertureAttr(width * 35 / k[0, 0])
    cam.CreateVerticalApertureAttr(height * 35 / k[1, 1])
    cam.CreateHorizontalApertureOffsetAttr((width * 0.5 - k[0, 2]) * 35 / k[0, 0])
    cam.CreateVerticalApertureOffsetAttr((k[1, 2] - height * 0.5) * 35 / k[1, 1])
    cam.CreateClippingRangeAttr((0.001, 50.0))
    return path


def compose(folder: Path, products: dict, views: dict, tabletop: dict | None = None) -> dict:
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

    stage = Usd.Stage.CreateNew(str(folder / "scene.usda"))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    cameras = {}
    extents = []
    for name, item in products.items():
        path = usd_entry(folder / "assets" / name)
        product = UsdGeom.Xform.Define(stage, "/World/Items/" + name)
        product.GetPrim().GetReferences().AddReference(path.relative_to(folder).as_posix())
        pose = world_from_asset(item["pose_xy_yaw_rad"])
        product.MakeMatrixXform().Set(Gf.Matrix4d(pose.T.tolist()))
        x, y = pose[:2, 3]
        radius = np.linalg.norm(item["dimensions_m"][:2]) / 2
        extents.extend([[x - radius, y - radius], [x + radius, y + radius]])
        asset_to_world = np.asarray(
            UsdGeom.XformCache().GetLocalToWorldTransform(product.GetPrim())
        ).T
        for v in views[name]:
            key = v["photo_sha256"]
            k, _, _ = pinhole_camera(v)
            optical = np.asarray(v["T_optical_asset"]) @ np.linalg.inv(asset_to_world)
            if key in cameras:
                other = cameras[key]
                if (
                    not np.allclose(optical, other["T_optical_world"], atol=1e-6)
                    or not np.allclose(k, other["K"])
                    or v["size_px"] != other["size_px"]
                ):
                    raise ValueError(
                        "one photo has inconsistent world/camera registration across products"
                    )
                if name not in other["products"]:
                    other["products"].append(name)
                continue
            cameras[key] = {
                "camera": _camera(stage, len(cameras) + 1, k, optical, v["size_px"]),
                "products": [name],
                "size_px": v["size_px"],
                "T_optical_world": optical.tolist(),
                "K": k.tolist(),
            }
    if tabletop is not None:
        centre, size, angle = table_rectangle(tabletop["corners_m"])
        if held := tabletop.get("holdout"):
            key = held["photo_sha256"]
            if key in cameras:
                raise ValueError("the tabletop holdout repeats a product input photo")
            cal = tabletop["cameras"][held["camera"]]
            path = _camera(
                stage,
                len(cameras) + 1,
                np.asarray(cal["K"]),
                cal["T_optical_world"],
                held["size_px"],
            )
            cameras[key] = {
                **cal,
                "camera": path,
                "size_px": held["size_px"],
                "products": sorted(products),
                "tabletop_holdout": True,
            }
    else:
        lo, hi = np.min(extents, axis=0) - 0.15, np.max(extents, axis=0) + 0.15
        centre, size, angle = (hi + lo) / 2, hi - lo, 0.0
    table = UsdGeom.Cube.Define(stage, "/World/Table")
    table.CreateSizeAttr(1.0)
    table.CreateDisplayColorAttr([(0.26, 0.24, 0.21)])
    table.AddTranslateOp().Set((*centre, -0.015))
    if angle:
        table.AddRotateZOp().Set(float(angle))
    table.AddScaleOp().Set((*size, 0.03))
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    UsdLux.DomeLight.Define(stage, "/World/Ambient").CreateIntensityAttr(450)
    light = UsdLux.DistantLight.Define(stage, "/World/Key")
    light.CreateIntensityAttr(900)
    light.CreateAngleAttr(18)
    light.AddRotateXYZOp().Set((35.0, -28.0, -15.0))
    stage.GetRootLayer().Save()
    return cameras
