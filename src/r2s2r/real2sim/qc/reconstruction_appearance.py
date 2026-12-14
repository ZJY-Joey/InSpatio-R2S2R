"""Reopen the GLB and the tested USD and render each from six registered directions."""

import hashlib
import io
import math
import time
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.qc.reconstruction_composition import reference_model
from r2s2r.real2sim.qc.reconstruction_gltf import check_gltf_uv
from r2s2r.real2sim.qc.reconstruction_usd import input_files

SIZE = 1024


def look(eye, target):
    from pxr import Gf

    return (
        Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    )


def setup(app):
    import carb
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux

    ctx = omni.usd.get_context()
    ctx.new_stage()
    for _ in range(8):
        app.update()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    studio = UsdGeom.Xform.Define(stage, "/Studio")
    rig_scale = studio.AddScaleOp()
    dome = UsdLux.DomeLight.Define(stage, "/Dome")
    dome.CreateIntensityAttr(320.0)
    for name, width, height, intensity, pos in [
        ("Key", 0.33, 0.6, 2600.0, (-0.37, -0.31, 0.44)),
        ("Rim", 0.24, 0.45, 1800.0, (0.32, 0.17, 0.35)),
    ]:
        lamp = UsdLux.RectLight.Define(stage, "/Studio/" + name)
        lamp.CreateWidthAttr(width)
        lamp.CreateHeightAttr(height)
        lamp.CreateIntensityAttr(intensity)
        lamp.AddTransformOp().Set(look(pos, (0.0, 0.0, 0.11)))
    for i in range(17):
        tile = UsdGeom.Cube.Define(stage, f"/Studio/Backdrop/S{i}")
        tile.CreateSizeAttr(1.0)
        tile.AddTranslateOp().Set(Gf.Vec3d((i - 8) * 0.08, 0.54, 0.19))
        tile.AddScaleOp().Set(Gf.Vec3f(0.08001, 0.012, 1.2))
        tile.CreateDisplayColorAttr([(0.44, 0.52, 0.58) if i % 2 else (0.65, 0.70, 0.72)])
    camera = UsdGeom.Camera.Define(stage, "/Camera")
    camera.CreateFocalLengthAttr(46.0)
    camera.CreateHorizontalApertureAttr(28.0)
    camera.CreateVerticalApertureAttr(28.0)
    camera.CreateClippingRangeAttr((0.0001, 1000.0))
    camera_pose = camera.AddTransformOp()
    settings = carb.settings.get_settings()
    for key, value in {
        "/rtx/rendermode": "PathTracing",
        "/rtx/pathtracing/spp": 4,
        "/rtx/pathtracing/totalSpp": 128,
        "/rtx/pathtracing/maxBounces": 8,
        "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 8,
        "/rtx/pathtracing/optixDenoiser/enabled": True,
        "/rtx/post/histogram/enabled": False,
    }.items():
        settings.set(key, value)
    product = rep.create.render_product("/Camera", (SIZE, SIZE))
    rgb = rep.annotators.get("rgb")
    rgb.attach(product)
    rep.orchestrator.set_capture_on_play(False)
    return ctx, stage, rig_scale, camera_pose, rgb, product


def pixels(rgb, *, warmup=False):
    import omni.replicator.core as rep

    # On a cold RTX cache the first render product can be empty during shader compilation.
    deadline = time.monotonic() + 300
    while True:
        rep.orchestrator.step(rt_subframes=32, delta_time=0.0, pause_timeline=True)
        data = np.asarray(rgb.get_data())
        if data.size or not warmup:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("RTX produced no background frame within 300 seconds")
    if data.ndim != 3 or data.shape[:2] != (SIZE, SIZE) or data.shape[2] < 3:
        raise ValueError(f"Invalid frame {data.shape}")
    return data[:, :, :3].copy()


def save_view(directory, index, azimuth, elevation, data, central_background, threshold):
    from PIL import Image

    middle = slice(SIZE // 4, 3 * SIZE // 4)
    delta = np.abs(data[middle, middle].astype(np.int16) - central_background)
    central_hits = int(np.count_nonzero(np.max(delta, axis=2) > threshold))
    if central_hits < 64:
        raise ValueError(f"No visible specimen at angle {azimuth},{elevation}")
    frame = directory / f"view-{index:02d}.png"
    encoded = io.BytesIO()
    Image.fromarray(data).save(encoded, format="PNG", compress_level=2)
    payload = encoded.getbuffer()
    temp = frame.with_suffix(".tmp")
    temp.write_bytes(payload)
    temp.replace(frame)
    return {
        "file": frame.name,
        "azimuth": azimuth,
        "elevation": elevation,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "center_changed_pixels": central_hits,
    }


def render(path, directory, rig, angles, app):
    from pxr import Gf, Usd, UsdGeom

    directory.mkdir()
    ctx, stage, rig_scale, camera_pose, rgb, _product = rig
    src = Usd.Stage.Open(str(path))
    if not src:
        raise ValueError("USD stage did not open")
    check_gltf_uv(src)
    prim = src.GetDefaultPrim()
    if not prim:
        roots = src.GetPseudoRoot().GetChildren()
        if len(roots) != 1:
            raise ValueError("USD has no unambiguous model root")
        prim = roots[0]
    up = str(UsdGeom.GetStageUpAxis(src))
    meters = float(UsdGeom.GetStageMetersPerUnit(src))
    mount = UsdGeom.Xform.Define(stage, "/Specimen")
    pos = mount.AddTranslateOp()
    pitch = mount.AddRotateXOp()
    yaw = mount.AddRotateZOp()
    offset = UsdGeom.Xform.Define(stage, "/Specimen/Center")
    origin = offset.AddTranslateOp()
    axis = UsdGeom.Xform.Define(stage, "/Specimen/Center/Axis")
    if up == "Y":
        axis.AddRotateXOp().Set(90.0)
    axis.AddScaleOp().Set(Gf.Vec3f(meters))
    product = stage.OverridePrim("/Specimen/Center/Axis/Asset")
    reference_model(prim, product, str(path.resolve()))
    for _ in range(6):
        app.update()
    start = time.monotonic()
    while ctx.get_stage_loading_status()[2]:
        if time.monotonic() - start > 300:
            raise TimeoutError("USD dependencies did not finish loading")
        app.update()
    bbox = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    bounds = bbox.ComputeWorldBound(mount.GetPrim()).ComputeAlignedRange()
    low, high = np.array(bounds.GetMin()), np.array(bounds.GetMax())
    diagonal = float(np.linalg.norm(high - low))
    if not math.isfinite(diagonal) or diagonal <= 0 or np.any(high < low):
        raise ValueError("No valid render geometry bounds")
    origin.Set(Gf.Vec3d(*(-(low + high) / 2)))
    # Preserve physical optical thickness. Move the studio out for oversize goods only.
    scale = max(1.0, diagonal / 0.75)
    center_z = 0.11 * scale
    rig_scale.Set(Gf.Vec3f(scale))
    pos.Set(Gf.Vec3d(0.0, 0.0, center_z))
    distance = 0.56 * diagonal / math.sin(math.atan(14.0 / 46.0))
    camera_pose.Set(look((0.0, -distance, center_z), (0.0, 0.0, center_z)))
    mount.MakeInvisible()
    background = pixels(rgb, warmup=True).astype(np.int16)
    noise = np.max(np.abs(pixels(rgb).astype(np.int16) - background), axis=2)
    threshold = max(8.0, float(np.quantile(noise, 0.995)) + 4)
    mount.MakeVisible()
    views = []
    middle = slice(SIZE // 4, 3 * SIZE // 4)
    central_background = background[middle, middle]

    for i, (azimuth, elevation) in enumerate(angles):
        yaw.Set(float(-azimuth))
        pitch.Set(float(elevation))
        frame = save_view(
            directory, i, azimuth, elevation, pixels(rgb), central_background, threshold
        )
        frame["file"] = f"{directory.name}/{frame['file']}"
        views.append(frame)
    stage.RemovePrim("/Specimen")
    for _ in range(4):
        app.update()
    return views


def appearance(asset_id, model, usd, output, front_yaw, app):
    from r2s2r.real2sim.qc.reconstruction_gltf import convert

    usd, model, output = Path(usd), Path(model), Path(output)
    if not math.isfinite(front_yaw):
        raise ValueError("Specify a finite front yaw")
    glb_hash = sha256_file(model)
    original = input_files(usd)
    converted = output / "conversion" / "model.usdc"
    convert(model, converted, app)
    angles = [((front_yaw + angle) % 360, 0) for angle in (0, 90, 180, 270)] + [
        (front_yaw, 90),
        (front_yaw, -90),
    ]
    rig = setup(app)
    frames = {
        key: render(entry, output / key, rig, angles, app)
        for key, entry in (("glb", converted), ("usd", usd))
    }
    if sha256_file(model) != glb_hash or input_files(usd) != original:
        raise ValueError("Appearance inputs changed during capture")
    return {
        "spec": "r2s2r.reconstruction.appearance/v1",
        "status": "PASS",
        "asset_id": asset_id,
        "glb_sha256": glb_hash,
        "usd_sha256": original[usd.name],
        "input_files": original,
        "renderer": "Isaac Sim RTX PathTracing",
        "resolution": [SIZE, SIZE],
        "samples_per_pixel": 128,
        "front_yaw": front_yaw,
        "views": frames,
    }
