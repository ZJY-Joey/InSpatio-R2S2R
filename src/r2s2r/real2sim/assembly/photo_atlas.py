"""Bake registered phone observations into an existing product's UV coordinates."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from r2s2r.real2sim.assembly.jpeg_material import read_srgb_jpeg
from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.importers.surface_mesh import (
    metric_root,
    pinhole_camera,
    pixel_samples,
    triangles,
)


def _texels(points, faces, uv_faces, size):
    xyz = np.zeros((size, size, 3), np.float32)
    normals = np.zeros_like(xyz)
    used = np.zeros((size, size), dtype=bool)
    uv_pixels = (uv_faces * [1, -1] + [0, 1]) * size - 0.5
    for i, y, x, weights in pixel_samples(uv_pixels, size, size):
        triangle = points[faces[i]]
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        length = np.linalg.norm(normal)
        if not length:
            continue
        pos = weights @ triangle
        if np.any(used[y, x] & (np.linalg.norm(xyz[y, x] - pos, axis=1) > 1e-6)):
            raise ValueError("overlapping UV charts map different surfaces to the same texel")
        xyz[y, x], normals[y, x], used[y, x] = pos, normal / length, True
    if not used.any():
        raise ValueError("the mesh has no usable texels in this atlas")
    return xyz, normals, used


def _silhouette_profile(mask, axis, cross):
    from scipy.ndimage import gaussian_filter1d

    y, x = np.nonzero(mask)
    p = np.column_stack((x, y))
    along, across = p @ axis, p @ cross
    start, span = along.min(), np.ptp(along)
    if span < 2:
        raise ValueError("appearance registration needs an extended silhouette")
    bins = np.rint(100 * (along - start) / span).astype(int)
    low = np.full(101, np.inf)
    high = np.full(101, -np.inf)
    np.minimum.at(low, bins, across)
    np.maximum.at(high, bins, across)
    samples = np.arange(101)
    valid = np.isfinite(low)
    edges = [
        gaussian_filter1d(np.interp(samples, samples[valid], a[valid]), 1.4) for a in (low, high)
    ]
    return start, span, *edges


def _texture_registration(xy, model_mask, photo_mask, direction):
    length = np.linalg.norm(direction)
    if length < 2 or not model_mask.any():
        raise ValueError("appearance registration axis is end-on or outside the image")
    axis = direction / length
    cross = np.array([-axis[1], axis[0]])
    start, span, low, high = _silhouette_profile(model_mask, axis, cross)
    other_start, other_span, left, right = _silhouette_profile(photo_mask, axis, cross)
    t = (xy @ axis - start) / span
    low, high, left, right = (
        np.interp(100 * t, np.arange(101), a) for a in (low, high, left, right)
    )
    across = (xy @ cross - low) / np.maximum(1, high - low)
    return (other_start + t * other_span)[:, None] * axis + (left + across * (right - left))[
        :, None
    ] * cross


def _observe(base, view, vertices, faces, xyz, normals, used):
    import cv2

    photo, mask_path = (base / view[key] for key in ("photo", "mask"))
    image = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None or mask.shape != image.shape[:2] or not mask.any():
        raise ValueError("each JPEG needs a matching nonempty foreground mask")
    image, colour = read_srgb_jpeg(photo, image)
    k, rot, trans = pinhole_camera(view)

    def project(points):
        camera = points @ rot.T + trans
        if np.any(camera[:, 2] <= 0):
            raise ValueError("the selected product must be in front of its texture camera")
        pix = camera @ k.T
        return pix[:, :2] / pix[:, 2, None], camera[:, 2]

    vert_xy, depths = project(vertices)
    h, w = mask.shape
    nearest = np.full((h, w), np.inf)
    for i, y, x, weights in pixel_samples(vert_xy[faces], w, h):
        inv_z = weights @ (1.0 / depths[faces[i]])
        nearest[y, x] = np.minimum(nearest[y, x], 1.0 / inv_z)
    pos = xyz[used]
    xy, z = project(pos)
    pixels = np.zeros((*used.shape, 2), np.float32)
    sample_xy = xy
    if "texture_axis" in view:
        axis = np.asarray(view["texture_axis"], float)
        if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1):
            raise ValueError("texture_axis must be a unit vector in the asset frame")
        center = (vertices.min(0) + vertices.max(0)) / 2
        reach = (vertices - center) @ axis
        ends, _ = project(center + np.array([reach.min(), reach.max()])[:, None] * axis)
        sample_xy = _texture_registration(xy, np.isfinite(nearest), mask, ends[1] - ends[0])
    pixels[used] = sample_xy
    sample = cv2.remap(image, pixels, None, cv2.INTER_LINEAR)
    distance = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    edge = cv2.remap(distance, pixels, None, cv2.INTER_LINEAR)[used]
    ix, iy = np.rint(xy).astype(int).T
    hit = nearest[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
    direction = -rot.T @ trans - pos
    facing = np.sum(direction * normals[used], axis=1) / np.linalg.norm(direction, axis=1)
    seen = (
        (edge >= 2)
        & np.isfinite(hit)
        & (z <= hit + 0.001)
        & (facing > 0.16)
        & (ix >= 0)
        & (ix < w)
        & (iy >= 0)
        & (iy < h)
    )
    q = np.zeros(used.shape, np.float32)
    q[used] = np.where(seen, np.maximum(facing, 0) ** 2 * np.sqrt(k[0, 0] * k[1, 1]) / z, 0)
    return (
        sample,
        q,
        {
            "photo_sha256": sha256_file(photo),
            "mask_sha256": sha256_file(mask_path),
            "colour": colour,
            "size_px": [w, h],
            "appearance_registration_p95_px": float(
                np.percentile(np.linalg.norm(sample_xy[seen] - xy[seen], axis=1), 95)
            )
            if seen.any()
            else None,
        },
    )


def _select(samples, scores, normals, panels):
    import cv2

    # A broad bright, desaturated patch is suspect only if a second visible view
    # provides a darker, more chromatic observation. Preserve unsupported white print.
    hsv = [cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32) / 255 for img in samples]
    fields = [cv2.GaussianBlur(h[:, :, 1:], (0, 0), 3) for h in hsv]
    original = np.asarray(scores)
    quality = original.copy()
    for i, field in enumerate(fields):
        glare = np.zeros(field.shape[:2], bool)
        for j, other in enumerate(fields):
            glare |= (
                (original[j] > original[i] * 0.25)
                & (field[:, :, 1] > other[:, :, 1] + 0.16)
                & (field[:, :, 0] + 0.17 < other[:, :, 0])
                & (field[:, :, 1] > 0.76)
            )
        quality[i, glare] *= 0.28
    for panel in panels:
        index = panel["view"] - 1
        normal = np.asarray(panel["normal"], float)
        cutoff = panel["min_cos"]
        if (
            not 0 <= index < len(quality)
            or normal.shape != (3,)
            or not np.isclose(np.linalg.norm(normal), 1)
            or not 0 <= cutoff <= 1
        ):
            raise ValueError("invalid preferred print panel")
        region = (normals @ normal >= cutoff) & (quality[index] > 0)
        quality[:, region] = 0
        quality[index, region] = original[index, region]
    smooth = np.stack([cv2.GaussianBlur(q, (0, 0), 3) for q in quality])
    winner = (
        1 + np.argmax(np.where(quality > 0, 0.8 * smooth + 0.2 * quality, -1), axis=0)
    ).astype(np.uint8)
    winner[quality.max(axis=0) <= 0] = 0
    return winner


def _area_fractions(points, faces, uv_faces, owners, count):
    """Estimate observed physical area by equally weighted interior samples on each triangle."""
    areas = (
        np.linalg.norm(
            np.cross(
                points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
            ),
            axis=1,
        )
        / 2
    )
    total = np.zeros(count + 1)
    u, v = np.meshgrid((np.arange(10) + 1 / 3) / 10, (np.arange(10) + 1 / 3) / 10)
    inside = u + v < 1
    weights = np.column_stack((1 - u[inside] - v[inside], u[inside], v[inside]))
    for area, tri in zip(areas, uv_faces, strict=True):
        uv = weights @ tri
        x = np.clip((uv[:, 0] * owners.shape[1]).astype(int), 0, owners.shape[1] - 1)
        y = np.clip(((1 - uv[:, 1]) * owners.shape[0]).astype(int), 0, owners.shape[0] - 1)
        total += area * np.bincount(owners[y, x], minlength=count + 1) / len(x)
    return (total / total.sum()).tolist()


def _bind_atlas(overlay, mesh_path):
    """Specialize each bound material locally. Preserve other meshes and non-colour inputs."""
    from pxr import Sdf, UsdShade

    from r2s2r.real2sim.assembly.photo_assets import _material

    mesh = overlay.GetPrimAtPath(mesh_path)
    binding = UsdShade.MaterialBindingAPI(mesh)
    nodes = [mesh, *(subset.GetPrim() for subset in binding.GetMaterialBindSubsets())]
    # Resolve original materials before changing the binding inherited by subsets.
    originals = [UsdShade.MaterialBindingAPI(node).ComputeBoundMaterial() for node in nodes]
    cache = {}
    for index, (node, (original, relation)) in enumerate(zip(nodes, originals, strict=True)):
        key = str(original.GetPath()) if original else None
        if key not in cache:
            path = f"{mesh_path}/PhotoAtlasLook{index}"
            if overlay.GetPrimAtPath(path):
                raise ValueError(f"material path already exists: {path}")
            if not original:
                mat = _material(overlay, path, [1.0, 1.0, 1.0], "base_color.png")
            else:
                mat = UsdShade.Material.Define(overlay, path)
                mat.SetBaseMaterial(original)
                shader = mat.ComputeSurfaceSource()[0]
                if (
                    not shader
                    or shader.GetIdAttr().Get() != "UsdPreviewSurface"
                    or not shader.GetPath().HasPrefix(mat.GetPath())
                ):
                    raise ValueError("expected a material-local UsdPreviewSurface")
                uv = UsdShade.Shader.Define(overlay, path + "/AtlasCoords")
                uv.CreateIdAttr("UsdPrimvarReader_float2")
                uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                reader = UsdShade.Shader.Define(overlay, path + "/AtlasColour")
                reader.CreateIdAttr("UsdUVTexture")
                reader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                    Sdf.AssetPath("base_color.png")
                )
                reader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                reader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                    uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
                )
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                    reader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                )
            cache[key] = mat
        local = UsdShade.MaterialBindingAPI.Apply(node)
        strength = (
            UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(relation)
            if relation
            else UsdShade.Tokens.weakerThanDescendants
        )
        local.Bind(cache[key], strength)
        if local.ComputeBoundMaterial()[0].GetPrim() != cache[key].GetPrim():
            raise ValueError(f"cannot override the render material on {node.GetPath()}")
    return [str(mat.GetPath()) for mat in cache.values()]


def _bake(spec, base, target):
    import cv2
    from pxr import Usd, UsdGeom, UsdPhysics

    source = (base / spec["usd"]).resolve(strict=True)
    stage = Usd.Stage.Open(str(source))
    root = metric_root(stage)
    prim = stage.GetPrimAtPath(spec["mesh"])
    if not prim or not prim.GetPath().HasPrefix(root.GetPath()):
        raise ValueError("texture mesh must be inside the product")
    points, faces, corners = triangles(prim, root, UsdGeom.XformCache())
    uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    if not uv or uv.GetInterpolation() not in ("vertex", "varying", "faceVarying"):
        raise ValueError("provide vertex or face-varying st coordinates")
    st = np.asarray(uv.ComputeFlattened(), float)
    mapping = corners if uv.GetInterpolation() == "faceVarying" else faces
    if (
        st.ndim != 2
        or st.shape[1] != 2
        or len(st) <= mapping.max()
        or not np.isfinite(st).all()
        or np.any(st < 0)
        or np.any(st > 1)
    ):
        raise ValueError("st must be an unwrapped atlas within [0,1]")
    size = spec.get("size_px", 1024)
    if not isinstance(size, int) or not 2 <= size <= 2048:
        raise ValueError("expected a square atlas of 2 to 2048 pixels")
    views = spec["views"]
    if not 1 <= len(views) <= 254:
        raise ValueError("provide 1 to 254 registered views")
    prior = np.asarray(spec["prior_srgb"])
    if (
        prior.shape != (3,)
        or not np.issubdtype(prior.dtype, np.integer)
        or np.any((prior < 0) | (prior > 255))
    ):
        raise ValueError("prior_srgb must contain three sRGB bytes")
    uv_faces = st[mapping]
    xyz, normals, used = _texels(points, faces, uv_faces, size)
    samples, scores, info = zip(
        *[_observe(base, v, points, faces, xyz, normals, used) for v in views], strict=True
    )
    winner = _select(samples, scores, normals, spec.get("panels", []))
    if not np.any(winner):
        raise ValueError("no photographed texel survived the mask and visibility checks")
    image = np.full(xyz.shape, prior[::-1], np.uint8)
    for i, sample in enumerate(samples, 1):
        take = winner == i
        image[take] = sample[take]
    # Fill padding for texture filtering; the provenance map keeps it outside the surface.
    from scipy.ndimage import distance_transform_edt

    nearest = distance_transform_edt(~used, return_distances=False, return_indices=True)
    image[~used] = image[nearest[0][~used], nearest[1][~used]]
    observed = float(np.count_nonzero(winner) / np.count_nonzero(used))
    area = _area_fractions(points, faces, uv_faces, winner, len(views))
    winner[~used] = 255
    for name, img in (("base_color.png", image), ("source_view.png", winner)):
        if not cv2.imwrite(str(target / name), img):
            raise OSError(f"could not write {name}")
    overlay = Usd.Stage.CreateNew(str(target / "appearance.usda"))
    overlay.GetRootLayer().subLayerPaths = [os.path.relpath(source, target)]
    overlay.SetDefaultPrim(overlay.GetPrimAtPath(root.GetPath()))
    UsdGeom.SetStageUpAxis(overlay, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(overlay, UsdGeom.GetStageMetersPerUnit(stage))
    UsdPhysics.SetStageKilogramsPerUnit(overlay, UsdPhysics.GetStageKilogramsPerUnit(stage))
    materials = _bind_atlas(overlay, prim.GetPath())
    overlay.GetRootLayer().Save()
    return {
        "profile": "registered_photo_atlas/v1",
        "usd_sha256": sha256_file(source),
        "views": info,
        "observed_uv_fraction": observed,
        "material_overrides": materials,
        "estimated_surface_area_fractions": area,
        "prior_srgb": prior.tolist(),
        "source_map": "0 material prior, 1-based photo index, 255 padding",
        "colour_source": "estimated from JPEG; controlled cross-light validation unavailable",
        "base_color_sha256": sha256_file(target / "base_color.png"),
        "source_map_sha256": sha256_file(target / "source_view.png"),
    }


def bake(spec: str, destination: str | Path = "atlas") -> dict:
    """Bake into a new atlas/ directory beside the job, publishing the overlay and receipt together."""
    path = Path(spec).resolve()
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        target = Path(tmp)
        # Use a sibling of the final directory for relative USD sublayer paths.
        result = _bake(json.loads(path.read_text(encoding="utf-8")), path.parent, target)
        result["spec_sha256"] = sha256_file(path)
        (target / "appearance.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        target.rename(destination)
    return result
