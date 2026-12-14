"""Read polygonal USD surfaces in the default prim's metric frame and sample projected triangles."""

from __future__ import annotations

import numpy as np


def triangles(prim, root, cache):
    """Return asset-frame points, triangles and their original face-corner indices."""
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    if (
        not mesh
        or mesh.GetSubdivisionSchemeAttr().Get() != "none"
        or mesh.GetHoleIndicesAttr().Get()
    ):
        raise ValueError(f"expected a polygon mesh without subdivision or holes: {prim.GetPath()}")
    cloud = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    if (
        cloud.ndim != 2
        or cloud.shape[1] != 3
        or not np.isfinite(cloud).all()
        or not len(counts)
        or min(counts) < 3
        or sum(counts) != len(indices)
        or indices.min() < 0
        or indices.max() >= len(cloud)
    ):
        raise ValueError(f"invalid mesh topology: {prim.GetPath()}")
    transform = np.asarray(cache.GetLocalToWorldTransform(prim)) @ np.linalg.inv(
        np.asarray(cache.GetLocalToWorldTransform(root))
    )
    points = cloud @ transform[:3, :3] + transform[3, :3]
    corners = []
    start = 0
    for count in counts:
        if count > 3:
            face = points[indices[start : start + count]]
            edges = np.roll(face, -1, axis=0) - face
            turns = np.cross(edges, np.roll(edges, -1, axis=0))
            normal = turns.sum(axis=0)
            length = np.linalg.norm(normal)
            if (
                not length
                or np.min(turns @ (normal / length)) < -1e-12
                or np.max(np.abs((face - face[0]) @ (normal / length))) > 1e-7
            ):
                raise ValueError(f"triangulate non-convex or non-planar faces: {prim.GetPath()}")
        corners.extend((start, start + i, start + i + 1) for i in range(1, count - 1))
        start += count
    corners = np.asarray(corners)
    if (mesh.GetOrientationAttr().Get() == "leftHanded") != (np.linalg.det(transform[:3, :3]) < 0):
        corners = corners[:, [0, 2, 1]]
    return points, indices[corners], corners


def metric_root(stage):
    """Accept a Z-up, metre stage with a rigid default-prim transform."""
    from pxr import UsdGeom

    root = stage.GetDefaultPrim()
    if (
        not root
        or UsdGeom.GetStageUpAxis(stage) != "Z"
        or UsdGeom.GetStageMetersPerUnit(stage) != 1
    ):
        raise ValueError("expected a Z-up, metre USD with a default prim")
    axes = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(root))[:3, :3]
    if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6) or np.linalg.det(axes) <= 0:
        raise ValueError("the product root must have a rigid, right-handed transform")
    return root


def pixel_samples(triangles_xy, width, height):
    """Yield covered integer pixel centres and barycentric weights for each 2D triangle."""
    for i, points in enumerate(triangles_xy):
        a, b, c = points
        u, v = b - a, c - a
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1e-12:
            continue
        lo = np.maximum(0, np.ceil(points.min(0))).astype(int)
        hi = np.minimum([width - 1, height - 1], np.floor(points.max(0))).astype(int)
        if np.any(lo > hi):
            continue
        y, x = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
        dx, dy = x - a[0], y - a[1]
        s = (dx * v[1] - dy * v[0]) / det
        t = (dy * u[0] - dx * u[1]) / det
        keep = (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9)
        s, t = s[keep], t[keep]
        yield i, y[keep], x[keep], np.column_stack((1 - s - t, s, t))


def pinhole_camera(view):
    k = np.asarray(view["K"], dtype=float)
    pose = np.asarray(view["T_optical_asset"], dtype=float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
    ):
        raise ValueError("invalid pinhole intrinsics")
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(pose[:3, :3]) <= 0
    ):
        raise ValueError("expected a right-handed rigid asset-to-optical transform")
    return k, pose[:3, :3], pose[:3, 3]
