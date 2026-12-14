"""Budgeted convex contacts for a closed, sectioned solid. All coordinates are metres."""

from __future__ import annotations

import numpy as np


def hull(points):
    """Return outward-oriented triangular faces and only the vertices on a convex hull."""
    from scipy.spatial import ConvexHull

    poly = ConvexHull(points)
    faces = poly.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), poly.equations[:, :3]) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    used = np.unique(faces)
    return points[used], np.searchsorted(used, faces), poly.volume


def fit_sections(points, faces, axis: int, budget: int):
    """Minimize total convex volume among contiguous axial slabs with a fixed part budget.

    End planes intersect the actual source triangles. The fit uses no acceptance rays.
    Reject disconnected cross-sections and cavities, whose empty space is functional.
    """
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if axis not in (0, 1, 2) or type(budget) is not int or not 1 <= budget <= 20:
        raise ValueError("expected a section axis and a 1-20 convex-piece budget")
    mesh = trimesh.Trimesh(vertices=points, faces=faces, process=True)
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError("section repair needs one closed, consistently oriented solid")
    points = np.asarray(mesh.vertices)
    along = points[:, axis]
    levels = np.unique(along)
    # A dense scan gets bounded fitting cost. Meshes authored as rings keep their breakpoints.
    levels = levels[np.r_[True, np.diff(levels) > max(np.ptp(along) * 1e-8, 1e-12)]]
    if len(levels) > 33:
        levels = np.linspace(along.min(), along.max(), 33)
    levels[-1] = along.max()
    normal = np.eye(3)[axis]
    edges = points[mesh.edges_unique]
    sections = []
    for value in levels:
        a, b = edges[:, 0], edges[:, 1]
        crosses = (a[:, axis] - value) * (b[:, axis] - value) < 0
        a, b = a[crosses], b[crosses]
        t = (value - a[:, axis]) / (b[:, axis] - a[:, axis])
        cut = a + t[:, None] * (b - a)
        sections.append(np.vstack([points[along == value], cut]))
    for value in (levels[:-1] + levels[1:]) / 2:
        segments = trimesh.intersections.mesh_plane(mesh, normal, value * normal)
        tolerance = np.ptp(along) * 1e-8
        _, ids = np.unique(
            np.rint(segments.reshape(-1, 3) / tolerance).astype(np.int64),
            axis=0,
            return_inverse=True,
        )
        pairs = np.unique(np.sort(ids.reshape(-1, 2), axis=1), axis=0)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        if not len(pairs):
            raise ValueError("empty cross-section")
        net = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])))
        size = int(pairs.max()) + 1
        net.resize((size, size))
        if connected_components(net, directed=False, return_labels=False) != 1 or not np.all(
            np.bincount(pairs.ravel()) == 2
        ):
            raise ValueError("multiple or open transverse loops require a cavity-aware repair")
    n = len(levels)
    cost = np.full((n, n), np.inf)
    pieces = {}
    for start in range(n - 1):
        for stop in range(start + 1, n):
            inside = points[(along > levels[start]) & (along < levels[stop])]
            vertices = np.unique(np.vstack([sections[start], inside, sections[stop]]), axis=0)
            v, f, volume = hull(vertices)
            if len(v) <= 255:
                pieces[start, stop] = (v, f)
                cost[start, stop] = volume
    scores = np.full((budget + 1, n), np.inf)
    parent = np.zeros_like(scores, int)
    scores[0, 0] = 0
    for count in range(1, budget + 1):
        options = scores[count - 1, :, None] + cost
        parent[count] = np.argmin(options, axis=0)
        scores[count] = options.min(axis=0)
    best = scores[:, -1].min()
    if not np.isfinite(best):
        raise ValueError("no partition fits the vertex and convex-piece budgets")
    count = int(np.flatnonzero(scores[:, -1] <= best + max(best * 1e-8, 1e-18))[0])
    intervals = []
    stop = n - 1
    while count:
        start = int(parent[count, stop])
        intervals.append((start, stop))
        stop, count = start, count - 1
    intervals.reverse()
    volume = float(sum(cost[p] for p in intervals))
    return [pieces[p] for p in intervals], {
        "method": "minimum summed convex volume over axial slabs",
        "axis": "xyz"[axis],
        "budget": budget,
        "slabs_m": [[float(levels[a]), float(levels[b])] for a, b in intervals],
        "visual_volume_m3": float(mesh.volume),
        "hull_volume_m3": volume,
    }


def split_cooked_parts(parts, cooking, axis, budget):
    """Use spare shapes on the most altered cooked parts, preserving their exact convex union."""
    output = []
    splits = []
    spare = budget - len(parts)
    ranks = sorted(
        parts,
        key=lambda k: max(
            cooking[k]["inward_plane_error_mm"], cooking[k]["outward_plane_error_mm"]
        ),
        reverse=True,
    )
    for key in ranks:
        points, faces = parts[key]
        score = max(cooking[key]["inward_plane_error_mm"], cooking[key]["outward_plane_error_mm"])
        if spare <= 0 or score <= 1e-6:
            output.append((points, faces))
            continue
        # Cut across the angular footprint. A transverse split reduces the cooked hull's
        # vertex count without moving the original contact boundary or bridging a recess.
        dims = [d for d in range(3) if d != axis]
        dim = dims[np.argmax(np.ptp(points[:, dims], axis=0))]
        cut = (points[:, dim].min() + points[:, dim].max()) * 0.5
        edges = np.unique(
            np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1),
            axis=0,
        )
        a, b = points[edges[:, 0]], points[edges[:, 1]]
        crossing = (a[:, dim] - cut) * (b[:, dim] - cut) < 0
        a, b = a[crossing], b[crossing]
        intersections = a + ((cut - a[:, dim]) / (b[:, dim] - a[:, dim]))[:, None] * (b - a)
        halves = [
            hull(np.unique(np.vstack([points[side], intersections]), axis=0))
            for side in [points[:, dim] <= cut, points[:, dim] >= cut]
        ]
        total = hull(points)[2]
        if not np.isclose(sum(h[2] for h in halves), total, rtol=1e-7, atol=1e-16):
            raise ValueError("splitting altered the reference contact volume")
        output.extend((v, f) for v, f, _ in halves)
        spare -= 1
        splits.append(
            {
                "part": key,
                "plane_axis": "xyz"[dim],
                "plane_m": float(cut),
                "cooked_plane_error_mm": score,
            }
        )
    return output, {
        "method": "split changed cooked hulls without changing their authored union",
        "splits": splits,
        "budget": budget,
        "input_parts": len(parts),
        "output_parts": len(output),
    }
