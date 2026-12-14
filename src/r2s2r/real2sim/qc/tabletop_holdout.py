"""Compare one frozen whole-table view with its native RGB, semantic IDs and axial depth."""

from itertools import combinations
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.station_rig import sha256_file


def _verdict(states):
    return "REWORK" if "REWORK" in states else "UNVERIFIED" if "UNVERIFIED" in states else "PASS"


def _bounded(value, limit, minimum=False):
    if value is None or limit is None:
        return "UNVERIFIED"
    ok = value >= limit if minimum else value <= limit
    return "PASS" if ok else "REWORK"


def _mask(path, shape):
    import cv2

    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if (
        array is None
        or array.shape != shape
        or array.dtype != np.uint8
        or not np.isin(array, (0, 1, 255)).all()
    ):
        raise ValueError(f"expected a binary mask on the original image grid: {path.name}")
    return array > 0


def _depth(reference, native, observed, rendered, limit):
    measured = (
        (observed & (reference > 0) & (reference < 65535))
        if reference is not None
        else np.zeros_like(observed)
    )
    valid = measured & rendered & np.isfinite(native) & (native > 0)
    count = int(valid.sum())
    error = float(np.median(abs(1000.0 * native[valid] - reference[valid]))) if count else None
    return {
        "status": _bounded(error, limit),
        "sensor_valid_pixels": int(measured.sum()),
        "valid_pixels": count,
        "median_abs_mm": error,
    }


def _top_face(mask, depth, camera):
    # Backproject native axial depth. Keep the z=0 top, excluding vertical slab faces.
    k = np.asarray(camera["K"])
    tf = np.asarray(camera["T_optical_world"])
    normal = tf[:3, 2]
    y, x = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    z = depth[y, x]
    dx, dy = normal[0] / k[0, 0], normal[1] / k[1, 1]
    height = (
        z * ((x + 0.5 - k[0, 2]) * dx + (y + 0.5 - k[1, 2]) * dy + normal[2]) - normal @ tf[:3, 3]
    )
    # Allow half a pixel of raster sampling uncertainty and float depth roundoff.
    top = np.zeros_like(mask)
    top[y, x] = abs(height) <= z * (0.5 * (abs(dx) + abs(dy)) + 1e-6) + 1e-6
    return top


def _edge(top, objects, segments, overlay, limit):
    import cv2
    from scipy.spatial import cKDTree

    outlines = cv2.findContours(top.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    boundary = np.zeros_like(top, np.uint8)
    cv2.drawContours(boundary, outlines, -1, 1, 1)
    boundary[[0, -1], :] = 0
    boundary[:, [0, -1]] = 0
    boundary[cv2.dilate(objects.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    contour = np.column_stack(np.nonzero(boundary)[::-1])
    overlay[boundary > 0] = (255, 180, 0)
    samples = []
    for a, b in np.asarray(segments, float):
        samples.extend(np.linspace(a, b, int(np.ceil(np.linalg.norm(b - a))) + 1))
        cv2.line(
            overlay, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), (0, 230, 255), 1
        )
    distances = cKDTree(contour).query(samples)[0] if len(contour) else []
    p95 = float(np.percentile(distances, 95)) if len(distances) else None
    return {
        "status": _bounded(p95, limit) if len(contour) else "REWORK",
        "p95_px": p95,
        "mean_px": float(np.mean(distances)) if len(distances) else None,
        "reference_samples": len(samples),
    }


def compare(out: Path, renders: Path, tabletop: dict, receipt: dict) -> dict:
    """Score original pixels without fitting any transform, geometry or image shift."""
    import cv2

    held = tabletop.get("holdout")
    if held is None:
        return {"status": "UNVERIFIED", "reason": "no independently registered tabletop holdout"}
    view = receipt["views"][held["photo_sha256"]]
    limits = held.get("limits", {})
    shape = tuple(held["size_px"][::-1])

    def evidence(file, expected):
        path = out / file
        if sha256_file(path) != expected:
            raise ValueError("tabletop holdout evidence changed after intake")
        return path

    photo = evidence(held["photo"], held["photo_sha256"])
    overlay = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    if overlay is None or overlay.shape[:2] != shape or view["size_px"] != held["size_px"]:
        raise ValueError("expected the unscaled registered photo and native render grid")
    rendered_rgb = cv2.imread(str(renders / view["reference"]), cv2.IMREAD_COLOR)
    if rendered_rgb is None or rendered_rgb.shape != overlay.shape:
        raise ValueError("missing native RGB on the registered grid")
    native = np.load(renders / view["axial_depth_m"], allow_pickle=False)
    if native.shape != shape or native.dtype != np.float32:
        raise ValueError("expected native float32 axial depth on the registered grid")
    reference = None
    if "depth_mm" in held:
        path = evidence(held["depth_mm"], held["depth_mm_sha256"])
        reference = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if reference is None or reference.shape != shape or reference.dtype != np.uint16:
            raise ValueError("expected aligned uint16 axial depth in millimetres")
    depth_limit = limits.get("max_median_depth_error_mm")
    top = _top_face(
        _mask(renders / view["table_mask"], shape), native, tabletop["cameras"][held["camera"]]
    )
    table_region = np.zeros(shape, bool)
    if "table_depth_mask" in held:
        table_region = _mask(
            evidence(held["table_depth_mask"], held["table_depth_mask_sha256"]), shape
        )
    table_depth = _depth(reference, native, table_region, top, depth_limit)

    products, centres = {}, {}
    occupied = np.zeros(shape, bool)
    for name, file in held["masks"].items():
        real = _mask(evidence(file, held["mask_sha256"][name]), shape)
        sim = _mask(renders / view["products"][name]["mask"], shape)
        occupied |= sim
        iou = float((real & sim).sum() / (real | sim).sum()) if real.any() else None
        state = _bounded(iou, limits.get("min_object_iou"), minimum=True)
        if real.any() and not sim.any():
            state = "REWORK"
        centres[name] = [
            np.array([x.mean() for x in np.nonzero(mask)[::-1]]) if mask.any() else None
            for mask in (real, sim)
        ]
        for mask, colour in ((real, (255, 255, 255)), (sim, (60, 240, 90))):
            lines = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            cv2.drawContours(overlay, lines, -1, colour, 1)
        products[name] = {
            "status": state,
            "iou": iou,
            "depth": _depth(reference, native, real, sim, depth_limit),
        }
    edge = _edge(
        top, occupied, held["table_edges_px"], overlay, limits.get("max_table_edge_p95_px")
    )
    pairs = []
    for a, b in combinations(centres, 2):
        distances = [
            float(np.linalg.norm(x - y)) if x is not None and y is not None else None
            for x, y in zip(centres[a], centres[b], strict=True)
        ]
        delta = abs(distances[0] - distances[1]) if None not in distances else None
        pairs.append(
            {
                "products": [a, b],
                "reference_px": distances[0],
                "rendered_px": distances[1],
                "abs_error_px": delta,
                "status": _bounded(delta, limits.get("max_pair_error_px")),
            }
        )
    layout = _verdict(
        [edge["status"], *(r["status"] for r in products.values()), *(p["status"] for p in pairs)]
    )
    depth = _verdict([table_depth["status"], *(r["depth"]["status"] for r in products.values())])
    if not cv2.imwrite(str(renders / "tabletop-overlay.png"), overlay):
        raise OSError("could not write the tabletop overlay")
    return {
        "status": _verdict([layout, depth])
        if reference is not None or depth_limit is not None
        else layout,
        "layout_status": layout,
        "depth_status": depth,
        "limits": limits,
        "photo_sha256": held["photo_sha256"],
        "camera": held["camera"],
        "size_px": held["size_px"],
        "table_edge": edge,
        "table_depth": table_depth,
        "products": products,
        "pairs": pairs,
        "render": view["reference"],
        "axial_depth_m": view["axial_depth_m"],
        "table_mask": view["table_mask"],
        "overlay": "tabletop-overlay.png",
    }
