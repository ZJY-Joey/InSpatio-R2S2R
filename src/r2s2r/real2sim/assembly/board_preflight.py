"""Measure orthographic drawings in board pixels before visual sign-off."""

from __future__ import annotations

from math import ceil
from pathlib import Path

from r2s2r.real2sim.assembly import design_dimensions, design_sheet


def _background(pixels, panels):
    """Sample the margins inside each cell, clear of grid lines and centered subjects."""
    import numpy as np

    patches = []
    for panel in panels.values():
        x, y, r, b = panel["box_px"]
        inset = max(2, min(r - x, b - y) // 50)
        for left in (x + inset, r - 2 * inset):
            for top in (y + inset, b - 2 * inset):
                patches.append(pixels[top : top + inset, left : left + inset].reshape(-1, 3))
    sample = np.concatenate(patches)
    colors, counts = np.unique(sample // 16, axis=0, return_counts=True)
    modal = colors[counts.argmax()]
    return np.median(sample[(sample // 16 == modal).all(axis=1)], axis=0)


def _components(pixels, background, distance):
    """Retain separate artwork islands, suppressing single-pixel dividers and dust."""
    import cv2
    import numpy as np

    mask = (abs(pixels.astype(np.int16) - background).max(axis=2) > distance).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype="uint8"))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(9, mask.size // 200000)
    keep[0] = False
    boxes = [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h, _ in stats[keep]]
    return keep[labels], boxes


def _intersection(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def _bounds(mask, panel):
    import numpy as np

    x, y, r, b = panel
    yy, xx = np.nonzero(mask[y:b, x:r])
    if not len(xx):
        return None
    return [x + int(xx.min()), y + int(yy.min()), x + int(xx.max()) + 1, y + int(yy.max()) + 1]


def _edge_contacts(components, panels):
    for bounds in components:
        overlaps = {face: _intersection(bounds, row["box_px"]) for face, row in panels.items()}
        owner = max(
            overlaps,
            key=lambda f: (
                max(0, overlaps[f][2] - overlaps[f][0]) * max(0, overlaps[f][3] - overlaps[f][1])
            ),
        )
        inside = overlaps[owner]
        overflow = max(abs(a - b) for a, b in zip(bounds, inside, strict=True))
        at_panel_edge = any(a == b for a, b in zip(inside, panels[owner]["box_px"], strict=True))
        if at_panel_edge:
            yield owner, bounds, overflow


def _crop_findings(components, strong_components, panels, canvas):
    strong_contacts = list(_edge_contacts(strong_components, panels))
    defects = []
    for owner, bounds, overflow in _edge_contacts(components, panels):
        # A strong-contrast island lies inside its weak-contrast envelope. Require
        # that island to cross the same cell before treating a halo as clipped ink.
        confirmed = max(
            (
                span
                for face, island, span in strong_contacts
                if face == owner and _intersection(bounds, island) == island
            ),
            default=0,
        )
        defects.append(
            {
                "code": "flat_crop" if owner == "print" else "panel_crop",
                "face": owner,
                "severity": "repair" if confirmed > 2 else "review",
                "bounds_px": bounds,
                "panel_px": panels[owner]["box_px"],
                "overflow_px": overflow,
                "confirmed_overflow_px": confirmed,
                "tolerance_px": 2,
                "touches_canvas": any(a == b for a, b in zip(bounds, canvas, strict=True)),
            }
        )
    return defects


def inspect(board: Path, sheet: dict, intake: dict) -> dict:
    """Locate the ink against the predominant backdrop and compare like physical axes.

    All boxes are absolute half-open board coordinates. Clipping across panel boundaries
    is measurable. A dark background, highlights, pale ink and shadows can make the
    contour ambiguous; competing threshold results flag those measurements for review.
    """
    import numpy as np

    template = intake["board_template"]
    basis = intake["dimension_basis"]["overall"]
    pixels = np.asarray(design_sheet._board_pixels(board))
    background = _background(pixels, sheet["panels"])
    light, components = _components(pixels, background, 18)
    dark, strong_components = _components(pixels, background, 36)
    panels = {}
    by_axis = {"W": [], "D": [], "H": []}
    defects = _crop_findings(
        components, strong_components, sheet["panels"], [0, 0, *sheet["size_px"]]
    )
    # A uniform resize changes px/mm equally on both axes. Letterboxing can use the
    # shorter of the two canvas scale factors without distorting the physical unit.
    resize = min(a / b for a, b in zip(sheet["size_px"], template["size_px"], strict=True))
    scale = resize * template["px_per_mm"]
    for face, panel in sheet["panels"].items():
        box = panel["box_px"]
        outer, inner = _bounds(light, box), _bounds(dark, box)
        row = panels[face] = {"panel_px": box, "bounds_px": outer}
        if outer is None or inner is None:
            cell = pixels[box[1] : box[3], box[0] : box[2]]
            empty = outer is None and int(np.ptp(cell.astype(np.int16), axis=(0, 1)).max()) < 3
            defects.append(
                {
                    "code": "empty_panel" if empty else "uncertain_contour",
                    "severity": "repair" if empty else "review",
                    "face": face,
                    "panel_px": box,
                }
            )
            continue
        error = max(abs(a - b) for a, b in zip(outer, inner, strict=True))
        # Two edge samples contribute to a span. Allow one pixel of sampling at each edge.
        edge = max(2, error * 2)
        row["edge_uncertainty_px"] = edge
        if error > max(4, 0.03 * max(outer[2] - outer[0], outer[3] - outer[1])):
            defects.append(
                {
                    "code": "uncertain_contour",
                    "severity": "review",
                    "face": face,
                    "bounds_px": outer,
                    "alternate_bounds_px": inner,
                }
            )
            continue
        if face == "print":
            continue
        row["axes"] = {}
        for i, axis in enumerate(template["views"][face]["axes"]):
            length = outer[i + 2] - outer[i]
            spec = basis[axis]
            low, high = design_dimensions.span(spec)
            # This is a design reference, not a metrology image. Estimated objects also
            # have less certain projected extents than a measured or dimensioned drawing.
            drawing_slack = 0.06 if spec["source_type"] in {"inferred", "photo_estimate"} else 0.03
            expected = [round(low * scale, 2), round(high * scale, 2)]
            limit = ceil(edge + max(drawing_slack * high * scale, spec["tolerance_mm"] * scale))
            row["axes"][axis] = {
                "measured_px": length,
                "expected_px": expected,
                "tolerance_px": limit,
            }
            if not expected[0] - limit <= length <= expected[1] + limit:
                defects.append(
                    dict(
                        code="template_scale",
                        severity="repair",
                        face=face,
                        axis=axis,
                        bounds_px=outer,
                        **row["axes"][axis],
                    )
                )
            by_axis[axis].append((length, face, edge, drawing_slack))

    for axis, observations in by_axis.items():
        if len(observations) < 2:
            continue
        lo, hi = min(observations), max(observations)
        # Compare two drawings of the *same* object. Physical dimension uncertainty
        # is shared; only the drawing allowance and both contour errors enter here.
        limit = ceil(lo[2] + hi[2] + hi[3] * hi[0])
        if hi[0] - lo[0] > limit:
            defects.append(
                {
                    "code": "common_scale",
                    "severity": "repair",
                    "axis": axis,
                    "faces": [lo[1], hi[1]],
                    "measured_px": [lo[0], hi[0]],
                    "bounds_px": [panels[lo[1]]["bounds_px"], panels[hi[1]]["bounds_px"]],
                    "difference_px": hi[0] - lo[0],
                    "tolerance_px": limit,
                }
            )
    status = (
        "repair"
        if any(d["severity"] == "repair" for d in defects)
        else ("review" if defects else "pass")
    )
    return {"status": status, "panels": panels, "defects": defects, "px_per_mm": round(scale, 6)}
