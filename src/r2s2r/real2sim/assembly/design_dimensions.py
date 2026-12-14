"""Metric extents of a rigid product and its orthographic design template."""

import math

AXES = ("W", "D", "H")
VIEW_AXES = {
    "front": ("W", "H"),
    "right": ("D", "H"),
    "back": ("W", "H"),
    "left": ("D", "H"),
    "top": ("W", "D"),
    "bottom": ("W", "D"),
}


def _positive(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def span(axis: dict) -> tuple[float, float]:
    if "target_mm" in axis:
        return axis["target_mm"], axis["target_mm"]
    low, high = axis["range_mm"]
    return low, high


def _check_extent(extent: object, name: str) -> None:
    if not isinstance(extent, dict) or set(extent) != set(AXES):
        raise ValueError(f"Provide W, D and H in dimension_basis.{name}")
    for key, axis in extent.items():
        field = f"dimension_basis.{name}.{key}"
        if not isinstance(axis, dict) or ("target_mm" in axis) == ("range_mm" in axis):
            raise ValueError(f"Give {field} one target_mm or range_mm")
        if "range_mm" in axis and (
            not isinstance(axis["range_mm"], list) or len(axis["range_mm"]) != 2
        ):
            raise ValueError(f"Give {field}.range_mm a lower and an upper bound")
        low, high = span(axis)
        if not _positive(low) or not _positive(high) or low > high:
            raise ValueError(f"Invalid millimetre span in {field}")
        if not _positive(axis.get("tolerance_mm")) or axis["tolerance_mm"] >= low:
            raise ValueError(f"Invalid tolerance_mm in {field}")
        if axis.get("source_type") not in (
            "measured",
            "manufacturer",
            "photo_estimate",
            "inferred",
        ):
            raise ValueError(f"Identify the dimension source_type for {field}")
        if not isinstance(axis.get("source"), str) or not axis["source"].strip():
            raise ValueError(f"Cite the dimension source for {field}")


def resolve(spec: dict) -> tuple[list[float], float]:
    """Validate the frozen state and choose nominal overall spans for the cameras."""
    basis = spec.get("dimension_basis")
    if (
        not isinstance(basis, dict)
        or not isinstance(basis.get("state"), str)
        or not basis["state"].strip()
    ):
        raise ValueError("Describe the selected product state in dimension_basis.state")
    if "protrusions" not in basis:
        raise ValueError("Describe protrusions in the selected state or use null")
    _check_extent(basis.get("overall"), "overall")
    if basis["protrusions"] is not None:
        if not isinstance(basis["protrusions"], str) or not basis["protrusions"].strip():
            raise ValueError("Identify the parts included in the overall envelope")
        _check_extent(basis.get("body"), "body")
    elif "body" in basis:
        raise ValueError("Describe which protrusions distinguish body from overall")
    spans = [span(basis["overall"][key]) for key in AXES]
    nominal = spec.get("dimensions_mm", [lo + (hi - lo) / 2 for lo, hi in spans])
    if (
        not isinstance(nominal, list)
        or len(nominal) != 3
        or not all(
            _positive(value) and lo <= value <= hi
            for value, (lo, hi) in zip(nominal, spans, strict=True)
        )
    ):
        raise ValueError("dimensions_mm must lie within the declared overall W, D and H spans")
    if "body" in basis:
        for key, value in zip(AXES, nominal, strict=True):
            if span(basis["body"][key])[0] > value:
                raise ValueError(f"Body {key} cannot fit inside the nominal overall envelope")
    # Legacy consumers and measurement receipts use one scalar. Model acceptance uses each axis.
    tolerance = spec.get(
        "dimension_tolerance_mm", max(axis["tolerance_mm"] for axis in basis["overall"].values())
    )
    if not _positive(tolerance):
        raise ValueError("Expected a positive dimension_tolerance_mm")
    return nominal, tolerance


def template(dimensions: list[float], layout: str, body: dict | None = None) -> dict:
    """Rotate one product within equal square cells at one orthographic camera scale."""
    sizes = dict(zip(AXES, dimensions, strict=True))
    cell = 512
    scale = 0.8 * cell / max(dimensions)
    rows = 3 if layout == "six-view-print" else 2
    views = {
        face: {"axes": list(axes), "size_px": [sizes[key] * scale for key in axes]}
        for face, axes in VIEW_AXES.items()
    }
    if body is not None:
        body_px = {}
        for key in AXES:
            low, high = span(body[key])
            # The nominal body must fit the same nominal overall envelope in every view.
            body_px[key] = (low + (min(high, sizes[key]) - low) / 2) * scale
        for face, axes in VIEW_AXES.items():
            views[face]["body_size_px"] = [body_px[key] for key in axes]
    return {
        "size_px": [3 * cell, rows * cell],
        "px_per_mm": scale,
        "views": views,
    }


def instructions(basis: dict, board: dict) -> str:
    width, height = board["size_px"]
    lines = [
        f"Keep the product in this state in every view: {basis['state']}.",
        f"Use a {width} x {height} px canvas with 512 px square view cells. "
        f"Use one scale of {board['px_per_mm']:.4g} px/mm for all six objects. "
        "If the canvas resolution changes, scale the whole board uniformly. Center each "
        "complete silhouette within its cell. Keep dimension guides off the artwork.",
    ]
    if basis["protrusions"] is not None:
        lines.append(
            f"The overall envelope includes these projecting parts: {basis['protrusions']}."
        )
    for name in ("overall", "body"):
        if name in basis:
            for key in AXES:
                axis = basis[name][key]
                low, high = span(axis)
                target = f"{low:g}" if low == high else f"{low:g} to {high:g}"
                lines.append(
                    f"{name} {key}: {target} mm, tolerance {axis['tolerance_mm']:g} mm "
                    f"({axis['source_type']}: {axis['source']})."
                )
    for face, view in board["views"].items():
        w, h = view["size_px"]
        line = f"{face} ({' x '.join(view['axes'])}): overall silhouette {w:.1f} x {h:.1f} px."
        if "body_size_px" in view:
            bw, bh = view["body_size_px"]
            line += f" Within it, the body excluding projections spans {bw:.1f} x {bh:.1f} px."
        lines.append(line)
    return "\n".join(lines)
