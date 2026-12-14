"""Six orthographic design references on one canvas, optionally with flat print artwork."""

from __future__ import annotations

import hashlib
from pathlib import Path

FACES = ("front", "right", "back", "left", "top", "bottom")
PRINT_LAYOUTS = {
    "wrap": "Unroll the full circumference to both edges of the seam. Include separate printed ends or caps.",
    "carton-net": "Lay out all six exterior carton panels in one connected net with their fold lines.",
    "labels": "Lay out each separate label at relative scale and identify its position on the product.",
}


def _require_text(entry: dict, fields: tuple[str, ...], face: str) -> None:
    for key in fields:
        if not isinstance(entry.get(key), str) or not entry[key].strip():
            raise ValueError(f"{face}: describe {key} in the face observations")


def _observed_print_sources(
    faces: object, reference_count: int, *, optional_guidance: bool
) -> dict[str, int]:
    """Validate the regional evidence and select the first printed reference for each face."""
    if not isinstance(faces, dict) or faces.keys() != set(FACES):
        raise ValueError("Supply face_observations for front, right, back, left, top and bottom")
    sources = {}
    for face in FACES:
        entry = faces[face]
        if not isinstance(entry, dict) or entry.keys() - {
            "coverage",
            "observations",
            "completion",
            "basis",
            "unknown",
        }:
            raise ValueError(f"{face}: invalid face observation fields")
        coverage = entry.get("coverage")
        if coverage not in ("full", "partial", "unseen"):
            raise ValueError(f"{face}: choose full, partial or unseen coverage")
        regions = entry.get("observations")
        if not isinstance(regions, list) or bool(regions) != (coverage != "unseen"):
            raise ValueError(f"{face}: provide observed regions only for photographed surfaces")
        for region in regions:
            if not isinstance(region, dict) or region.keys() != {
                "reference",
                "region",
                "print_status",
                "details",
            }:
                raise ValueError(f"{face}: identify each observed region, source and print status")
            index = region["reference"]
            if type(index) is not int or not 0 <= index < reference_count:
                raise ValueError(f"{face}: reference must index an attached image")
            _require_text(region, ("region", "details"), face)
            status = region["print_status"]
            if status not in ("printed", "blank", "unknown"):
                raise ValueError(f"{face}: choose printed, blank or unknown for the region")
            if status == "printed":
                sources.setdefault(face, index)
        if coverage == "full":
            if "completion" in entry or "basis" in entry:
                raise ValueError(f"{face}: a fully photographed face needs no inferred completion")
            if "unknown" in entry:
                _require_text(entry, ("unknown",), face)
        elif optional_guidance:
            for field in ("completion", "basis", "unknown"):
                if field in entry:
                    _require_text(entry, (field,), face)
        else:
            _require_text(entry, ("completion", "basis", "unknown"), face)
    return sources


def print_plan(
    spec: dict, reference_count: int, *, replay_v2: bool = False, from_photos: bool = False
) -> tuple[dict, str]:
    """Freeze the artwork layout and the source views available for the selected unit."""
    layout = spec.get("print_layout")
    if layout != "none" and (not isinstance(layout, str) or layout not in PRINT_LAYOUTS):
        raise ValueError("Choose print_layout: none, wrap, carton-net or labels")
    expected = "six-view" if layout == "none" else "six-view-print"
    if spec.get("board_layout", expected) != expected:
        raise ValueError(f"print_layout {layout} requires board_layout {expected}")
    plan = {"print_layout": layout}
    sources = spec.get("print_face_sources", {})
    if not replay_v2 and (layout != "none" or "face_observations" in spec):
        observations = spec.get("face_observations")
        if from_photos:
            if not isinstance(observations, dict) or observations.keys() - set(FACES):
                raise ValueError(
                    "Record photographed regions under known faces in face_observations"
                )
            observations = {
                face: observations.get(face, {"coverage": "unseen", "observations": []})
                for face in FACES
            }
        derived = _observed_print_sources(
            observations, reference_count, optional_guidance=from_photos
        )
        if from_photos and layout != "none" and not derived:
            raise ValueError("Record at least one photographed printed region in face_observations")
        if "print_face_sources" in spec and sources != derived:
            raise ValueError("print_face_sources differs from the observed printed regions")
        plan["face_observations"] = observations
        sources = spec.get("print_face_sources", derived)
    if not isinstance(sources, dict) or bool(sources) != (layout != "none"):
        raise ValueError(
            "Supply print_face_sources for printed units only, with at least one source"
        )
    for face, index in sources.items():
        if face not in FACES or type(index) is not int or not 0 <= index < reference_count:
            raise ValueError("Each print_face_sources entry must map a face to a reference index")
    plan["print_face_sources"] = sources
    return plan, expected


def _face_instructions(faces: dict, *, from_photos: bool = False) -> str:
    introduction = (
        "Photographic evidence by surface. Preserve the observed regions and bare material. "
        "Optional completions refer only to missing areas. Keep these notes off the artwork."
        if from_photos
        else "Use the following evidence for the six views and any flat artwork. Reproduce each "
        "observed region, including visible print with unreadable text and confirmed bare areas. "
        "Apply proposed completions only outside the observed regions. Keep unresolved text, "
        "barcodes and other unknown details unspecified. Keep these evidence notes off the board."
    )
    lines = [introduction]
    for face in FACES:
        entry = faces[face]
        lines.append(f"{face} ({entry['coverage']} coverage):")
        for region in entry["observations"]:
            lines.append(
                f"Observed in reference {region['reference'] + 1}, {region['region']} "
                f"({region['print_status']}): {region['details']}"
            )
        if "completion" in entry:
            line = f"Proposed completion: {entry['completion']}"
            if "basis" in entry:
                line += f" Basis: {entry['basis']}"
            lines.append(line)
        elif "basis" in entry:
            lines.append(f"Basis: {entry['basis']}")
        if "unknown" in entry:
            lines.append(f"Unknown: {entry['unknown']}")
    return "\n\n" + "\n".join(lines)


def print_completion_plan(spec: dict, plan: dict, *, from_photos: bool = False) -> dict:
    """Keep proposed artwork separate from camera-backed print throughout the job."""
    if plan["print_layout"] == "none":
        if {"artwork_policy", "inferred_print", "unprinted_continuations"}.intersection(spec):
            raise ValueError("Unprinted units do not take an artwork policy or inferred print")
        return {}
    policy = spec.get("artwork_policy", "plausible")
    designs = spec.get("inferred_print", {})
    if policy not in ("plausible", "source-only") or not isinstance(designs, dict):
        raise ValueError("Choose plausible or source-only artwork and map inferred_print by face")
    if designs and policy == "source-only":
        raise ValueError("Source-only artwork cannot include inferred print")
    faces = plan["face_observations"]
    bare = spec.get("unprinted_continuations", {})
    if not isinstance(bare, dict):
        raise ValueError("Map each unprinted continuation to a photograph of its bare surface")
    for face, ref in bare.items():
        if (
            face in designs
            or face not in faces
            or faces[face]["coverage"] != "partial"
            or type(ref) is not int
            or not any(
                region["reference"] == ref and region["print_status"] == "blank"
                for region in faces[face]["observations"]
            )
        ):
            raise ValueError(
                f"{face}: cite the photographed bare region supporting the continuation"
            )
    for face, design in designs.items():
        if face not in faces or faces[face]["coverage"] == "full":
            raise ValueError(f"{face}: propose artwork only in unobserved regions")
        separate_label = plan["print_layout"] == "labels" or (
            plan["print_layout"] == "wrap" and face in ("top", "bottom")
        )
        if separate_label and face not in plan["print_face_sources"]:
            raise ValueError(f"{face}: a separate label or cap print needs photographic evidence")
        if not isinstance(design, dict) or design.keys() != {"region", "layout", "content"}:
            raise ValueError(f"{face}: specify the proposed print region, layout and content")
        _require_text(design, ("region", "layout", "content"), face)
    missing = set(designs)
    if policy == "plausible" and plan["print_layout"] in ("wrap", "carton-net"):
        missing.update(
            face for face in FACES[:4] if faces[face]["coverage"] != "full" and face not in bare
        )
    result = {"artwork_policy": policy, "inferred_print": designs, "unprinted_continuations": bare}
    if from_photos:
        result["print_review_faces"] = [face for face in FACES if face in missing]
    elif missing - designs.keys():
        face = next(face for face in FACES if face in missing and face not in designs)
        raise ValueError(f"{face}: design the unseen printed wall or use source-only artwork")
    return result


def _print_design_instructions(designs: dict) -> str:
    lines = [
        "Design the following missing print as a plausible packaging design. In both the named "
        "object view and its flat print area, show the specified arrangement and visible interior "
        "content. Give each panel a role consistent with the observed branding. A plain ground, "
        "edge stripe, empty frame or duplicate of the front label alone does not fulfill a "
        "designed panel. Preserve photographed regions and exposed material. For unknown copy use "
        "non-readable typographic groups or non-factual graphics. Do not invent product facts, "
        "ingredient or nutrition values, certifications, readable codes or scanning patterns."
    ]
    for face in FACES:
        if face in designs:
            design = designs[face]
            lines.append(
                f"Proposed {face} print in {design['region']}: {design['layout']} "
                f"Visible content: {design['content']}"
            )
    return "\n\n" + "\n".join(lines)


def package_prompt(
    notes: str, dimensions_mm: list[float], plan: dict, *, image_template: int = 2
) -> str:
    """One board showing the same printed product and its complete flat artwork."""
    width, depth, height = dimensions_mm
    layout = {
        "wrap": "Unroll the body print from seam to seam; include separate cap print only if visible.",
        "carton-net": "Unfold the six exterior panels into a connected carton net.",
        "labels": "Lay out only the photographed discrete labels at their relative scale.",
    }[plan["print_layout"]]
    if image_template not in (1, 2):
        raise ValueError(f"Unsupported packaging image template: {image_template}")
    if plan["artwork_policy"] == "source-only":
        completion = "Reproduce only documented artwork. Leave missing print unresolved."
    else:
        completion = (
            "Use the product's purpose, audience and visible design to choose what belongs on its "
            "unphotographed printable areas. Distribute useful information and artwork as on a "
            "real product of this kind, continuing the observed visual language and hierarchy. "
            "A missing view is not evidence of blank print. Avoid repeated front panels, ground "
            "color alone and placeholder bars. Use the observed language for natural wording."
        )
    if image_template == 1:
        if plan["artwork_policy"] != "source-only":
            completion += (
                " Reserve product-specific names, claims, values and scannable codes for legible "
                "source evidence; use non-factual graphics or typography elsewhere."
            )
        views = (
            "On one board, rotate the same object at one scale for six orthographic views: front, "
            "right, back across the first row; left, top, bottom across the second. Across the third "
            "row, flatten exactly the same artwork."
        )
    else:
        completion += (
            " Copy readable product-specific text, numerals and machine-readable marks only from "
            "a photographed location, in that same location. Do not add digits, values, claims, "
            "certification symbols or barcode/QR-like patterns."
        )
        if plan["artwork_policy"] != "source-only":
            completion += (
                " In newly designed regions, use descriptive generic headings and illustrations. "
                "Leave unknown fields unprinted or use informative pictorial or non-factual content."
            )
        views = (
            "Exactly six object depictions. Use a fixed 3-column by 2-row equal-cell grid with "
            "one complete orthographic object per cell on plain ground. Rotate the same object at "
            "one scale: front, right, back across the first row; left, top, bottom across the second. "
            "No perspective inset, seventh object, captions, dimension arrows or measuring text. "
            "The only other content is the full-width third row: flatten exactly the same artwork."
        )
    instructions = [
        notes,
        f"Create one complete product from the reference photos at {width:g} x {depth:g} x "
        f"{height:g} mm (width x depth x height). Preserve its visible geometry and artwork. "
        f"Design a single print that fits its construction. {completion} Keep bare surfaces, "
        "windows and closures clear where supported.",
        f"{views} {layout} Match physical proportions, orientation, "
        "panel edges, seams and windows. Exclude hardware, lighting and construction guides from "
        "the usable print.",
        _face_instructions(plan["face_observations"], from_photos=True).strip(),
    ]
    for face, design in plan["inferred_print"].items():
        instructions.append(
            f"Requested {face} print in {design['region']}: {design['layout']} {design['content']}"
        )
    for face, ref in plan["unprinted_continuations"].items():
        instructions.append(
            f"{face}: continue the unprinted surface supported by reference {ref + 1}."
        )
    return "\n\n".join(part for part in instructions if part)


def artwork_instructions(plan: dict) -> str:
    """Describe the full print layout and distinguish documented surfaces from unknown ones."""
    layout = plan["print_layout"]
    notes = _face_instructions(plan["face_observations"]) if "face_observations" in plan else ""
    if layout == "none":
        return notes
    if plan.get("inferred_print"):
        notes += _print_design_instructions(plan["inferred_print"])
    elif plan.get("artwork_policy") == "source-only":
        notes += (
            "\nUse only documented artwork. Leave missing print unresolved for further capture."
        )
    for face, ref in plan.get("unprinted_continuations", {}).items():
        notes += (
            f"\n{face}: continue the exposed unprinted surface supported by reference {ref + 1}."
        )
    sources = plan["print_face_sources"]
    faces = ", ".join(f"{face}: reference {sources[face] + 1}" for face in FACES if face in sources)
    layout_instruction = PRINT_LAYOUTS[layout]
    if notes and layout == "wrap":
        layout_instruction = (
            "Lay out the full circumference of the body wrap. Preserve the seam where documented. "
            "Include a separate end or cap print only when an attached view shows that artwork."
        )
    unknown = "" if notes else "Mark unobserved areas as unknown. "
    return (
        f" {layout_instruction} Account for all exterior faces, including blank panels. "
        f"Show a separate identifiable area for each evidenced print face ({faces}; "
        f"references numbered in attachment order). {unknown}Keep "
        "pull tabs, rivets, molded relief, highlights and shadows out of the flat artwork. "
        "Do not invent text, barcodes, or regulatory information. "
        "A single enlarged front label is insufficient when the print continues around the unit."
    ) + notes


def _check_artwork_box(
    face: str, box: object, panel: list[int], pixels, seen: set, *, detail: bool = False
) -> None:
    left, top, right, bottom = panel
    if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError(f"Expected four integer board coordinates for {face}")
    x0, y0, x1, y1 = box
    if not (left <= x0 < x1 <= right and top <= y0 < y1 <= bottom):
        raise ValueError(f"Artwork for {face} must lie inside its board panel")
    if tuple(box) in seen:
        raise ValueError("Multiple marks refer to the same print region")
    if not _has_drawing(pixels.crop(box), detail=detail):
        raise ValueError(f"Missing printed detail inside the marked region for {face}")
    seen.add(tuple(box))


def check_print_regions(review: dict, intake: dict, panels: dict, board: Path) -> None:
    """Bind photographed and proposed artwork to the exact board the operator reviewed."""
    regions = review.get("print_regions_px")
    if not isinstance(regions, dict) or regions.keys() != intake["print_face_sources"].keys():
        raise ValueError("Mark print_regions_px for every evidenced print face")
    pixels = _board_pixels(board)
    seen = set()
    flat = panels["print"]["box_px"]
    for face, box in regions.items():
        _check_artwork_box(face, box, flat, pixels, seen)
    if "inferred_print" not in intake:
        return
    proposed = review.get("inferred_print_regions_px", {})
    faces = intake.get("print_review_faces", intake["inferred_print"])
    if not isinstance(proposed, dict) or proposed.keys() != set(faces):
        raise ValueError("Mark the view and flat region for every proposed print face")
    for face, pair in proposed.items():
        if not isinstance(pair, dict) or pair.keys() != {"view", "flat"}:
            raise ValueError(f"{face}: mark the proposed artwork in both view and flat panels")
        _check_artwork_box(face, pair["view"], panels[face]["box_px"], pixels, seen, detail=True)
        _check_artwork_box(face, pair["flat"], flat, pixels, seen, detail=True)


def prompt(notes: str, dimensions_mm: list[float], layout: str, *, legacy: bool = False) -> str:
    if layout not in ("six-view", "six-view-print"):
        raise ValueError("board_layout must be six-view or six-view-print")
    width, depth, height = dimensions_mm
    size = "measured at" if legacy else "with target dimensions of"
    instructions = (
        f"{notes}\n\nDraw one color design board for the same physical item as the supplied "
        f"references, {size} {width:g} x {depth:g} x {height:g} mm (width x depth x height). "
        "Use three equal columns. Show front, right, back across row one and left, top, bottom "
        "across row two. Show one complete orthographic view per cell with clean margins and "
        "the same scale. Preserve the visible materials, parts, finish and artwork. Keep "
        "unobserved details conservative and leave unsupported text or codes unspecified."
    )
    if layout == "six-view-print":
        instructions += (
            " Add a third row spanning the full width for a flat reference of the existing "
            "printed artwork. Keep it consistent with the observed faces and seams."
        )
    return instructions


def review_checks(layout: str) -> tuple[str, ...]:
    checks = ("same_unit", "face_order", "scale_and_appearance")
    return (*checks, "print_layout") if layout == "six-view-print" else checks


def _board_pixels(path: Path):
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError("Register one design canvas")
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    return Image.alpha_composite(background, rgba).convert("RGB")


def _has_drawing(cell, *, detail: bool = False) -> bool:
    from PIL import ImageChops, ImageFilter

    # Ignore divider lines and isolated pixels when checking for a visible drawing.
    if min(cell.size) <= 4:
        return False
    dx = max(2, cell.width // 12) if detail else 2
    dy = max(2, cell.height // 12) if detail else 2
    inner = cell.crop((dx, dy, cell.width - dx, cell.height - dy))
    inner.thumbnail((128, 128))
    filtered = inner.filter(ImageFilter.MedianFilter(3))
    if detail:
        # Require several visible transitions in both directions inside the marked
        # detail. Gradual shading and compression noise also vary on an empty label.
        for dx, dy in ((1, 0), (0, 1)):
            width, height = filtered.width - dx, filtered.height - dy
            if min(width, height) < 1:
                return False
            delta = ImageChops.difference(
                filtered.crop((0, 0, width, height)),
                filtered.crop((dx, dy, width + dx, height + dy)),
            )
            if not any(sum(channel.histogram()[8:]) >= 4 for channel in delta.split()):
                return False
        return True
    return any(high > low for low, high in filtered.getextrema())


def inspect(path: Path, layout: str, *, measure_empty: bool = False) -> dict:
    """Record the visible cells. A reviewer determines which faces they actually depict."""
    pixels = _board_pixels(path)
    rows = 3 if layout == "six-view-print" else 2
    width, height = pixels.size
    if min(width // 3, height // rows) < 32:
        raise ValueError("Design cells must each be at least 32 x 32 pixels")
    boxes = {}
    for i, name in enumerate(FACES):
        row, col = divmod(i, 3)
        boxes[name] = (
            col * width // 3,
            row * height // rows,
            (col + 1) * width // 3,
            (row + 1) * height // rows,
        )
    if rows == 3:
        boxes["print"] = (0, 2 * height // rows, width, height)
    panels = {}
    for name, box in boxes.items():
        cell = pixels.crop(box)
        if not measure_empty and not _has_drawing(cell):
            raise ValueError(f"Empty design panel: {name}")
        panels[name] = {
            "box_px": list(box),
            "rgb_sha256": hashlib.sha256(cell.tobytes()).hexdigest(),
        }
    return {"board_layout": layout, "size_px": [width, height], "panels": panels}
