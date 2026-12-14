"""Route a failed board to one full-sheet retry or a traceable local calibration."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from r2s2r.real2sim.assembly import reconstruction_order as order


def _history(job: Path) -> tuple[dict, dict]:
    history = order.history(job, "design")
    if "board_check" not in history["design"]:
        raise ValueError("Board revisions require a measured candidate order")
    return history["intake"], history["design"]


def _intake(job: Path, dest: Path, source: dict, revision: dict, prompt: str) -> dict:
    # Only the source material and authoring fields belong to the new intake.
    metadata = {"record_sha256", "content_sha256", "parent_sha256", "spec", "stage", "files"}
    fields = {k: v for k, v in source.items() if k not in metadata}
    fields.update(prompt=prompt, board_revision=revision)
    with order.staging(dest) as folder:
        for name, sha in source["files"].items():
            order.copy(job / "intake" / name, folder / name)
            if order.digest(folder / name) != sha:
                raise ValueError("Source changed while opening the board revision")
        return order.publish(dest, "intake", folder, None, fields)


def _revision(intake: dict, design: dict, method: str) -> dict:
    return {
        "method": method,
        "parent_intake_sha256": intake["record_sha256"],
        "parent_design_sha256": design["record_sha256"],
        "parent_board_sha256": design["board_sha256"],
        "retried_defects": intake.get("board_revision", {}).get("retried_defects", []),
    }


def retry(job: Path, review: Path | None = None) -> dict:
    """Reserve the one child job for a repeat call. Re-exporting returns that same job."""
    intake, design = _history(job)
    problems = [d for d in design["board_check"]["defects"] if d["severity"] == "repair"]
    if review is not None:
        human = order.document(review)
        if human.get("board_sha256") != design["board_sha256"]:
            raise ValueError("Review must identify the exact board")
        if human.get("code") not in {"missing_part", "wrong_state", "orientation", "artwork"}:
            raise ValueError(
                "Choose a review defect: missing_part, wrong_state, orientation or artwork"
            )
        if not isinstance(human.get("detail"), str) or not human["detail"].strip():
            raise ValueError("Describe the observed defect and the expected correction")
        problems.append({"code": human["code"], "detail": human["detail"]})
    # Track the same physical axis even if its worst pair of views changes.
    # Cropping different panels is a separate finding. Pixel coordinates fluctuate by attempt.
    codes = sorted(
        {
            "/".join(str(d[k]) for k in ("code", "axis") if k in d)
            if d["code"] in {"common_scale", "template_scale"}
            else "/".join(str(d[k]) for k in ("code", "face") if k in d)
            for d in problems
        }
    )
    if not codes:
        raise ValueError("No measured defect outside tolerance or registered review finding")
    revision = _revision(intake, design, "full-board")
    exhausted = set(codes).intersection(revision["retried_defects"])
    if exhausted:
        raise ValueError(
            "Full-board retry exhausted; use local calibration or review: "
            + ", ".join(sorted(exhausted))
        )
    revision["retried_defects"] = sorted(set(revision["retried_defects"]).union(codes))
    revision["findings"] = problems
    prompt = (
        intake["prompt"]
        + "\nCorrect these board defects and preserve the other views and artwork:\n"
    )
    prompt += json.dumps(problems, ensure_ascii=False, sort_keys=True, allow_nan=False)
    dest = job / "correction"
    child = _intake(job, dest, intake, revision, prompt)
    return {"job": str(dest), "intake_sha256": child["record_sha256"], **revision}


def _box(value, cell):
    if not isinstance(value, list) or len(value) != 4 or any(type(x) is not int for x in value):
        raise ValueError("Use integer [left, top, right, bottom] coordinates")
    x, y, r, b = value
    if not (cell[0] <= x < r <= cell[2] and cell[1] <= y < b <= cell[3]):
        raise ValueError("The edit must fit within its named panel")
    return x, y, r, b


def calibrate(job: Path, edits: Path) -> dict:
    """Move or resize complete view crops. All other cells retain their source pixels."""
    from PIL import Image, ImageDraw, ImageOps, ImageStat

    from r2s2r.real2sim.assembly import reconstruction

    intake, design = _history(job)
    plan = order.document(edits)
    if plan.get("board_sha256") != design["board_sha256"]:
        raise ValueError("Calibration must identify the exact source board")
    views = plan.get("views")
    if not isinstance(views, dict) or not views:
        raise ValueError("Supply at least one named view to calibrate")
    dest = job / "correction"
    revision = _revision(intake, design, "local-calibration")
    revision["views"] = views
    with Image.open(job / "design" / design["board"]) as image, TemporaryDirectory() as tmp:
        board = ImageOps.exif_transpose(image).convert("RGBA")
        for name, edit in views.items():
            if name not in design["panels"] or name == "print" or not isinstance(edit, dict):
                raise ValueError("Calibrate named object views only")
            cell = design["panels"][name]["box_px"]
            source = _box(edit.get("source_box_px"), cell)
            target = _box(edit.get("target_box_px"), cell)
            measured = design["board_check"]["panels"][name]["bounds_px"]
            if not measured or not (
                source[0] <= measured[0]
                and source[1] <= measured[1]
                and source[2] >= measured[2]
                and source[3] >= measured[3]
            ):
                raise ValueError(f"{name}: source crop must contain the measured silhouette")
            # Erase only the old footprint. Preserve the rest of the pane, including its margin.
            patch = board.crop(source).resize(
                (target[2] - target[0], target[3] - target[1]), Image.Resampling.LANCZOS
            )
            # Grid lines may run through the corner of the cell. Sample the narrow ring
            # of background surrounding the source patch before clearing its footprint.
            ring_box = (
                max(cell[0], source[0] - 3),
                max(cell[1], source[1] - 3),
                min(cell[2], source[2] + 3),
                min(cell[3], source[3] + 3),
            )
            surround = board.crop(ring_box)
            mask = Image.new("L", surround.size, 255)
            ImageDraw.Draw(mask).rectangle(
                (
                    source[0] - ring_box[0],
                    source[1] - ring_box[1],
                    source[2] - ring_box[0] - 1,
                    source[3] - ring_box[1] - 1,
                ),
                fill=0,
            )
            if mask.getbbox() is None:
                raise ValueError(f"{name}: leave a background margin around the crop")
            board.paste(tuple(ImageStat.Stat(surround, mask).median), source)
            board.paste(patch, target)
        path = Path(tmp) / "board.png"
        board.save(path)
        child = _intake(job, dest, intake, revision, intake["prompt"])
        output = reconstruction._publish_design(dest, child, path, {"calibration": revision})
    return {
        "job": str(dest),
        "board_sha256": output["board_sha256"],
        "board_check": output["board_check"],
    }
