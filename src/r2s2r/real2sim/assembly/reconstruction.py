"""Open a single-product order, bind its design and inspect the resulting GLB in Blender."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

from r2s2r import __version__
from r2s2r.real2sim.assembly import design_dimensions, design_sheet
from r2s2r.real2sim.assembly import reconstruction_order as order

INTAKE_EVIDENCE = {
    "web": {"page", "dimensions"},
    "ply": {"scan", "selection", "dimensions"},
    "capture": {"measurements"},
    "repair": {"prior", "feedback", "dimensions"},
}


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty {field}")
    return value


def _positive(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def check_glass_parts(parts: dict) -> None:
    """Validate explicit optical specifications without requiring USD on the authoring host."""
    if not isinstance(parts, dict) or not parts:
        raise ValueError("glass_parts needs at least one product geometry path")

    def unit(x):
        return type(x) in (int, float) and 0 <= x <= 1

    def valid_float(value, minimum):
        # The MDL inputs are authored as single-precision USD floats.
        return type(value) in (int, float) and minimum < value <= 3.4028234e38

    fields = {
        "glass_ior",
        "glass_color",
        "depth",
        "frosting_roughness",
        "thin_walled",
        "preview_opacity",
    }
    for path, params in parts.items():
        if (
            not isinstance(path, str)
            or not path.startswith("/")
            or not all(name.isidentifier() for name in path[1:].split("/"))
        ):
            raise ValueError(f"Expected an absolute USD prim path in glass_parts: {path}")
        if not isinstance(params, dict) or set(params) != fields:
            raise ValueError(f"Expected glass fields {sorted(fields)} for {path}")
        color = params["glass_color"]
        if not (
            valid_float(params["glass_ior"], 1)
            and valid_float(params["depth"], 0)
            and isinstance(color, list)
            and len(color) == 3
            and all(map(unit, color))
            and unit(params["frosting_roughness"])
            and unit(params["preview_opacity"])
            and isinstance(params["thin_walled"], bool)
        ):
            raise ValueError(f"Invalid glass parameters for {path}")


def _image(path: Path) -> None:
    from PIL import Image

    with Image.open(path) as image:
        image.verify()


def _check_measurement(folder: Path, spec: dict, sources: dict, references: list[str]) -> None:
    """Bind first-party measurement receipts to the exact source files and scale in the brief."""
    route = spec["route"]
    path = folder / sources["measurements" if route == "capture" else "dimensions"]
    # Raw evidence can also be an image, supplier data sheet, or operator notes.
    if path.suffix.lower() != ".json":
        return
    receipt = json.loads(path.read_bytes())
    kind = receipt.get("spec", "") if isinstance(receipt, dict) else ""
    if not isinstance(kind, str) or not kind.startswith(
        ("r2s2r.capture_dimensions/", "r2s2r.ply_dimensions/")
    ):
        return
    if kind not in ("r2s2r.capture_dimensions/v1", "r2s2r.ply_dimensions/v1"):
        raise ValueError(f"Unsupported measurement record {kind}")
    if (
        receipt["dimensions_mm"] != spec["dimensions_mm"]
        or receipt["tolerance_mm"] != spec["dimension_tolerance_mm"]
    ):
        raise ValueError("Brief dimensions or tolerance differ from the measurement receipt")
    if kind == "r2s2r.ply_dimensions/v1":
        if (
            route != "ply"
            or order.digest(folder / sources["scan"]) != receipt["scan_sha256"]
            or order.digest(folder / sources["selection"]) != receipt["selection_sha256"]
        ):
            raise ValueError("Measured PLY or selection differs from the frozen source evidence")
    else:
        photos = {view["photo_sha256"] for view in receipt["views"].values()}
        if route != "capture" or (
            photos
            and not photos
            <= {order.digest(folder / name) for name in [*references, *sources.values()]}
        ):
            raise ValueError(
                "Captured dimensions reference a different route or missing measurement photo"
            )


def prepare(brief: Path, job: Path) -> dict:
    """Freeze the source files and scale evidence before sending any image request."""
    spec = order.document(brief)
    asset_id = _text(spec.get("asset_id"), "asset_id")
    route = spec.get("route")
    if route not in INTAKE_EVIDENCE:
        raise ValueError(f"Choose an intake route from {', '.join(INTAKE_EVIDENCE)}")
    inputs = spec.get("references")
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("Provide ordered reference images")
    plan = {}
    producer = {"package": "inspatio-r2s2r", "version": __version__, "workflow": order.WORKFLOW}
    frozen = (job / "intake" / "record.json").is_file()
    if frozen:
        producer = order.load(job, "intake")["producer"]
    workflow = producer["workflow"]
    if workflow == order.SCALED_WORKFLOW:
        dimensions, tolerance = design_dimensions.resolve(spec)
        spec.update(dimensions_mm=dimensions, dimension_tolerance_mm=tolerance)
    else:
        dimensions = spec.get("dimensions_mm")
        tolerance = spec.get("dimension_tolerance_mm")
        if (
            not isinstance(dimensions, list)
            or len(dimensions) != 3
            or not all(map(_positive, dimensions))
        ):
            raise ValueError("Expected positive X, Y and Z dimensions in millimetres")
        if not _positive(tolerance) or tolerance >= min(dimensions):
            raise ValueError(
                "Expected a positive dimension_tolerance_mm below the smallest dimension"
            )
        if "dimension_basis" in spec:
            raise ValueError("Open a new revision to add dimensions to a frozen order")
    from_photos = workflow in (order.PACKAGE_WORKFLOW, order.SCALED_WORKFLOW)
    inferred_print = from_photos or workflow == order.INFERRED_PRINT_WORKFLOW
    if workflow in (order.LEGACY_WORKFLOW, order.PRINT_WORKFLOW) and "face_observations" in spec:
        raise ValueError("Open a new revision to add face observations to a frozen order")
    if not inferred_print and {
        "artwork_policy",
        "inferred_print",
        "unprinted_continuations",
    }.intersection(spec):
        raise ValueError("Open a new revision to add an artwork policy or inferred print")
    if workflow == order.LEGACY_WORKFLOW:
        if {"body_type", "print_layout", "print_face_sources"}.intersection(spec):
            raise ValueError("Open a new revision to change a frozen legacy order")
        layout = spec.get("board_layout", "six-view")
    else:
        if spec.get("body_type") != "rigid":
            raise ValueError("New orders require body_type rigid for the selected physical unit")
        plan, layout = design_sheet.print_plan(
            spec, len(inputs), replay_v2=workflow == order.PRINT_WORKFLOW, from_photos=from_photos
        )
        if inferred_print:
            plan.update(design_sheet.print_completion_plan(spec, plan, from_photos=from_photos))
        plan["body_type"] = "rigid"
    if from_photos and layout == "six-view-print":
        if not frozen:
            producer["image_template"] = 2
        notes = _text(spec["prompt"], "design prompt") if "prompt" in spec else ""
        prompt = design_sheet.package_prompt(
            notes, dimensions, plan, image_template=producer.get("image_template", 1)
        )
    else:
        notes = _text(spec.get("prompt"), "design prompt")
        prompt = design_sheet.prompt(
            notes, dimensions, layout, legacy=workflow == order.LEGACY_WORKFLOW
        )
        if plan:
            prompt += design_sheet.artwork_instructions(plan)
    if workflow == order.SCALED_WORKFLOW:
        plan["dimension_basis"] = spec["dimension_basis"]
        plan["board_template"] = design_dimensions.template(
            dimensions, layout, spec["dimension_basis"].get("body")
        )
        prompt += "\n\n" + design_dimensions.instructions(
            plan["dimension_basis"], plan["board_template"]
        )
    if "glass_parts" in spec:
        check_glass_parts(spec["glass_parts"])
        plan["glass_parts"] = spec["glass_parts"]
    evidence = spec.get("evidence")
    if not isinstance(evidence, dict) or not INTAKE_EVIDENCE[route] <= evidence.keys():
        raise ValueError(f"{route} intake requires {', '.join(sorted(INTAKE_EVIDENCE[route]))}")
    with order.staging(job) as folder:
        references = []
        sources = {}
        for i, name in enumerate(inputs):
            source = brief.parent / _text(name, "reference path")
            target = folder / f"reference-{i:03d}{source.suffix.lower()}"
            order.copy(source, target)
            _image(target)
            references.append(target.name)
        for i, (role, name) in enumerate(sorted(evidence.items())):
            source = brief.parent / _text(name, "source path")
            target = folder / f"source-{i:03d}{source.suffix.lower()}"
            order.copy(source, target)
            sources[role] = target.name
        _check_measurement(folder, spec, sources, references)
        if route == "ply":
            with (folder / sources["scan"]).open("rb") as scan:
                if scan.readline(32).strip() != b"ply":
                    raise ValueError("Expected PLY geometry for the selected scan")
        return order.publish(
            job,
            "intake",
            folder,
            None,
            {
                "asset_id": asset_id,
                "producer": producer,
                "route": route,
                "dimensions_mm": dimensions,
                "dimension_tolerance_mm": tolerance,
                "prompt": prompt,
                "board_layout": layout,
                **plan,
                "references": references,
                "evidence": sources,
            },
        )


def image_request(job: Path) -> dict:
    """Return portable image-call arguments with reference paths resolved on this machine."""
    intake = order.load(job, "intake")
    if intake.get("board_template") and (
        (job / "design" / "record.json").is_file()
        or intake.get("board_revision", {}).get("method") == "local-calibration"
    ):
        raise ValueError(
            "Board already authored; use retry-design or calibrate-design for corrections"
        )
    request = {
        "prompt": intake["prompt"],
        "referenced_image_paths": [
            str((job / "intake" / name).resolve()) for name in intake["references"]
        ],
    }
    if intake.get("board_revision", {}).get("method") == "full-board":
        # Claim the corrective call once, keeping its arguments for crash recovery.
        dispatch = job / "image-dispatch"
        with order.staging(job) as folder:
            order.write(folder / "request.json", request)
            try:
                folder.rename(dispatch)
            except OSError:
                if not (dispatch / "request.json").is_file():
                    raise
                raise ValueError(
                    "Full-board retry already issued. Check the tool call log before "
                    "recovering image-dispatch/request.json."
                ) from None
    return request


def register_design(job: Path, call_id: str, actual_arguments: Path, board: Path) -> dict:
    intake = order.load(job, "intake")
    _text(call_id, "image call ID")
    actual = order.document(actual_arguments)
    references = actual.get("referenced_image_paths")
    if actual.get("prompt") != intake["prompt"] or not isinstance(references, list):
        raise ValueError("Image-call prompt or references differ from the frozen request")
    used = [order.digest(actual_arguments.parent / _text(p, "reference path")) for p in references]
    if used != [intake["files"][name] for name in intake["references"]]:
        raise ValueError("Image-call references differ from the frozen input order")
    if intake.get("board_revision", {}).get("method") == "local-calibration":
        raise ValueError("Use the calibrated board registered by calibrate-design")
    if (
        intake.get("board_revision", {}).get("method") == "full-board"
        and not (job / "image-dispatch" / "request.json").is_file()
    ):
        raise ValueError("Issue the corrective image-request before registering its result")
    return _publish_design(
        job, intake, board, {"call_id": call_id, "ordered_reference_sha256": used}
    )


def _publish_design(job: Path, intake: dict, board: Path, provenance: dict) -> dict:
    with order.staging(job) as folder:
        target = folder / ("board" + board.suffix.lower())
        order.copy(board, target)
        sheet = design_sheet.inspect(
            target, intake["board_layout"], measure_empty="board_template" in intake
        )
        checks = list(design_sheet.review_checks(intake["board_layout"]))
        if "board_template" in intake:
            from r2s2r.real2sim.assembly import board_preflight

            report = board_preflight.inspect(target, sheet, intake)
            sheet["board_check"] = report
            if report["status"] == "review":
                checks.append("uncertain_board_measurements_reviewed")
        if intake.get("print_layout") in design_sheet.PRINT_LAYOUTS:
            checks.append("print_only")
            if intake["producer"]["workflow"] in (order.PACKAGE_WORKFLOW, order.SCALED_WORKFLOW):
                checks.append("whole_package_consistent")
            if intake.get("print_review_faces", intake.get("inferred_print")):
                checks.extend(
                    ("inferred_print_matches_views_and_flat", "unsupported_facts_omitted")
                )
            else:
                checks.append("unsupported_print_omitted")
        return order.publish(
            job,
            "design",
            folder,
            intake,
            {
                **sheet,
                "required_review_checks": checks,
                **provenance,
                "board": target.name,
                "board_sha256": order.digest(target),
            },
        )


def _approve(
    job: Path,
    stage: str,
    parent: dict,
    evidence: dict,
    expected: dict,
    *,
    checks: tuple[str, ...] = (),
) -> dict:
    expected = {"asset_id": parent["asset_id"], "decision": "approved", **expected}
    if any(evidence.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Approval does not identify the reviewed {parent['stage']} revision")
    if checks:
        answers = evidence.get("checks")
        if not isinstance(answers, dict) or any(answers.get(field) is not True for field in checks):
            raise ValueError(f"Review the exact design board and confirm {', '.join(checks)}")
        expected["checks"] = dict.fromkeys(checks, True)
    ref = _text(evidence.get("user_message_ref"), "reference to the reviewer's decision")
    with order.staging(job) as folder:
        return order.publish(job, stage, folder, parent, {**expected, "user_message_ref": ref})


def approve_design(job: Path, approval: Path) -> dict:
    history = order.history(job, "design")
    design, intake = history["design"], history["intake"]
    if design.get("board_check", {}).get("status") == "repair":
        raise ValueError("Resolve the measured board defects in design.board_check before approval")
    review = order.document(approval)
    expected = {
        "board_sha256": design["board_sha256"],
        "design_record_sha256": design["record_sha256"],
    }
    if intake.get("print_layout") in design_sheet.PRINT_LAYOUTS:
        design_sheet.check_print_regions(
            review, intake, design["panels"], job / "design" / design["board"]
        )
        expected["print_regions_px"] = review["print_regions_px"]
        if intake.get("print_review_faces", intake.get("inferred_print")):
            expected["inferred_print_regions_px"] = review["inferred_print_regions_px"]
    return _approve(
        job,
        "approval",
        design,
        review,
        expected,
        checks=tuple(design["required_review_checks"]),
    )


def modeler(job: Path, receipt: Path | None = None) -> dict:
    records = order.history(job, "approval")
    approval, design, intake = records["approval"], records["design"], records["intake"]
    binding = {
        "asset_id": approval["asset_id"],
        "brief_sha256": intake["record_sha256"],
        "board_sha256": design["board_sha256"],
        "design_record_sha256": design["record_sha256"],
    }
    if receipt is None:
        return {
            "schema": "asset.modeling-assignment/v1",
            "role": "modeler",
            "instructions": (
                "Inspect the approved board and original references. Build a metric whitebox "
                "within the measured tolerance. After whitebox approval, apply materials, "
                "packaging print and textures to the reviewed geometry and export an embedded GLB."
            ),
            "binding": binding,
            "board": "design/" + design["board"],
            "board_layout": design["board_layout"],
            **{
                k: intake[k]
                for k in (
                    "body_type",
                    "glass_parts",
                    "dimension_basis",
                    "board_template",
                    "print_layout",
                    "print_face_sources",
                    "print_review_faces",
                    "face_observations",
                    "artwork_policy",
                    "inferred_print",
                    "unprinted_continuations",
                )
                if k in intake
            },
            "panels": design["panels"],
            **(
                {"approved_checks": approval["checks"]}
                if "whole_package_consistent" in approval.get("checks", {})
                else {}
            ),
            **{
                k: approval[k]
                for k in ("print_regions_px", "inferred_print_regions_px")
                if k in approval
            },
            "references": ["intake/" + f for f in intake["references"]],
            "dimensions_mm": intake["dimensions_mm"],
            "dimension_tolerance_mm": intake["dimension_tolerance_mm"],
        }
    event = order.document(receipt)
    if (
        event.get("schema") != "asset.modeling-receipt/v1"
        or event.get("event") != "modeling.started"
        or event.get("binding") != binding
    ):
        raise ValueError("Modeling event does not match the approved assignment")
    identifiers = {k: _text(event.get(k), k) for k in ("worker_id", "run_id", "event_id")}
    with order.staging(job) as folder:
        return order.publish(
            job,
            "modeling",
            folder,
            approval,
            {
                "binding": binding,
                "event": event["event"],
                "receipt_schema": event["schema"],
                **identifiers,
            },
        )


def preflight(job: Path) -> dict:
    records = order.history(job, "modeling")
    modeling, intake = records["modeling"], records["intake"]
    # A fixed camera target, scale and width let both stages use identical views.
    dimensions = intake["dimensions_mm"]
    limits = {}
    if "dimension_basis" in intake:
        bounds = {}
        for key in design_dimensions.AXES:
            axis = intake["dimension_basis"]["overall"][key]
            low, high = design_dimensions.span(axis)
            bounds[key] = [low - axis["tolerance_mm"], high + axis["tolerance_mm"]]
        limits["dimension_limits_mm"] = bounds
    with order.staging(job) as folder:
        return order.publish(
            job,
            "preflight",
            folder,
            modeling,
            {
                "dimensions_mm": dimensions,
                "dimension_tolerance_mm": intake["dimension_tolerance_mm"],
                **limits,
                "camera_width_m": math.sqrt(sum((d / 1000) ** 2 for d in dimensions)) * 1.25,
            },
        )


def _render(job: Path, phase: str, model: Path, blender: str | Path | None) -> dict:
    job = job.resolve()
    previous = "preflight" if phase == "whitebox" else "whitebox-review"
    records = order.history(job, previous)
    parent, recipe = records[previous], records["preflight"]
    if model.suffix.lower() != ".glb":
        raise ValueError("Publish a metric, self-contained GLB from the modeling tool")
    fingerprint = order.digest(model)
    if (job / phase).exists():
        record = order.load(job, phase)
        if record["model_sha256"] != fingerprint:
            raise ValueError(f"Another {phase} model is already frozen. Open a new revision.")
        return record
    from r2s2r.real2sim.assembly.product_bundle import glb_chunks

    with order.staging(job) as folder:
        local = folder / "model.glb"
        order.copy(model, local)
        if order.digest(local) != fingerprint:
            raise ValueError("Model changed before rendering")
        glb_chunks(local)
        program = Path(__file__).with_name("reconstruction_studio.py")
        completed = subprocess.run(
            [
                str(blender or os.getenv("BLENDER_BIN") or "blender"),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(program),
                "--",
                str(local),
                phase,
                str(recipe["camera_width_m"]),
                str(folder),
            ],
            stdout=sys.stderr,
            check=False,
        )
        if completed.returncode:
            raise ValueError(f"Blender inspection exited with status {completed.returncode}")
        receipt = folder / "studio.json"
        report = order.document(receipt)
        receipt.unlink()
        if (
            report["model_sha256"] != fingerprint
            or set(report["views"]) != {"front", "side", "top", "beauty"}
            or any(not (folder / image).is_file() for image in report["views"].values())
        ):
            raise ValueError("Incomplete Blender render")
        dims = report["dimensions_mm"]
        if "dimension_limits_mm" in recipe:
            bounds = [recipe["dimension_limits_mm"][key] for key in design_dimensions.AXES]
        else:
            tolerance = recipe["dimension_tolerance_mm"]
            bounds = [(d - tolerance, d + tolerance) for d in recipe["dimensions_mm"]]
        if len(dims) != 3 or not all(
            _positive(d) and lo <= d <= hi for d, (lo, hi) in zip(dims, bounds, strict=True)
        ):
            raise ValueError(f"Rendered dimensions {dims} differ from the measured order")
        if (
            phase == "material"
            and report["geometry_sha256"] != records["whitebox"]["geometry_sha256"]
        ):
            raise ValueError("Material geometry differs from the reviewed whitebox")
        return order.publish(job, phase, folder, parent, report, render=True)


def whitebox(job: Path, model: Path, blender: str | Path | None = None) -> dict:
    return _render(job, "whitebox", model, blender)


def accept_whitebox(job: Path, review: Path) -> dict:
    white = order.load(job, "whitebox")
    return _approve(
        job,
        "whitebox-review",
        white,
        order.document(review),
        {"whitebox_sha256": white["record_sha256"]},
    )


def material(job: Path, model: Path, blender: str | Path | None = None) -> dict:
    return _render(job, "material", model, blender)


def material_record(job: Path) -> dict:
    records = order.history(job, "material")
    material = records["material"]
    if "glass_parts" in records["intake"]:
        material["glass_parts"] = records["intake"]["glass_parts"]
    return material


def status(job: Path) -> dict:
    completed = [name for name in order.STAGES if (job / name).exists()]
    if not completed:
        raise ValueError(f"No reconstruction order at {job}")
    record = order.load(job, completed[-1])
    return {
        "asset_id": record["asset_id"],
        "last_stage": record["stage"],
        "record_sha256": record["record_sha256"],
        "completed": completed,
    }
