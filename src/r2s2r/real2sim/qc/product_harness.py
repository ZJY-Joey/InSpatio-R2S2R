"""Run the frozen product work order and promote only a tested complete tabletop."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from r2s2r.real2sim.assembly import photo_atlas, product_bundle, product_scene
from r2s2r.real2sim.assembly.product_order import freeze, geometry_view, write
from r2s2r.real2sim.importers.station_rig import relative, sha256_file
from r2s2r.real2sim.qc import (
    isaac_process,
    product_formats,
    product_motion,
    product_render,
    tabletop_holdout,
)


def _job(folder, task, arguments, python):
    folder.mkdir(parents=True, exist_ok=True)
    job = isaac_process.write_job(folder / (task + ".json"), task, arguments)
    return isaac_process.run(job, python)["result"]


def _paths(base, folder, views):
    result = []
    for v in views:
        row = dict(v)
        for k in ("photo", "mask"):
            row[k] = relative(base / v[k], folder)
        result.append(row)
    return result


def _baseline(out, name, item):
    source = out / item["source_dir"]
    dest = out / "baseline" / "assets" / name
    product_bundle.copy_product(source, dest)
    workspace = out / "appearance" / name
    workspace.mkdir(parents=True)
    app = item["appearance"].copy()
    app.update(
        views=_paths(out, workspace, app["views"]),
        usd=relative(product_bundle.usd_entry(source), workspace),
        mesh=item["mesh"],
    )
    spec = workspace / "registered.json"
    write(spec, app)
    receipt = photo_atlas.bake(str(spec), workspace / "atlas")
    new = workspace / "atlas" / "base_color.png"
    target = dest / item["texture"]
    product_bundle.replace_colour(dest / "model.glb", sha256_file(target), new)
    shutil.copyfile(new, target)
    return receipt


def _verdict(fail, missing):
    return "REWORK" if fail else ("UNVERIFIED" if missing else "PASS")


def _evaluate(item, fmt, native, motion, appearance):
    failures, missing = [], []
    if not all(fmt["checks"].values()):
        failures.append(
            {
                "check": "exports",
                "failed": [k for k, v in fmt["checks"].items() if not v],
                "action": "inspect the failing format pair, physical field or bound texture before re-export",
            }
        )
    if native["status"] != "PASS" or native["physx_shapes"] > item["max_parts"]:
        worst = max(native["phases"].values(), key=lambda v: v["max_mm"] or 0)
        failures.append(
            {
                "check": "native_collision",
                "cooked_shapes": native["physx_shapes"],
                "peak_mm": worst["max_mm"],
                "location": worst["worst"],
                "action": "inspect the first contact along this ray; repair the collision surface against the frozen visual",
            }
        )
    if fmt["liquid"]["status"] == "FAIL":
        failures.append(
            {
                "check": "liquid_volume",
                "action": "repair the closed liquid and shell geometry against the declared fill",
            }
        )
    if fmt["liquid"]["status"] == "UNVERIFIED":
        missing.append(fmt["liquid"]["reason"])
    if not all(d.get("settled") for d in motion["drops"]):
        failures.append(
            {
                "check": "table_support",
                "action": "inspect the support surface, drift, load and final speed for the failed drop",
            }
        )
    required = [g for g in motion["grips"] if g["required"]]
    bad = [
        {k: g[k] for k in ("axis", "height_fraction", "lateral_fraction", "force_N")}
        for g in required
        if not g["joint_passed"]
    ]
    if not required:
        missing.append("declare the required jaw sites before running a promotion trial")
    if bad:
        failures.append(
            {
                "check": "required_grips",
                "sites": bad,
                "action": "inspect both finger loads, lift, tilt and neighbor interference at these sites",
            }
        )
    if any(c["passed"] for c in motion["open_jaw_controls"]):
        failures.append(
            {"check": "zero_force", "action": "inspect lift or load without closing force"}
        )
    area = 1 - appearance["estimated_surface_area_fractions"][0]
    if area < item.get("min_photo_area_fraction", 0):
        failures.append(
            {
                "check": "photo_coverage",
                "action": "supply registered views of the missing required surface",
            }
        )
    heldout = native.get("heldout")
    if not heldout:
        missing.append("independent registered geometry view")
    elif "min_holdout_iou" not in item:
        missing.append(
            "no silhouette acceptance level declared before this run; retain the measured IoU"
        )
    elif heldout["iou"] < item.get("min_holdout_iou", 0):
        failures.append(
            {
                "check": "heldout_silhouette",
                "action": "review the registered contour before changing the visual fit",
            }
        )
    missing.extend(item.get("blocking_evidence", []))
    return {
        "status": _verdict(failures, missing),
        "failures": failures,
        "missing": missing,
        "photo_area_fraction": area,
        "geometry_holdout_iou": heldout["iou"] if heldout else None,
        "native_shapes": native["physx_shapes"],
        "passed_grips": sum(g["joint_passed"] for g in motion["grips"]),
        "grip_trials": len(motion["grips"]),
        "required_passed": len(required) - len(bad),
        "required_sites": len(required),
    }


def _trial(out, variant, order, appearances, python, reference_fixture, tabletop=None):
    group = out / variant
    qc = group / "review"
    qc.mkdir(parents=True)
    layout = {"objects": {}}
    for name, item in order.items():
        layout["objects"][name] = {k: item[k] for k in ("dimensions_m", "pose_xy_yaw_rad")}
        layout["objects"][name].update(
            mjcf=f"../assets/{name}/model.xml", required_grips=item.get("required_grips", [])
        )
    write(qc / "layout.json", layout)
    motion = product_motion.review(qc / "layout.json", None, qc / "motion.json")
    if reference_fixture:
        original = product_motion.review(
            qc / "layout.json", reference_fixture, qc / "reference-motion.json"
        )
        comparison = {}
        for name, data in original["objects"].items():
            rows = []
            for a, b in zip(data["grips"], motion["objects"][name]["grips"], strict=True):
                site = ["axis", "height_fraction", "lateral_fraction", "force_N"]
                if any(a[k] != b[k] for k in site):
                    raise ValueError(
                        "reference fixture and instrumented fixture used different sites"
                    )
                rows.append(
                    {
                        "site": [a[k] for k in site],
                        "reference_passed": a["joint_passed"],
                        "instrumented_passed": b["joint_passed"],
                        "lift_difference_mm": b["lift_mm"] - a["lift_mm"],
                    }
                )
            comparison[name] = {
                "agreed": sum(r["reference_passed"] == r["instrumented_passed"] for r in rows),
                "trials": len(rows),
                "sites": rows,
            }
        write(qc / "reference-comparison.json", comparison)
    result = {}
    remedies = {}
    for name, item in order.items():
        asset = group / "assets" / name
        folder = qc / name
        folder.mkdir()
        fmt = product_formats.inspect(asset, item)
        write(folder / "formats.json", fmt)
        args = {"usd": relative(product_bundle.usd_entry(asset), folder), "inspect_cooking": True}
        held = geometry_view(name, item, tabletop, out)
        if held is not None:
            write(folder / "holdout.json", _paths(out, folder, [held])[0])
            args["heldout"] = "holdout.json"
        native = _job(folder, "contact_surface", args, python)
        result[name] = _evaluate(item, fmt, native, motion["objects"][name], appearances[name])
        source_views_agree = all(
            p["passed"] for key in ("usd_to_glb", "usd_to_mjcf") for p in fmt["fit"][key].values()
        )
        if source_views_agree:
            if not fmt["checks"]["geometry"] or not fmt["checks"]["convex_count"]:
                remedies[name] = "fit_sections"
            elif native["status"] != "PASS" or native["physx_shapes"] > item["max_parts"]:
                remedies[name] = "inspect_cooking"
    cameras = product_scene.compose(
        group, order, {n: i["appearance"]["views"] for n, i in order.items()}, tabletop
    )
    render_dir = qc / "renders"
    scene = group / "scene.usda"
    scene_hash = sha256_file(scene) if tabletop is not None else None
    renders = _job(
        render_dir,
        "product_render",
        {"scene": relative(scene, render_dir), "cameras": cameras},
        python,
    )
    photos = product_render.compare_photos(out, render_dir, renders, order)
    write(render_dir / "phone-comparison.json", photos)
    check = None
    if tabletop is not None:
        if sha256_file(scene) != scene_hash:
            raise ValueError("the registered scene changed during review")
        check = tabletop_holdout.compare(out, render_dir, tabletop, renders)
        check["scene_sha256"] = scene_hash
        write(render_dir / "tabletop.json", check)
    for name, item in order.items():
        hold = item.get("geometry_holdout")
        if not hold or "min_holdout_iou" not in item:
            continue
        iou = (
            check["products"][name]["iou"]
            if hold == "tabletop"
            else photos[name][hold - 1]["silhouette_iou"]
        )
        if iou is not None and iou < item["min_holdout_iou"]:
            result[name]["failures"].append(
                {
                    "check": "rendered_silhouette",
                    "action": "compare the rendered mesh and independent phone outline",
                }
            )
            result[name]["status"] = "REWORK"
    problems = [name for name, row in result.items() if row["status"] == "REWORK"]
    unknowns = [name for name, row in result.items() if row["status"] == "UNVERIFIED"]
    if renders["status"] != "PASS":
        problems.append("fixed_camera_relighting")
    review = {
        "products": result,
        "geometry_rework": remedies,
        "render_check": renders["status"],
        "scene": "scene.usda",
        "motion": "review/motion.json",
        "reference_motion": "review/reference-motion.json" if reference_fixture else None,
    }
    if check is not None:
        review["tabletop"] = {
            "status": check["status"],
            "receipt": "review/renders/tabletop.json",
            "scene_sha256": scene_hash,
        }
        if check["status"] == "REWORK":
            problems.append("tabletop")
        elif check["status"] == "UNVERIFIED":
            unknowns.append("tabletop")
    review["status"] = _verdict(problems, unknowns)
    write(group / "review.json", review)
    return review


def _publish(out, variant, order, scene_hash=None):
    from r2s2r.real2sim.importers import object_asset

    selected = out / variant
    # Construct a fresh product set first; consumers never see a partially published set.
    stage = out / "approved.tmp"
    for name, item in order.items():
        folder = stage / "assets" / name
        expected = json.loads((selected / "review" / name / "formats.json").read_text())["files"]
        actual = product_bundle.copy_product(selected / "assets" / name, folder)
        if actual != expected:
            raise ValueError("a reviewed resource changed before promotion")
        product_bundle.dependencies(folder)
        record = object_asset.inspect_usd(str(product_bundle.usd_entry(folder)), str(folder), name)
        record["source"] = "registered_photos_and_declared_physical_sources"
        for k in record["physics"]["source"]:
            field = "mass" if k == "mass_kg" else "contact"
            record["physics"]["source"][k] = item["provenance"][field]["source"]
        record["provenance"] = item["provenance"]
        write(folder / "object.json", record)
        object_asset.load(folder)
    shutil.copyfile(selected / "scene.usda", stage / "scene.usda")
    if scene_hash is not None and sha256_file(stage / "scene.usda") != scene_hash:
        raise ValueError("the registered scene changed before promotion")
    write(
        stage / "files.json",
        {
            p.relative_to(stage).as_posix(): sha256_file(p)
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        },
    )
    stage.rename(out / "approved")


def _candidate(out, name, item, method):
    """Keep an unsupported repair out of the evaluated layout; record the unchanged baseline."""
    base = out / "baseline" / "assets" / name
    directory = out / "repair" / "assets"
    directory.mkdir(parents=True, exist_ok=True)
    if method is None:
        product_bundle.copy_product(base, directory / name)
        return {"method": "carry_baseline"}
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        working = Path(tmp) / name
        product_bundle.copy_product(base, working)
        native = json.loads(
            (out / "baseline" / "review" / name / "contact_surface.result.json").read_text()
        )
        cooking = native["cooking"] if method == "inspect_cooking" else None
        try:
            if cooking == {}:
                raise ValueError("no supported cooked convex meshes to split")
            proposal = product_bundle.repair(
                working, item["mesh"], "xyz".index(item["repair_axis"]), item["max_parts"], cooking
            )
        except ValueError as error:
            product_bundle.copy_product(base, directory / name)
            return {"method": "carry_baseline", "requires_manual_rework": str(error)}
        working.rename(directory / name)
        return proposal


def run(order: Path, out: Path, python: str, reference_fixture: Path | None = None) -> dict:
    """Freeze, bake, test, propose one bounded repair and hand off one verified variant."""
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "spec": "r2s2r.product_review/v1",
        "scope": "rigid tabletop product",
        "status": "UNVERIFIED",
        "approved": None,
        "variants": {},
    }
    try:
        frozen = freeze(order.resolve(strict=True), out)
        products = frozen["products"]
        result["order_sha256"] = sha256_file(out / "order.json")
        appearances = {name: _baseline(out, name, item) for name, item in products.items()}
        tabletop = frozen.get("tabletop")
        baseline = _trial(
            out, "baseline", products, appearances, python, reference_fixture, tabletop
        )
        result["variants"]["baseline"] = baseline
        result["status"] = baseline["status"] if baseline["status"] != "PASS" else "UNVERIFIED"
        write(out / "result.json", result)
        eligible = [n for n in baseline["geometry_rework"] if "repair_axis" in products[n]]
        selected = "baseline"
        if eligible:
            proposed = {
                name: _candidate(
                    out,
                    name,
                    item,
                    baseline["geometry_rework"].get(name) if name in eligible else None,
                )
                for name, item in products.items()
            }
            write(out / "repair" / "proposal.json", proposed)
            attempt = _trial(
                out, "repair", products, appearances, python, reference_fixture, tabletop
            )
            result["variants"]["repair"] = attempt
            paired = {}
            for name, item in products.items():
                a, b = (
                    json.loads((out / k / "review" / name / "formats.json").read_text())
                    for k in ("baseline", "repair")
                )
                fixed = (
                    "usd_visual_sha256",
                    "usd_mass_kg",
                    "mjcf_mass_kg",
                    "usd_com_m",
                    "mjcf_com_m",
                    "usd_inertia_kg_m2",
                    "mjcf_inertia_kg_m2",
                    "usd_contact_materials",
                    "mjcf_contact_parameters",
                )
                changed = [k for k in fixed if a[k] != b[k]]
                changed.extend(
                    k for k in ("model.glb", item["texture"]) if a["files"][k] != b["files"][k]
                )
                before, after = (
                    v["products"][name]["geometry_holdout_iou"] for v in (baseline, attempt)
                )
                paired[name] = {
                    "changed_frozen_fields": changed,
                    "geometry_holdout_iou": [before, after],
                    "passed_candidate_gates": attempt["products"][name]["status"] == "PASS",
                    "preserves_baseline": not changed
                    and before is not None
                    and after is not None
                    and after >= before,
                }
            result["paired"] = paired
            if attempt["status"] == "PASS" and all(
                v["preserves_baseline"] for v in paired.values()
            ):
                selected = "repair"
        accepted = result["variants"][selected]
        if accepted["status"] == "PASS":
            _publish(out, selected, products, accepted.get("tabletop", {}).get("scene_sha256"))
            result.update(approved="approved", selected=selected)
        result["status"] = accepted["status"]
    except Exception as error:
        result["error"] = str(error)
        write(out / "result.json", result)
        raise
    write(out / "result.json", result)
    return result
