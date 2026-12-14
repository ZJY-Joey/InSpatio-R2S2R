"""Run and bind native reconstruction evidence to one reviewed asset revision."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.qc import isaac_process
from r2s2r.real2sim.qc import reconstruction_glass as glass
from r2s2r.real2sim.qc.reconstruction_checks import validate_local
from r2s2r.real2sim.qc.reconstruction_usd import collider_budget, input_files, publish


def _station(name, arguments, out, isaac_python, allow_busy_gpu):
    """Keep failed logs available; a fresh run cannot adopt another run's output."""
    out = Path(out).resolve()
    # A virtual environment may use a symlink to its system interpreter.
    # Launch through the environment's own path so Python finds its packages.
    launcher = Path(isaac_python).absolute()
    if not launcher.is_file():
        raise FileNotFoundError(f"Isaac Sim Python launcher not found: {launcher}")
    out.mkdir(parents=True, exist_ok=False)
    job = isaac_process.write_job(out / "job.json", f"reconstruction_{name}", arguments)

    def preserve_timed_out_attempt():
        # This station created out exclusively. Keep partial images and the log
        # for diagnosis, then give the retry the same empty output paths.
        previous = out / "timed-out-attempt"
        previous.mkdir()
        for item in out.iterdir():
            if item != job and item != previous:
                item.rename(previous / item.name)

    receipt = isaac_process.run(
        job, launcher, allow_busy_gpu=allow_busy_gpu, on_retry=preserve_timed_out_attempt
    )["result"]
    path = out / "result.json"
    # Promote only after the shared watchdog observed the worker's completion marker.
    isaac_process.result_path(job).replace(path)
    if receipt.get("status") != "PASS":
        raise ValueError(f"{name} station did not pass; inspect {path}")
    return receipt


def engineer(job, base, visual_prim, out, isaac_python, allow_busy_gpu=False):
    """Mount the frozen material GLB on a portable copy of the supplied physics base."""
    from r2s2r.real2sim.assembly.reconstruction import material_record

    job = Path(job).resolve(strict=True)
    material = material_record(job)
    base = Path(base).resolve(strict=True)
    collider_budget(base, visual_prim=visual_prim)
    return _station(
        "engineer",
        {
            "asset_id": material["asset_id"],
            "model": str(job / "material" / "model.glb"),
            "model_sha256": material["model_sha256"],
            "material_record_sha256": material["record_sha256"],
            "glass_parts": material.get("glass_parts"),
            "base": str(base),
            "mount": visual_prim,
            "output": str(Path(out).resolve()),
        },
        out,
        isaac_python,
        allow_busy_gpu,
    )


def local(*, asset_id, usd, workcell, out, isaac_python, container=False, allow_busy_gpu=False):
    """Measure placement, tilted drop, angular response and optional containment."""
    return _station(
        "local",
        {
            "asset_id": asset_id,
            "usd": str(Path(usd).resolve(strict=True)),
            "workcell": str(Path(workcell).resolve(strict=True)),
            "container": container,
        },
        out,
        isaac_python,
        allow_busy_gpu,
    )


def impact(*, scene, assets, out, isaac_python, allow_busy_gpu=False):
    """Run the frozen striker trajectory against the declared bodies and dependencies."""
    return _station(
        "impact",
        {
            "scene": str(Path(scene).resolve(strict=True)),
            "assets": str(Path(assets).resolve(strict=True)),
        },
        out,
        isaac_python,
        allow_busy_gpu,
    )


def appearance(*, asset_id, model, usd, out, isaac_python, front_yaw=0.0, allow_busy_gpu=False):
    """Read back the artist's GLB and shipping USD from the same six directions."""
    return _station(
        "appearance",
        {
            "asset_id": asset_id,
            "model": str(Path(model).resolve(strict=True)),
            "usd": str(Path(usd).resolve(strict=True)),
            "output": str(Path(out).resolve()),
            "front_yaw": front_yaw,
        },
        out,
        isaac_python,
        allow_busy_gpu,
    )


def _document(raw, path):
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return record, hashlib.sha256(raw).hexdigest()


def _read(path):
    return _document(Path(path).read_bytes(), path)


def _write_once(path, payload):
    """Publish complete evidence without replacing an earlier revision."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        scratch = Path(stream.name)
    try:
        scratch.write_bytes(payload)
        try:
            os.link(scratch, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Work order already has a different {path.name}") from None
    finally:
        scratch.unlink(missing_ok=True)


def _check_local(physics, asset_id, files, usd_hash):
    if (
        physics.get("asset_id") != asset_id
        or physics.get("usd_sha256") != usd_hash
        or physics.get("input_files") != files
    ):
        raise ValueError("Local evidence differs from the tested asset or dependencies")
    validate_local(physics)


def _check_frames(capture, folder):
    from PIL import Image

    front = capture["front_yaw"]
    if not math.isfinite(front):
        raise ValueError("Invalid appearance orientation")
    directions = [((front + a) % 360, 0) for a in (0, 90, 180, 270)] + [(front, 90), (front, -90)]
    for role in ("glb", "usd"):
        frames = capture["views"][role]
        if [(f["azimuth"], f["elevation"]) for f in frames] != directions:
            raise ValueError(f"Incomplete registered {role} views")
        for i, frame in enumerate(frames):
            if frame["file"] != f"{role}/view-{i:02d}.png":
                raise ValueError(f"Unexpected {role} frame name")
            path = (folder / frame["file"]).resolve(strict=True)
            path.relative_to(folder)
            if sha256_file(path) != frame["sha256"] or frame["center_changed_pixels"] < 64:
                raise ValueError(f"Changed or empty {role} frame {i}")
            with Image.open(path) as image:
                if image.format != "PNG" or list(image.size) != [1024, 1024]:
                    raise ValueError(f"Unexpected {role} image dimensions or format")
                image.verify()


def submit(job, usd, local, appearance, review, impact=None):
    """Bind a verified material checkpoint, simulated evidence and its human decision."""
    from r2s2r.real2sim.assembly.reconstruction import material_record
    from r2s2r.real2sim.assembly.reconstruction_order import content_digest

    job, usd = Path(job).resolve(strict=True), Path(usd).resolve(strict=True)
    material = material_record(job)
    asset_id = material["asset_id"]
    files = input_files(usd)
    if "glass_parts" in material:
        glass.verify_file(usd, material["glass_parts"])
    hashes = {}
    raw_local = Path(local).read_bytes()
    physics, hashes["local"] = _document(raw_local, local)
    _check_local(physics, asset_id, files, files[usd.name])
    capture, hashes["appearance"] = _read(appearance)
    if (
        capture.get("spec") != "r2s2r.reconstruction.appearance/v1"
        or capture.get("status") != "PASS"
        or capture.get("asset_id") != asset_id
        or capture.get("usd_sha256") != files[usd.name]
        or capture.get("input_files") != files
    ):
        raise ValueError("Appearance evidence differs from the tested asset or dependencies")
    if capture["glb_sha256"] != material["model_sha256"]:
        raise ValueError("Appearance capture belongs to a different material GLB")
    _check_frames(capture, Path(appearance).resolve().parent)
    signoff, hashes["human_review"] = _read(review)
    if (
        signoff.get("asset_id") != asset_id
        or signoff.get("appearance_sha256") != hashes["appearance"]
        or signoff.get("decision") != "approved"
        or not all(
            isinstance(signoff.get(k), str) and signoff[k].strip()
            for k in ("reviewer", "reference")
        )
    ):
        raise ValueError(
            "Expected a named human approval of this asset and exact appearance receipt"
        )
    if impact is not None:
        hit, hashes["impact"] = _read(impact)
        if (
            hit.get("spec") != "r2s2r.reconstruction.impact/v1"
            or hit.get("status") != "PASS"
            or asset_id not in hit.get("hit_assets", [])
            or not hit.get("frames")
            or any(
                hit.get("dependencies", {})
                .get(asset_id, {})
                .get("asset.usdc" if name == usd.name else name)
                != value
                for name, value in files.items()
            )
        ):
            raise ValueError("Impact evidence does not record a hit on this engineering USD")
    result = {
        "spec": "r2s2r.reconstruction.submission/v1",
        "status": "PASS",
        "asset_id": asset_id,
        "material_record_sha256": material["record_sha256"],
        "glb_sha256": material["model_sha256"],
        "usd_sha256": files[usd.name],
        "input_files": files,
        "evidence_sha256": hashes,
        "colliders": collider_budget(usd),
        "reviewer": signoff["reviewer"],
        "reference": signoff["reference"],
    }
    if "glass_parts" in material:
        result["glass_parts"] = material["glass_parts"]
    path = job / "submission.json"
    result["content_sha256"] = content_digest(result)
    # A legacy submission can be revalidated with its original inputs, never a replacement.
    existing = path.exists()
    if existing and _read(path)[0] != result:
        raise ValueError("Work order already has a different submission")
    _write_once(job / "local-evidence.json", raw_local)
    if not existing:
        payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        _write_once(path, payload.encode("utf-8"))
    return result


def _approved(job):
    from r2s2r.real2sim.assembly.reconstruction import material_record
    from r2s2r.real2sim.assembly.reconstruction_order import content_digest

    material = material_record(job)
    receipt, _ = _read(job / "submission.json")
    checksum = receipt.pop("content_sha256", None)
    if (
        content_digest(receipt) != checksum
        or receipt.get("spec") != "r2s2r.reconstruction.submission/v1"
        or receipt.get("status") != "PASS"
        or receipt.get("asset_id") != material["asset_id"]
        or receipt.get("material_record_sha256") != material["record_sha256"]
        or receipt.get("glb_sha256") != material["model_sha256"]
        or receipt.get("glass_parts") != material.get("glass_parts")
        or not receipt.get("input_files")
    ):
        raise ValueError("Submission differs from the current material checkpoint")
    evidence = job / "local-evidence.json"
    if not evidence.is_file():
        raise ValueError("Missing local evidence. Run submit again with the original receipts.")
    physics, local_hash = _read(evidence)
    digests = receipt.get("evidence_sha256")
    if not isinstance(digests, dict) or digests.get("local") != local_hash:
        raise ValueError("Local evidence differs from the approved receipt")
    _check_local(physics, receipt["asset_id"], receipt["input_files"], receipt["usd_sha256"])
    return receipt


def deliver_approved(job, source, destination, root=None):
    """Deliver the files accepted in the submission, including the resource closure."""
    receipt = _approved(Path(job))
    source = Path(source).resolve(strict=True)
    if receipt["input_files"].get(source.name) != receipt["usd_sha256"]:
        raise ValueError("Specify the approved USD entry")
    return publish(
        source,
        destination,
        root,
        expected_files=receipt["input_files"],
        glass_parts=receipt.get("glass_parts"),
    )


def status(job):
    from r2s2r.real2sim.assembly.reconstruction import status as authoring_status

    result = authoring_status(job)
    if (job / "submission.json").exists():
        receipt = _approved(job)
        result["last_stage"] = "submitted"
        result["usd_sha256"] = receipt["usd_sha256"]
        result["completed"].append("submitted")
    return result
