"""Run an instrumented tabletop fixture with all registered products present."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.station_rig import sha256_file

FIXTURE_SHA256 = "330594e7011ac312a836309ab8872d8035d7c37a16b4eb2bb7ccd03b3d529985"


def _fixture(path, temp):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != FIXTURE_SHA256:
        raise ValueError("the supplied fixture differs from the supported v3 contact_fixture.py")
    verified = temp / "contact_fixture.py"
    verified.write_bytes(data)
    spec = importlib.util.spec_from_file_location("product_contact_fixture", verified)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _product(path):
    import mujoco

    spec = mujoco.MjSpec.from_file(str(path))
    model = spec.compile()
    if (
        model.nbody != 2
        or model.njnt != 1
        or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
        or model.nu
        or model.neq
        or model.nplugin
        or np.any(model.geom_bodyid == 0)
    ):
        raise ValueError(
            f"expected one free product without a bench, controller or plugins: {path}"
        )
    document = ET.parse(path).getroot()
    supported = {
        "compiler",
        "option",
        "size",
        "visual",
        "statistic",
        "default",
        "asset",
        "worldbody",
    }
    if (
        any(n.tag not in supported for n in document)
        or document.findall(".//include")
        or document.find("worldbody/body") is None
    ):
        raise ValueError(f"export a flat standalone product MJCF: {path}")
    compiler = document.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(document, "compiler")
    for node in document.findall("asset/*"):
        if node.tag not in {"mesh", "texture", "material"}:
            raise ValueError(f"unsupported standalone product resource: {node.tag}")
        if "file" in node.attrib:
            directory = spec.meshdir if node.tag == "mesh" else spec.texturedir
            node.set("file", str((path.parent / directory / node.get("file")).resolve(strict=True)))
            if "name" not in node.attrib:
                node.set("name", Path(node.get("file")).stem)
        if node.tag == "texture" and any(k.startswith("file") and k != "file" for k in node.attrib):
            raise ValueError("export the texture as a single image")
    for key in ("meshdir", "texturedir", "assetdir"):
        compiler.attrib.pop(key, None)
    body = document.find("worldbody/body")
    body.set("name", "Product")
    for key in ("euler", "axisangle", "zaxis", "xyaxes", "quat"):
        body.attrib.pop(key, None)
    body.set("pos", "0 0 0")
    binary = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, binary)
    return document, model, hashlib.sha256(binary).hexdigest()


def _sites(dimensions):
    x, y, z = dimensions
    if x > 2 * y and x > 2 * z:
        return itertools.product((1,), (0.32, 0.60), (-0.45, -0.35, 0, 0.35, 0.45))
    return itertools.product((0, 1), (0.25, 0.48, 0.75), (0,))


def _fixture_scene(target, products, poses, fixture, temp):
    # Preserve the literal numeric data from the input. MjSpec.to_xml() rounds
    # vertex coordinates, enough to change contacts on thin packaging.
    target_xml = products[target][0]
    xml = temp / "assembled.xml"
    ET.ElementTree(target_xml).write(xml, encoding="utf-8")
    root = fixture.entry(xml)
    assets = root.find("asset")
    if assets is None:
        assets = ET.SubElement(root, "asset")
    x, y, yaw = poses[target]
    c, s = np.cos(yaw), np.sin(yaw)
    neighbors = {}
    for name, (document, _, _) in products.items():
        if name == target:
            continue
        for tag in ("default", "option", "compiler"):
            configs = [
                tuple(
                    ET.canonicalize(ET.tostring(q, encoding="unicode"), strip_text=True)
                    for q in doc.findall(tag)
                )
                for doc in (document, target_xml)
            ]
            if configs[0] != configs[1]:
                raise ValueError(f"products must share {tag} settings")
        prefix = f"other{len(neighbors)}_"
        body = copy.deepcopy(document.find("worldbody/body"))
        resources = [copy.deepcopy(q) for q in document.findall("asset/*")]
        for element in [body, *resources]:
            for node in element.iter():
                for attr in ("name", "mesh", "material", "texture"):
                    if attr in node.attrib:
                        node.set(attr, prefix + node.get(attr))
        dx, dy, angle = poses[name] - [x, y, yaw]
        body.set("name", prefix + "Product")
        body.set("pos", fixture.vec([c * dx + s * dy, -s * dx + c * dy, 0.001]))
        body.set("quat", fixture.vec([np.cos(angle / 2), 0, 0, np.sin(angle / 2)]))
        assets.extend(resources)
        root.find("worldbody").append(body)
        neighbors[name] = body.get("name")
    loaded = fixture.native(root)
    for name, (_, original, _) in products.items():
        index = loaded.body(neighbors.get(name, "Product")).id
        for field in ("body_mass", "body_ipos", "body_inertia", "body_iquat"):
            if not np.allclose(
                getattr(original, field)[1], getattr(loaded, field)[index], rtol=1e-5, atol=1e-9
            ):
                raise ValueError(f"fixture altered {name} {field}")
        source_geoms = original.geom_bodyid == 1
        loaded_geoms = loaded.geom_bodyid == index
        for field in (
            "geom_type",
            "geom_size",
            "geom_pos",
            "geom_quat",
            "geom_friction",
            "geom_solref",
            "geom_solimp",
            "geom_margin",
            "geom_gap",
            "geom_condim",
            "geom_contype",
            "geom_conaffinity",
        ):
            if not np.array_equal(
                getattr(original, field)[source_geoms], getattr(loaded, field)[loaded_geoms]
            ):
                raise ValueError(f"fixture altered {name} {field}")
    return root, neighbors


def _grip(fixture, root, neighbors, gauge, site, force):
    import mujoco

    axis, height, offset = site
    ids = None
    start = None
    drift = np.zeros(len(neighbors))
    interference = 0
    peak_force = 0.0
    min_gap = 0.0
    neighbor_trace = []

    def observe(model, state, step):
        nonlocal ids, start, interference, peak_force, min_gap
        if ids is None:
            ids = np.array([model.body(key).id for key in neighbors.values()], dtype=int)
        if step == 118:
            start = state.xpos[ids, :2].copy()
        if start is not None:
            np.maximum(drift, np.linalg.norm(state.xpos[ids, :2] - start, axis=1), out=drift)
        touched = False
        for i, contact in enumerate(state.contact):
            a, b = model.geom_bodyid[contact.geom]
            if min(a, b) == 0 or (a not in ids and b not in ids):
                continue
            wrench = np.zeros(6)
            if contact.efc_address >= 0:
                mujoco.mj_contactForce(model, state, i, wrench)
            peak_force = max(peak_force, abs(wrench[0]))
            min_gap = min(min_gap, contact.dist)
            touched |= wrench[0] > 1e-6 or contact.dist < -0.0001
        interference += int(touched)
        if hasattr(fixture, "GRIP_COLUMNS"):
            neighbor_trace.append((float(drift.max(initial=0)) * 1000, int(touched)))

    trial = fixture.pinch(
        root, gauge, axis, force, observe, height_fraction=height, lateral_fraction=offset
    )
    if "_trace" in trial:
        trial["_trace"] = np.column_stack((trial["_trace"], neighbor_trace))
    trial.update(
        axis=axis,
        height_fraction=height,
        lateral_fraction=offset,
        neighbor_drift_mm=dict(zip(neighbors, (drift * 1000).tolist(), strict=True)),
        interference_steps=interference,
        peak_interference_force_n=float(peak_force),
        min_interference_gap_m=float(min_gap),
        joint_passed=bool(trial["passed"] and not interference and (drift <= 0.001).all()),
    )
    return trial


def review(layout: Path, fixture_path: Path | None, output: Path) -> dict:
    """Probe the full matrix. Only predeclared required sites count towards the release verdict."""
    import mujoco

    if output.exists():
        raise FileExistsError(output)
    spec = json.loads(layout.read_text(encoding="utf-8"))
    items = spec["objects"]
    if not isinstance(items, dict) or not items:
        raise ValueError("the layout needs a nonempty objects mapping")
    products = {}
    poses = {}
    dimensions = {}
    for name, item in items.items():
        poses[name] = np.asarray(item["pose_xy_yaw_rad"], float)
        dimensions[name] = np.asarray(item["dimensions_m"], float)
        if (
            poses[name].shape != (3,)
            or dimensions[name].shape != (3,)
            or not np.isfinite(poses[name]).all()
            or not np.isfinite(dimensions[name]).all()
            or np.any(dimensions[name] <= 0)
        ):
            raise ValueError(f"invalid pose or test gauge for {name}")
        products[name] = _product((layout.parent / item["mjcf"]).resolve(strict=True))
    results = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        temp = Path(tmp)
        if fixture_path is None:
            from r2s2r.real2sim.qc import tabletop_fixture as fixture
        else:
            fixture = _fixture(fixture_path, temp)
        for name, item in items.items():
            root, neighbors = _fixture_scene(name, products, poses, fixture, temp)
            # Run the same drop in isolation, with the fixture's table and 480 Hz step.
            single, _ = _fixture_scene(name, {name: products[name]}, poses, fixture, temp)
            free = fixture.native(single)
            cloud = fixture.cloud(free, mujoco.MjData(free))
            drops = [
                {"input_deg": angle, **fixture.motion(free, cloud, angle, gap=0.03)}
                for angle in (0, 7, 15)
            ]
            x, y, z = dimensions[name]
            gauge = np.array([[-x / 2, -y / 2, 0.0], [x / 2, y / 2, z]])
            required = {tuple(r) for r in item.get("required_grips", [])}
            sites = list(_sites(dimensions[name]))
            if required.difference((*site, force) for site in sites for force in (8, 14)):
                raise ValueError(f"required grip outside the fixed matrix for {name}")
            trials = []
            controls = []
            for site in sites:
                if neighbors or fixture_path is None:
                    controls.append(_grip(fixture, root, neighbors, gauge, site, 0))
                for force in (8, 14):
                    row = _grip(fixture, root, neighbors, gauge, site, force)
                    row["required"] = (*site, force) in required
                    trials.append(row)
            failed = any(row["required"] and not row["joint_passed"] for row in trials)
            status = "FAIL" if failed else ("PASS" if required else "DIAGNOSTIC")
            results[name] = {
                "status": status,
                "compiled_sha256": products[name][2],
                "drops": drops,
                "grips": trials,
                "open_jaw_controls": controls,
            }
        trace_receipt = None
        if fixture_path is None:
            traces = {}
            for i, result in enumerate(results.values()):
                for kind in ("drops", "grips", "open_jaw_controls"):
                    for j, row in enumerate(result[kind]):
                        row["trace_key"] = f"p{i}_{kind}_{j}"
                        traces[row["trace_key"]] = row.pop("_trace")
            file = temp / "traces.npz"
            np.savez_compressed(file, **traces)
            digest = sha256_file(file)
            target = output.with_name(f"{output.stem}-{digest[:16]}.npz")
            try:
                os.link(file, target)
            except FileExistsError:
                if sha256_file(target) != digest:
                    raise ValueError("motion trace digest collision") from None
            trace_receipt = {
                "path": target.name,
                "sha256": digest,
                "step_hz": fixture.HZ,
                "drop_columns": fixture.DROP_COLUMNS,
                "grip_columns": fixture.GRIP_COLUMNS,
            }
    statuses = {r["status"] for r in results.values()}
    status = "FAIL" if "FAIL" in statuses else ("PASS" if statuses == {"PASS"} else "DIAGNOSTIC")
    receipt = {
        "profile": "product_motion/v1",
        "status": status,
        "layout_sha256": sha256_file(layout),
        "fixture_protocol": "reference_v3" if fixture_path else "instrumented_tabletop/v1",
        "fixture_sha256": FIXTURE_SHA256 if fixture_path else sha256_file(Path(fixture.__file__)),
        "mujoco_version": mujoco.__version__,
        "objects": results,
        "traces": trace_receipt,
    }
    with output.open("x", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, allow_nan=False)
        fp.write("\n")
    return receipt
