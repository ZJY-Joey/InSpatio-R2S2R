"""Exercise single-asset reconstruction with a procedural carton and explicit test approvals."""

import json
import os
import subprocess
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest

from r2s2r.cli.__main__ import main
from r2s2r.real2sim.assembly.primitives import author_box, box_hull
from r2s2r.real2sim.importers.station_rig import sha256_file

pytestmark = pytest.mark.isaac
SIZE = (0.08, 0.045, 0.12)


def _check_carton_colour(path):
    """The centre of every face on this untextured fixture is warm brown."""
    from PIL import Image

    with Image.open(path) as image:
        w, h = image.size
        patch = image.convert("RGB").crop((2 * w // 5, 2 * h // 5, 3 * w // 5, 3 * h // 5))
    r, g, b = np.median(np.asarray(patch), axis=(0, 1))
    assert r > 32 and r > g + 5 and g > b + 5, (path, r, g, b)


def carton(folder, glass=False):
    import trimesh
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    model = folder / "carton.glb"
    # glTF is Y-up. The USD base is Z-up, with the same origin.
    mesh = trimesh.creation.box(extents=(SIZE[0], SIZE[2], SIZE[1]))
    material = trimesh.visual.material.PBRMaterial(baseColorFactor=[180, 120, 68, 255])
    if glass:
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[170, 230, 255, 72], alphaMode="BLEND"
        )
    mesh.visual = trimesh.visual.TextureVisuals(material=material)
    mesh.export(model)
    mass = 0.22
    physics = {"mass_kg": mass, "static_friction": 0.55, "dynamic_friction": 0.42, "restitution": 0}
    author_box(folder / "base", "carton", SIZE, (0.5, 0.3, 0.1), physics)
    base = folder / "base/asset.usda"
    stage = Usd.Stage.Open(str(base))
    inertia = UsdPhysics.MassAPI(stage.GetDefaultPrim())
    inertia.CreateCenterOfMassAttr((0, 0, 0))
    inertia.CreatePrincipalAxesAttr(Gf.Quatf(1))
    inertia.CreateDiagonalInertiaAttr(
        tuple(mass / 12 * (sum(n * n for n in SIZE) - x * x) for x in SIZE)
    )
    stage.GetRootLayer().Save()

    stage = Usd.Stage.CreateNew(str(folder / "table.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Station").GetPrim())
    table = UsdGeom.Cube.Define(stage, "/Station/table")
    table.CreateSizeAttr(1)
    table.AddTranslateOp().Set((0, 0, -0.025))
    table.AddScaleOp().Set((1, 1, 0.05))
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    stage.GetRootLayer().Save()
    pose = np.eye(4)
    pose[2, 3] = SIZE[2] / 2 + 0.0005
    return (
        model,
        base,
        {
            "scene": "table.usda",
            "table_top_z_m": 0,
            "default_pose": pose.tolist(),
            "hull_m": box_hull(SIZE).tolist(),
        },
    )


@pytest.mark.parametrize("glass", [False, True], ids=["opaque", "glass"])
def test_checked_out_workflow_delivers_the_reviewed_carton(tmp_path, capfd, glass):
    from PIL import Image, ImageDraw
    from pxr import Usd, UsdShade, UsdUtils

    def run(*args):
        assert main(["world", "reconstruct", *map(str, args)]) == 0
        return json.loads(capfd.readouterr().out)

    def record(name, **fields):
        path = tmp_path / name
        path.write_text(json.dumps(fields), encoding="utf-8")
        return path

    model, base, workcell = carton(tmp_path, glass)
    part = "/Object/NativeAppearance/Visual/geometry_0/geometry_0"
    optics = {
        "glass_ior": 1.52,
        "glass_color": [0.72, 0.92, 1],
        "depth": 0.035,
        "frosting_roughness": 0.04,
        "thin_walled": False,
        "preview_opacity": 0.28,
    }
    job = tmp_path / "order"
    native = ["--isaac-python", os.environ["R2S2R_ISAAC_PYTHON"]]
    if os.environ.get("R2S2R_TEST_SHARE_GPU") == "1":
        native.append("--allow-busy-gpu")
    source = Image.new("RGB", (288, 192), "white")
    draw = ImageDraw.Draw(source)
    for i, (width, height) in enumerate([(48, 72), (27, 72)] * 2 + [(48, 27)] * 2):
        x, y = i % 3 * 96 + 48, i // 3 * 96 + 48
        draw.rectangle(
            (x - width // 2, y - height // 2, x + width // 2, y + height // 2), fill="peru"
        )
    board = tmp_path / "board.png"
    source.save(board)
    source.crop((0, 0, 96, 96)).save(tmp_path / "reference.png")
    axes = {
        name: {"basis": "direct_measurement", "source": "carton drawing", "mm": mm}
        for name, mm in zip("WDH", (80, 45, 120), strict=True)
    }
    measured = run("measure", "capture", record("plan.json", axes=axes, tolerance_mm=2))
    record("measurements.json", **measured)
    brief = record(
        "brief.json",
        asset_id="carton",
        route="capture",
        body_type="rigid",
        print_layout="none",
        dimensions_mm=measured["dimensions_mm"],
        dimension_tolerance_mm=2,
        dimension_basis={
            "state": "closed carton",
            "protrusions": None,
            "overall": {
                axis: {
                    "target_mm": entry["mm"],
                    "tolerance_mm": 2,
                    "source_type": "measured",
                    "source": entry["source"],
                }
                for axis, entry in axes.items()
            },
        },
        prompt="Show the carton from its six faces.",
        evidence={"measurements": "measurements.json"},
        references=["reference.png"],
        **({"glass_parts": {part: optics}} if glass else {}),
    )
    run("prepare", brief, job)
    design = run(
        "register-design",
        job,
        "fixture-call",
        record("call.json", **run("image-request", job)),
        board,
    )
    run(
        "approve-design",
        job,
        record(
            "design-review.json",
            asset_id="carton",
            decision="approved",
            user_message_ref="fixture-design-review",
            board_sha256=design["board_sha256"],
            design_record_sha256=design["record_sha256"],
            checks=dict.fromkeys(design["required_review_checks"], True),
        ),
    )
    assignment = run("modeler", job)
    assert assignment.get("glass_parts") == ({part: optics} if glass else None)
    binding = assignment["binding"]
    run(
        "modeler",
        job,
        "--receipt",
        record(
            "start.json",
            schema="asset.modeling-receipt/v1",
            event="modeling.started",
            worker_id="fixture-modeler",
            run_id="carton-run",
            event_id="start",
            binding=binding,
        ),
    )
    run("preflight", job)
    white = run("whitebox", job, model)
    run(
        "accept-whitebox",
        job,
        record(
            "whitebox-review.json",
            asset_id="carton",
            decision="approved",
            user_message_ref="fixture-whitebox-review",
            whitebox_sha256=white["record_sha256"],
        ),
    )
    material = run("material", job, model)
    assert material["geometry_sha256"] == white["geometry_sha256"]
    if not glass:
        _check_carton_colour(job / "material" / "side.png")
    run("engineer", job, base, "/Object/Visual", "--out", tmp_path / "engineer", *native)
    usd = tmp_path / "engineer/candidate/model.usdc"
    station = ["--asset-id", "carton", "--usd", usd, *native]
    run(
        "station",
        "local",
        *station,
        "--workcell",
        record("workcell.json", **workcell),
        "--out",
        tmp_path / "local",
    )
    run("station", "appearance", *station, "--model", model, "--out", tmp_path / "appearance")
    capture = tmp_path / "appearance/result.json"
    # Both sides of the comparison use the native glTF converter. Matching
    # silhouettes alone would let the same black face through twice.
    for index in range(6):
        if glass:
            assert sha256_file(capture.parent / "glb" / f"view-{index:02d}.png") != sha256_file(
                capture.parent / "usd" / f"view-{index:02d}.png"
            )
        else:
            for role in ("glb", "usd"):
                _check_carton_colour(capture.parent / role / f"view-{index:02d}.png")
    review = record(
        "appearance-review.json",
        asset_id="carton",
        reviewer="test fixture",
        decision="approved",
        reference="fixture-appearance-review",
        appearance_sha256=sha256_file(capture),
    )
    result = run(
        "submit",
        job,
        "--usd",
        usd,
        "--local",
        tmp_path / "local/result.json",
        "--appearance",
        capture,
        "--review",
        review,
    )
    assert result["glb_sha256"] == sha256_file(model)
    evidence = job / "local-evidence.json"
    assert evidence.read_bytes() == (tmp_path / "local/result.json").read_bytes()
    assert sha256_file(evidence) == result["evidence_sha256"]["local"]
    physics = json.loads(evidence.read_bytes())
    assert physics["spec"] == "r2s2r.reconstruction.local/v2"
    assert all(abs(t["end_gap_mm"]) <= t["tail_max_abs_gap_mm"] <= 2 for t in physics["trials"])
    out = tmp_path / "delivery"
    published = run("deliver", "usd", usd, out, "--job", job)
    moved = out.rename(tmp_path / "moved")
    entry = moved / "model.usdc"
    assert sha256_file(entry) == published["usd_sha256"]
    stage = Usd.Stage.Open(str(entry))
    assert stage.GetDefaultPrim()
    if glass:
        assert published["glass_parts"] == result["glass_parts"] == {part: optics}
        binding = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(part))
        surface = binding.ComputeBoundMaterial("full")[0]
        mdl = surface.ComputeSurfaceSource("mdl")[0]
        assert mdl.GetSourceAsset("mdl").path == "OmniGlass.mdl"
        assert mdl.GetInput("glass_ior").Get() == pytest.approx(1.52)
        assert surface.ComputeSurfaceSource()[0].GetIdAttr().Get() == "UsdPreviewSurface"
    layers, resources, unresolved = UsdUtils.ComputeAllDependencies(str(entry))
    assert [Path(layer.realPath) for layer in layers] == [entry]
    assert all(Path(path).resolve().is_relative_to(moved) for path in resources)

    # Standalone OpenUSD does not install Kit's material library. Inspect the
    # moved product with the target resolver, including any such shader.
    probe = tmp_path / "resolve_delivery.py"
    probe.write_text(
        dedent(
            """\
            import json
            import sys
            from pathlib import Path
            from isaacsim import SimulationApp

            entry, report = sys.argv[1:]
            app = SimulationApp({"headless": True, "multi_gpu": False})
            import carb.tokens
            from pxr import UsdUtils

            layers, assets, missing = UsdUtils.ComputeAllDependencies(entry)
            kit = carb.tokens.get_tokens_interface().resolve("${kit}")
            Path(report).write_text(json.dumps({
                "layers": [layer.realPath for layer in layers], "assets": list(assets),
                "missing": list(missing), "kit": kit,
            }), encoding="utf-8")
            app.close()
            """
        ),
        encoding="utf-8",
    )
    report = tmp_path / "resolved.json"
    subprocess.run(
        [os.environ["R2S2R_ISAAC_PYTHON"], probe, entry, report], check=True, timeout=180
    )
    native = json.loads(report.read_bytes())
    assert not native["missing"] and [Path(path) for path in native["layers"]] == [entry]
    library = (Path(native["kit"]) / "mdl").resolve(strict=True)
    shaders = []
    for asset in native["assets"]:
        path = Path(asset).resolve(strict=True)
        if not path.is_relative_to(moved):
            assert path.is_relative_to(library) and path.suffix == ".mdl"
            shaders.append(path.as_posix())
    assert all(any(path.endswith("/" + name) for path in shaders) for name in unresolved)
