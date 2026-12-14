"""`r2s2r world`: the offline half of every command, on a synthetic station and synthetic
episodes. What needs Isaac Sim is prepared here (``--prepare-only``) and checked as a job file."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from r2s2r.cli.__main__ import main
from r2s2r.datasets.storage import ACTION, STATE, data_path, video_path
from r2s2r.real2sim.importers.station_rig import sha256_file

pytestmark = pytest.mark.fast


def cli(capsys, *args) -> dict:
    """Run `r2s2r world ...` and return its JSON report."""
    assert main(["world", *map(str, args)]) == 0
    return json.loads(capsys.readouterr().out)


def write_dataset(root: Path, station, log, frames: dict | None, encode) -> Path:
    """A LeRobot v2.1 dataset with one episode of the synthetic station: rows at the frame
    times, the arms' axes named after their joints, and (with ``frames``) the videos."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    times = next(iter(log.frame_times.values()))
    names, columns = [], {STATE: [], ACTION: []}
    for arm, model in station.arms.items():
        names += [f"{arm}.{joint}" for joint in model.joints] + [f"{arm}.gripper"]
        columns[STATE].append(log.measured(arm, times))
        columns[ACTION].append(np.stack([log.commanded(arm, t) for t in times]))
    table = {"timestamp": pa.array(times.astype(np.float32).tolist(), pa.float32())}
    for key, parts in columns.items():
        table[key] = pa.array(np.hstack(parts).astype(np.float32).tolist(), pa.list_(pa.float32()))
    (root / data_path(0, 1000)).parent.mkdir(parents=True)
    pq.write_table(pa.table(table), root / data_path(0, 1000))
    features = {
        key: {"dtype": "float32", "shape": [len(names)], "names": names} for key in (STATE, ACTION)
    }
    info = {"codebase_version": "v2.1", "fps": log.fps, "chunks_size": 1000, "features": features}
    (root / "meta").mkdir()
    (root / "meta/info.json").write_text(json.dumps(info))
    for key, images in (frames or {}).items():
        encode(root / video_path(0, 1000, key), np.stack(images)[:, :, :, ::-1], fps=round(log.fps))
    return root


@pytest.fixture
def station_file(world_parts, tmp_path, capsys) -> Path:
    """`r2s2r world station --prepare-only` on the synthetic calibration."""
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps(world_parts.calibration_record(sha256_file(world_parts.ARM_URDF)))
    )
    simulation = tmp_path / "simulation.json"
    simulation.write_text(json.dumps(world_parts.SIMULATION))
    options = [
        "--urdf",
        world_parts.ARM_URDF,
        "--robot-usd",
        tmp_path / "robot/robot.usd",
        "--simulation",
        simulation,
    ]
    report = cli(
        capsys,
        "station",
        "--calibration",
        calibration,
        *options,
        "--out",
        tmp_path / "station",
        "--prepare-only",
    )
    assert report["arms"] == ["left", "right"] and report["cameras"] == [
        "view_front",
        "view_left",
        "view_right",
    ]
    job = json.loads(Path(report["prepared"]).read_text())
    assert job == {"task": "station", "arguments": {"station": "station.json"}}
    return Path(report["station"])


def test_the_station_comes_from_a_calibration_and_refuses_another_description(
    world_parts, station_file, tmp_path, capsys
):
    record = json.loads(station_file.read_text())
    assert (
        record["source"]["kind"] == "calibration"
        and record["arms"]["left"]["usd"] == "../robot/robot.usd"
    )
    other = tmp_path / "edited.urdf"
    other.write_text(world_parts.ARM_URDF.read_text() + "<!-- edited -->")
    arguments = [
        "world",
        "station",
        "--calibration",
        tmp_path / "calibration.json",
        "--urdf",
        other,
    ]
    arguments += [
        "--robot-usd",
        "robot.usd",
        "--simulation",
        tmp_path / "simulation.json",
        "--out",
        tmp_path / "s2",
        "--prepare-only",
    ]
    with pytest.raises(SystemExit) as stopped:
        main([str(a) for a in arguments])
    assert stopped.value.code == 2 and "not the robot description" in capsys.readouterr().err


def test_objects_are_prepared_as_jobs_with_their_physics_and_its_source(tmp_path, capsys):
    box = ["--box", 0.05, 0.05, 0.05, "--name", "crate", "--colour", 0.5, 0.1, 0.1, "--mass", 0.06]
    report = cli(
        capsys,
        "object",
        *box,
        "--friction",
        0.9,
        0.8,
        "--out",
        tmp_path / "crate",
        "--prepare-only",
    )
    job = json.loads(Path(report["prepared"]).read_text())
    assert job["task"] == "object_box" and job["arguments"]["size"] == [0.05, 0.05, 0.05]
    physics = job["arguments"]["physics"]
    assert physics == {
        "restitution": 0.0,
        "source": "prior",
        "mass_kg": 0.06,
        "static_friction": 0.9,
        "dynamic_friction": 0.8,
    }
    (tmp_path / "vendor").mkdir()
    external = [
        "--usd",
        tmp_path / "vendor/carton.usd",
        "--name",
        "carton",
        "--mass",
        0.3,
        "--source",
        "weighed",
        "--yaw-symmetry",
        180,
    ]
    report = cli(
        capsys, "object", *external, "--out", tmp_path / "objects/carton", "--prepare-only"
    )
    job = json.loads(Path(report["prepared"]).read_text())
    assert job["task"] == "object_usd" and job["arguments"]["usd"] == "../../vendor/carton.usd"
    assert (
        job["arguments"]["priors"]["source"] == "weighed"
        and job["arguments"]["yaw_symmetry_deg"] == 180.0
    )
    with pytest.raises(SystemExit):  # a box without a mass: nothing is guessed
        main(
            [
                "world",
                "object",
                "--box",
                "0.05",
                "0.05",
                "0.05",
                "--name",
                "x",
                "--out",
                str(tmp_path / "x"),
                "--prepare-only",
            ]
        )
    assert "needs --mass and --friction" in capsys.readouterr().err


def test_a_job_needs_isaac_sims_python_and_runs_under_the_watchdog(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("R2S2R_ISAAC_PYTHON", raising=False)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"task": "probe", "arguments": {}}))
    with pytest.raises(SystemExit):
        main(["world", "run", str(job)])
    assert "give --isaac-python" in capsys.readouterr().err
    with pytest.raises(
        SystemExit
    ):  # this Python has no Isaac Sim: the job fails, with its log's end
        main(
            [
                "world",
                "run",
                str(job),
                "--isaac-python",
                __import__("sys").executable,
                "--allow-busy-gpu",
            ]
        )
    assert "Isaac job job.json failed" in capsys.readouterr().err


@pytest.mark.parametrize("prepared", [False, True], ids=["direct", "prepared"])
@pytest.mark.parametrize("status", ["PASS", "UNVERIFIED", "FAIL"])
def test_bundle_inspection_verdict_controls_exit(tmp_path, capsys, monkeypatch, prepared, status):
    from r2s2r.real2sim.qc import isaac_process

    result = {"profile": "collect_bundle_structure/v1", "status": status}
    monkeypatch.setattr(isaac_process, "run", lambda *args: {"result": result})
    args = ["inspect-bundle", "--manifest", tmp_path / "manifest.json", "--out", tmp_path / "qc"]
    if prepared:
        job = cli(capsys, *args, "--prepare-only")["prepared"]
        args = ["run", job]
    if status == "PASS":
        assert cli(capsys, *args, "--isaac-python", "kit-python")["result"] == result
    else:
        with pytest.raises(SystemExit) as error:
            cli(capsys, *args, "--isaac-python", "kit-python")
        assert error.value.code == 2
        assert f"bundle inspection {status}" in capsys.readouterr().err


def test_register_finds_the_start_poses_and_the_final_state(
    world_parts, world_station, world_pair, station_file, tmp_path, capsys, video_encoder
):
    log, frames, truth = world_parts.viewing_episode(world_station, world_pair)
    dataset = write_dataset(tmp_path / "dataset", world_station, log, frames, video_encoder)
    report = cli(
        capsys,
        "register",
        "--station",
        station_file,
        "--task",
        world_pair.path,
        "--dataset",
        dataset,
        "--episodes",
        0,
        "--out",
        tmp_path / "register",
    )
    assert report["camera_offset_ms"] == {
        "view_left": 0.0,
        "view_right": 0.0,
    }  # too little motion to measure
    objects = report["episodes"]["0"]["objects"]
    assert objects["alpha"]["refined_by_wrist_camera"] and objects["alpha"]["frames_used"] == 12
    assert not objects["beta"]["refined_by_wrist_camera"]
    folder = tmp_path / "register/episode_000000"
    poses = json.loads((folder / "poses.json").read_text())
    final = poses["objects"]["alpha"]["final"]
    assert np.hypot(final["x"] - truth["alpha"][0], final["y"] - truth["alpha"][1]) < 0.002
    reference = json.loads((folder / "reference.json").read_text())
    assert reference["frame"] == 87 and reference["missing"] == []  # 0.1 s before the end
    for name in ("start-front.jpg", "wrist-alpha.jpg", "final-front.jpg"):
        assert (folder / name).is_file()


def test_compose_replay_audit_and_compare_fit_together(
    world_parts, world_station, world_pair, station_file, tmp_path, capsys, video_encoder
):
    log, poses, reference, trace = world_parts.transfer_episode(world_station, world_pair)
    dataset = write_dataset(tmp_path / "dataset", world_station, log, None, video_encoder)
    (tmp_path / "poses.json").write_text(json.dumps(poses))
    (tmp_path / "reference.json").write_text(json.dumps(reference))
    world = tmp_path / "world"
    report = cli(
        capsys,
        "compose",
        "--station",
        station_file,
        "--task",
        world_pair.path,
        "--poses",
        tmp_path / "poses.json",
        "--variants",
        "--out",
        world,
        "--prepare-only",
    )
    job = json.loads(Path(report["prepared"]).read_text())
    assert job["task"] == "compose" and job["arguments"]["station"] == "../station/station.json"
    assert job["arguments"]["variants"] is True and job["arguments"]["out_dir"] == "."
    # What `compose` leaves in Isaac Sim: the world's record (the USD files are not needed here).
    variants = {
        "mu-25": {
            "kind": "friction",
            "scale": 0.75,
            "world": "world_mu-25.usda",
            "poses": "../poses.json",
        }
    }
    variants["half_step"] = {
        "kind": "physics_hz",
        "scale": 2.0,
        "world": "world.usda",
        "poses": "../poses.json",
    }
    record = {
        "world": "world.usda",
        "station": "../station/station.json",
        "poses": "../poses.json",
        "variants": variants,
    }
    record["task"] = str(world_pair.path)
    (world / "world.json").write_text(json.dumps(record))
    episode = ["--dataset", dataset, "--episode", 0]
    runs = tmp_path / "runs"
    report = cli(
        capsys,
        "replay",
        "--world-dir",
        world,
        *episode,
        "--out",
        runs / "nominal",
        "--prepare-only",
    )
    job = json.loads(Path(report["prepared"]).read_text())["arguments"]
    assert (
        job["world"] == "../../world/world.usda"
        and job["objects"] == ["alpha", "beta"]
        and job["physics_hz"] == 250
    )
    commands = np.load(runs / "nominal/commands.npz")
    assert commands["right.targets"].shape == (180, 5) and float(
        commands["t_end"]
    ) == pytest.approx(179 / 30)
    cli(
        capsys,
        "replay",
        "--world-dir",
        world,
        "--variant",
        "half_step",
        *episode,
        "--out",
        runs / "half_step",
        "--prepare-only",
    )
    assert (
        json.loads((runs / "half_step/job-replay.json").read_text())["arguments"]["physics_hz"]
        == 500
    )
    cli(
        capsys,
        "replay",
        "--world-dir",
        world,
        "--variant",
        "mu-25",
        *episode,
        "--out",
        runs / "mu-25",
        "--prepare-only",
    )
    assert (
        json.loads((runs / "mu-25/job-replay.json").read_text())["arguments"]["world"]
        == "../../world/world_mu-25.usda"
    )
    # The audit of a trace (here: a simulation that did what the recording did).
    np.savez(runs / "nominal/trace.npz", **trace)
    np.savez(runs / "mu-25/trace.npz", **trace)
    audit = ["audit", "--world-dir", world, "--reference", tmp_path / "reference.json", *episode]
    report = cli(capsys, *audit, "--replay", runs / "nominal")
    assert report["verdict"] == "PASS" and report["passed"] == report["checks_total"] == 19
    assert (
        cli(capsys, *audit, "--replay", runs / "mu-25", "--variant", "mu-25")["verdict"] == "PASS"
    )
    matrix = cli(capsys, "audit", "--world-dir", world, "--summary", runs)
    assert (
        matrix["nominal"] == "PASS"
        and matrix["variants_passed"] == 1
        and matrix["variants_total"] == 2
    )
    assert (
        matrix["variants"]["half_step"]["verdict"] == "MISSING"
        and (runs / "robustness.json").is_file()
    )
    # The comparison: states for the renderer first; pictures once the renders exist.
    report = cli(
        capsys,
        "compare",
        "--world-dir",
        world,
        *episode,
        "--replay",
        runs / "nominal",
        "--stride",
        60,
        "--out",
        tmp_path / "video",
        "--prepare-only",
    )
    states = np.load(tmp_path / "video/states.npz")
    assert states["frames"].tolist() == [0, 60, 120] and states["pos"].shape == (3, 2, 3)
    job = json.loads(Path(report["prepared"]).read_text())
    assert (
        job["task"] == "render"
        and job["arguments"]["subframes"] == 4
        and job["arguments"]["out_dir"] == "rendered"
    )
    report = cli(
        capsys,
        "compare",
        "--world-dir",
        world,
        *episode,
        "--out",
        tmp_path / "check",
        "--prepare-only",
    )
    assert np.load(tmp_path / "check/states.npz")["frames"].tolist() == [0]
    assert json.loads(Path(report["prepared"]).read_text())["arguments"]["subframes"] == 16


def test_world_robot_audits_missing_meshes_before_preparing_isaac_job(tmp_path, capsys):
    urdf = tmp_path / "missing_mesh.urdf"
    urdf.write_text(
        '<robot name="r"><link name="root"><visual><geometry>'
        '<mesh filename="package://missing_pkg/meshes/part.dae"/>'
        "</geometry></visual></link></robot>",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as stopped:
        main(
            [
                "world",
                "robot",
                "--urdf",
                str(urdf),
                "--out",
                str(tmp_path / "out"),
                "--prepare-only",
            ]
        )
    assert stopped.value.code == 2 and "--package missing_pkg=<dir>" in capsys.readouterr().err
    assert not (tmp_path / "out/job-robot.json").exists()


def test_paired_inspection_preserves_baseline_before_preparing_job(tmp_path):
    receipt = tmp_path / "inspection.result.json"
    receipt.write_text('{"status":"FAIL"}')
    with pytest.raises(SystemExit) as error:
        main(
            [
                "world",
                "photo-inspect",
                "--manifest",
                "bundle",
                "--fit",
                "fit",
                "--annotation",
                "labels",
                "--out",
                str(tmp_path),
                "--baseline-inspection",
                str(receipt),
                "--prepare-only",
            ]
        )
    assert error.value.code == 2
    assert receipt.read_text() == '{"status":"FAIL"}'
    assert not (tmp_path / "inspection.json").exists()


def test_consumer_l1_names_the_task_for_isaac_python_without_importing_it(
    tmp_path, capsys, monkeypatch
):
    """`r2s2r world` runs outside Isaac Sim's Python, where no task config can be imported: the
    worker gets the run's task as a ``module:Class`` entry."""
    from r2s2r.collect.acceptance import runtime
    from r2s2r.tasks import registry

    def imported(*_):
        raise AssertionError("a task config was imported outside Isaac Sim's Python")

    monkeypatch.setattr(registry, "get_task", imported)
    monkeypatch.setattr(registry, "list_tasks", imported)
    monkeypatch.setattr(runtime, "gpu_compute_processes", lambda: 0)
    python = tmp_path / "python"  # in place of Isaac Sim's Python: writes a receipt, prints argv
    python.write_text(
        '#!/bin/sh\nmkdir -p "$4"; echo \'{"status": "PASS"}\' > "$4/probe.json"\necho "$@"\n'
    )
    python.chmod(0o755)
    run, source, out = tmp_path / "run", tmp_path / "source", tmp_path / "l1"
    run.mkdir()
    source.mkdir()
    (run / "plan.json").write_text(json.dumps({"task": "pick_place_basket_train"}))

    options = ("--python", python, "--source", source, "--run", run, "--out", out)
    assert cli(capsys, "consumer-l1", *options) == {"status": "PASS"}

    worker = out.with_suffix(".log").read_text().split()
    assert worker[:2] == ["-m", "r2s2r.collect.acceptance.runtime"]
    assert worker[-1] == "r2s2r.tasks.pick_place_basket.task_cfg:PickPlaceBasketTrainCfg"


@pytest.fixture
def reconstruction_brief(tmp_path):
    from PIL import Image, ImageDraw

    reference = tmp_path / "front.png"
    Image.new("RGB", (16, 24), "gold").save(reference)
    board = Image.new("RGB", (288, 192), "white")
    draw = ImageDraw.Draw(board)
    for view, (width, height) in enumerate([(48, 72), (27, 72)] * 2 + [(48, 27)] * 2):
        x, y = view % 3 * 96 + 48, view // 3 * 96 + 48
        draw.rectangle(
            (x - width // 2, y - height // 2, x + width // 2, y + height // 2), fill="gold"
        )
    board.save(tmp_path / "board.png")
    draw.rectangle((192, 96, 287, 191), fill="white")
    board.save(tmp_path / "incomplete.png")
    measurements = tmp_path / "measurements.json"
    measurements.write_text(json.dumps({"dimensions_mm": [80, 45, 120]}))

    def write(route="capture", **evidence):
        data = {
            "asset_id": "carton",
            "route": route,
            "body_type": "rigid",
            "print_layout": "none",
            "dimensions_mm": [80, 45, 120],
            "dimension_tolerance_mm": 2,
            "dimension_basis": {
                "state": "closed carton",
                "protrusions": None,
                "overall": {
                    axis: {
                        "target_mm": value,
                        "tolerance_mm": 2,
                        "source_type": "measured",
                        "source": "carton dimension record",
                    }
                    for axis, value in zip("WDH", (80, 45, 120), strict=True)
                },
            },
            "prompt": "Show the measured carton from all sides.",
            "references": [reference.name],
            "evidence": evidence or {"measurements": measurements.name},
        }
        brief = tmp_path / "brief.json"
        brief.write_text(json.dumps(data))
        return brief

    return write


@pytest.fixture
def package_faces():
    # One oblique photo shows the front label and a printed corner on the lid.
    faces = {}
    for side in ("front", "right", "back", "left", "top", "bottom"):
        faces[side] = {
            "coverage": "unseen",
            "observations": [],
            "completion": f"Continue the visible finish on the {side}.",
            "basis": "The adjacent material has a matte finish.",
            "unknown": f"The {side} artwork is unverified.",
        }
    for side, region in (("front", "label centre"), ("top", "near corner")):
        faces[side]["coverage"] = "partial"
        faces[side]["observations"] = [
            {"reference": 0, "region": region, "print_status": "printed", "details": "Gold stripe."}
        ]
    return faces


def test_reconstruction_freezes_overall_and_body_at_one_scale(
    reconstruction_brief, tmp_path, capsys
):
    brief = reconstruction_brief()
    spec = json.loads(brief.read_bytes())
    del spec["dimensions_mm"], spec["dimension_tolerance_mm"]
    basis = spec["dimension_basis"]
    basis["state"] = "closed with latch engaged"
    basis["protrusions"] = "latch extending on the right"
    basis["body"] = {axis: entry.copy() for axis, entry in basis["overall"].items()}
    del basis["body"]["W"]["target_mm"]
    basis["body"]["W"].update(range_mm=[70, 74], source_type="manufacturer", source="body drawing")
    basis["overall"]["W"] = {
        "range_mm": [76, 84],
        "source_type": "photo_estimate",
        "source": "right latch in reference 1",
        "tolerance_mm": 3,
    }
    basis["overall"]["D"].update(source_type="inferred", source="depth from matching base")
    brief.write_text(json.dumps(spec))
    job = tmp_path / "order"
    intake = cli(capsys, "reconstruct", "prepare", brief, job)
    request = cli(capsys, "reconstruct", "image-request", job)
    assert intake["dimensions_mm"] == [80, 45, 120]
    assert intake["dimension_basis"] == basis
    sheet = intake["board_template"]
    assert sheet["size_px"] == [1536, 1024]
    views = sheet["views"]
    assert views["front"]["size_px"][0] == views["bottom"]["size_px"][0]
    assert views["left"]["size_px"][0] == views["bottom"]["size_px"][1]
    assert views["back"]["size_px"][1] == views["left"]["size_px"][1]
    assert "overall W: 76 to 84 mm, tolerance 3 mm" in request["prompt"]
    assert "body W: 70 to 74 mm" in request["prompt"]
    for view in views.values():
        expected = [
            {"W": 72, "D": 45, "H": 120}[axis] * sheet["px_per_mm"] for axis in view["axes"]
        ]
        assert view["body_size_px"] == pytest.approx(expected)
        assert (
            f"body excluding projections spans {expected[0]:.1f} x {expected[1]:.1f} px"
            in request["prompt"]
        )
    assert request["prompt"].count("body excluding projections spans") == 6
    assert basis["state"] in request["prompt"] and basis["protrusions"] in request["prompt"]

    del basis["body"]
    brief.write_text(json.dumps(spec))
    with pytest.raises(SystemExit):
        cli(capsys, "reconstruct", "prepare", brief, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete" / "intake").exists()


def test_reconstruction_requires_a_rigid_unit_and_the_printed_panels(
    reconstruction_brief, package_faces, tmp_path, capsys
):
    from PIL import Image, ImageDraw

    brief = reconstruction_brief()
    spec = json.loads(brief.read_bytes())
    job = tmp_path / "order"

    def prepare(**fields):
        brief.write_text(json.dumps({**spec, **fields}))
        return cli(capsys, "reconstruct", "prepare", brief, job)

    wrap = {
        "print_layout": "wrap",
        "face_observations": package_faces,
        "artwork_policy": "source-only",
    }
    for invalid in (
        {"body_type": "flexible"},
        {"body_type": None},
        {"print_layout": None},
        {"print_layout": "wrap"},
        {**wrap, "print_face_sources": {"front": 1}},
        {**wrap, "board_layout": "six-view"},
    ):
        with pytest.raises(SystemExit):
            prepare(**invalid)
        assert not (job / "intake").exists()
        capsys.readouterr()

    sources = {"front": 0, "top": 0}
    intake = prepare(**wrap)
    assert intake["producer"]["workflow"] == "r2s2r.reconstruction/v7"
    assert intake["face_observations"] == package_faces
    assert intake["board_layout"] == "six-view-print"
    request = cli(capsys, "reconstruct", "image-request", job)
    assert intake["print_review_faces"] == []
    assert len(request["referenced_image_paths"]) == 1
    for expected in (
        "seam to seam",
        "flatten exactly the same artwork",
        "near corner",
        "Gold stripe.",
        "Continue the visible finish on the back.",
        "The adjacent material has a matte finish.",
        "The bottom artwork is unverified.",
        "Reproduce only documented artwork.",
    ):
        assert expected in request["prompt"]
    event = tmp_path / "event.json"
    event.write_text(json.dumps(request))
    board = tmp_path / "package.png"
    image = Image.new("RGB", (288, 288), "white")
    with Image.open(tmp_path / "board.png") as six_views:
        image.paste(six_views)
    image.save(board)
    incomplete = tmp_path / "incomplete-job"
    cli(capsys, "reconstruct", "prepare", brief, incomplete)
    failed = cli(capsys, "reconstruct", "register-design", incomplete, "call", event, board)
    assert ("empty_panel", "print") in {
        (d["code"], d.get("face")) for d in failed["board_check"]["defects"]
    }
    with pytest.raises(SystemExit):
        cli(capsys, "reconstruct", "approve-design", incomplete, event)
    capsys.readouterr()
    draw = ImageDraw.Draw(image)
    draw.rectangle((12, 208, 175, 270), fill="gold")
    draw.ellipse((210, 214, 265, 269), fill="gold")
    image.save(board)
    design = cli(capsys, "reconstruct", "register-design", job, "call", event, board)
    approval = {
        "asset_id": "carton",
        "decision": "approved",
        "user_message_ref": "fixture",
        "board_sha256": design["board_sha256"],
        "design_record_sha256": design["record_sha256"],
        "checks": dict.fromkeys(design["required_review_checks"], True),
    }
    front, top = [5, 201, 183, 281], [200, 200, 275, 282]
    for regions in (
        {"front": front},
        {"front": front, "top": top, "back": front},
        {"front": front, "top": front},
        {"front": front, "top": [1, 1, 38, 30]},
        {"front": front, "top": [180, 205, 198, 280]},
    ):
        event.write_text(json.dumps({**approval, "print_regions_px": regions}))
        with pytest.raises(SystemExit):
            cli(capsys, "reconstruct", "approve-design", job, event)
        capsys.readouterr()
    approval["print_regions_px"] = {"front": front, "top": top}
    approval["checks"]["print_only"] = False
    event.write_text(json.dumps(approval))
    with pytest.raises(SystemExit):
        cli(capsys, "reconstruct", "approve-design", job, event)
    capsys.readouterr()
    approval["checks"]["print_only"] = True
    approval["checks"]["whole_package_consistent"] = False
    event.write_text(json.dumps(approval))
    with pytest.raises(SystemExit):
        cli(capsys, "reconstruct", "approve-design", job, event)
    capsys.readouterr()
    approval["checks"]["whole_package_consistent"] = True
    event.write_text(json.dumps(approval))
    cli(capsys, "reconstruct", "approve-design", job, event)
    assignment = cli(capsys, "reconstruct", "modeler", job)
    assert assignment["print_face_sources"] == sources
    assert assignment["face_observations"] == package_faces
    assert assignment["print_regions_px"] == approval["print_regions_px"]
    assert assignment["print_layout"] == "wrap"
    assert assignment["approved_checks"] == approval["checks"]


def test_reconstruction_preflights_clipping_and_repeated_axes(
    reconstruction_brief, tmp_path, capsys
):
    from PIL import Image, ImageDraw

    def measure(path, job_name):
        job = tmp_path / job_name
        cli(capsys, "reconstruct", "prepare", brief, job)
        request = cli(capsys, "reconstruct", "image-request", job)
        event = tmp_path / "arguments.json"
        event.write_text(json.dumps(request))
        result = cli(capsys, "reconstruct", "register-design", job, "call", event, path)
        return result["board_check"]

    brief = reconstruction_brief()
    with Image.open(tmp_path / "board.png") as clean:
        drawing = clean.copy()
    pen = ImageDraw.Draw(drawing)
    pen.rectangle((72, 12, 73, 84), fill="gold")
    path = tmp_path / "redrawn.png"
    drawing.save(path)
    assert measure(path, "one-pixel")["status"] == "pass"
    # A pale shadow crosses three pixels into the adjacent panel; the opaque body ends inside.
    pen.rectangle((72, 60, 98, 65), fill=(230, 230, 230))
    drawing.save(path)
    shadow = measure(path, "shadow")
    assert shadow["status"] == "review"
    contact = next(d for d in shadow["defects"] if d["code"] == "panel_crop")
    assert (contact["overflow_px"], contact["confirmed_overflow_px"]) == (3, 0)
    pen.rectangle((72, 12, 106, 84), fill="gold")
    drawing.save(path)
    report = measure(path, "cross-panel")
    assert report["status"] == "repair"
    defects = {d["code"]: d for d in report["defects"]}
    assert defects["panel_crop"]["face"] == "front"
    assert defects["panel_crop"]["overflow_px"] == 11
    assert defects["panel_crop"]["confirmed_overflow_px"] == 11
    assert defects["panel_crop"]["tolerance_px"] == 2
    assert "common_scale" in defects


def test_reconstruction_reviews_inferred_print_in_views_and_flat_art(
    reconstruction_brief, package_faces, tmp_path, capsys
):
    from PIL import Image, ImageDraw

    brief = reconstruction_brief()
    spec = json.loads(brief.read_bytes())
    job = tmp_path / "job"
    package_faces["front"] = {
        "coverage": "full",
        "observations": package_faces["front"]["observations"],
    }
    for face, status in (("left", "printed"), ("right", "blank")):
        package_faces[face].update(
            coverage="partial",
            observations=[
                {
                    "reference": 0,
                    "region": "near edge",
                    "print_status": status,
                    "details": "A narrow part of the side is visible.",
                }
            ],
        )
    # Only one fully visible label and a sliver of its sides are documented.
    del package_faces["back"]
    del package_faces["bottom"]
    for face in ("left", "right"):
        package_faces[face] = {k: package_faces[face][k] for k in ("coverage", "observations")}
    spec.update(print_layout="wrap", face_observations=package_faces)

    def prepare(**changes):
        brief.write_text(json.dumps({**spec, **changes}))
        return cli(capsys, "reconstruct", "prepare", brief, job)

    design_hint = {"region": "body", "layout": "two columns", "content": "dark print"}
    for changes in (
        {"unprinted_continuations": {"right": 1}},
        {"artwork_policy": "source-only", "inferred_print": {"back": design_hint}},
        {"print_layout": "labels", "inferred_print": {"back": design_hint}},
    ):
        with pytest.raises(SystemExit):
            prepare(**changes)
        capsys.readouterr()
        assert not (job / "intake").exists()

    intake = prepare(unprinted_continuations={"right": 0})
    assert intake["print_face_sources"] == {"front": 0, "left": 0, "top": 0}
    assert intake["face_observations"]["back"] == {"coverage": "unseen", "observations": []}
    assert intake["print_review_faces"] == ["back", "left"]
    request = cli(capsys, "reconstruct", "image-request", job)
    assert "Design a single print" in request["prompt"]
    assert "right: continue the unprinted surface supported by reference 1" in request["prompt"]
    event = tmp_path / "review.json"
    image = Image.new("RGB", (288, 288), "white")
    with Image.open(tmp_path / "board.png") as views:
        image.paste(views)
    pen = ImageDraw.Draw(image)
    observed = {"front": [4, 201, 32, 230], "left": [38, 201, 66, 230], "top": [72, 201, 100, 230]}
    proposed = {
        "left": {"view": [35, 120, 59, 144], "flat": [110, 200, 134, 224]},
        "back": {"view": [212, 30, 236, 54], "flat": [150, 200, 174, 224]},
    }
    for box in [*observed.values(), *(b for pair in proposed.values() for b in pair.values())]:
        x, y = box[:2]
        pen.ellipse((x + 5, y + 5, x + 16, y + 16), fill="navy")
    # A white-to-cream gradient and a single horizontal stripe in the flat wrap.
    for y in range(200, 240):
        c = 200 + (y - 200) // 2
        pen.line((192, y, 228, y), fill=(c, c, c) if y < 224 else "gold")
    board = tmp_path / "design.png"
    image.save(board)
    event.write_text(json.dumps(request))
    design = cli(capsys, "reconstruct", "register-design", job, "call", event, board)
    approval = {
        "asset_id": "carton",
        "decision": "approved",
        "user_message_ref": "fixture",
        "board_sha256": design["board_sha256"],
        "design_record_sha256": design["record_sha256"],
        "checks": dict.fromkeys(design["required_review_checks"], True),
        "print_regions_px": observed,
    }
    assert "inferred_print_matches_views_and_flat" in approval["checks"]
    for regions in (
        {},
        {**proposed, "back": {"flat": proposed["back"]["flat"]}},
        {**proposed, "back": {**proposed["back"], "flat": [192, 200, 228, 240]}},
        {**proposed, "back": {**proposed["back"], "view": proposed["left"]["view"]}},
        {**proposed, "back": {**proposed["back"], "flat": observed["front"]}},
    ):
        event.write_text(json.dumps({**approval, "inferred_print_regions_px": regions}))
        with pytest.raises(SystemExit):
            cli(capsys, "reconstruct", "approve-design", job, event)
        capsys.readouterr()
    event.write_text(json.dumps({**approval, "inferred_print_regions_px": proposed}))
    cli(capsys, "reconstruct", "approve-design", job, event)
    assignment = cli(capsys, "reconstruct", "modeler", job)
    assert assignment["inferred_print_regions_px"] == proposed
    assert assignment["inferred_print"] == {}
    assert assignment["print_review_faces"] == ["back", "left"]
    assert assignment["artwork_policy"] == "plausible"


@pytest.mark.parametrize(
    ("layout", "policy", "review_faces"),
    [
        ("wrap", "plausible", ["right", "back", "left"]),
        ("carton-net", "plausible", ["right", "back", "left"]),
        ("labels", "plausible", []),
        ("wrap", "source-only", []),
    ],
)
def test_reconstruction_prepares_print_from_one_view(
    layout, policy, review_faces, reconstruction_brief, package_faces, tmp_path, capsys
):
    brief = reconstruction_brief()
    spec = json.loads(brief.read_bytes())
    front = {"coverage": "full", "observations": package_faces["front"]["observations"]}
    del spec["prompt"]  # The photos and measurements suffice without custom design notes.
    spec.update(print_layout=layout, face_observations={"front": front})
    if policy == "source-only":
        spec["artwork_policy"] = policy
    brief.write_text(json.dumps(spec))
    job = tmp_path / "item"
    intake = cli(capsys, "reconstruct", "prepare", brief, job)
    assert intake["print_face_sources"] == {"front": 0}
    assert intake["print_review_faces"] == review_faces
    assert intake["inferred_print"] == {}
    request = cli(capsys, "reconstruct", "image-request", job)
    assert request["prompt"] == intake["prompt"]
    assert intake["producer"]["image_template"] == 2
    assert len(request["referenced_image_paths"]) == 1
    for face in ("right", "back", "left", "top", "bottom"):
        assert intake["face_observations"][face] == {"coverage": "unseen", "observations": []}
    assert "Gold stripe." in request["prompt"]
    assert "windows and closures" in request["prompt"]
    assert "flatten exactly the same artwork" in request["prompt"]
    for constraint in (
        "Exactly six object depictions",
        "3-column by 2-row equal-cell grid",
        "one complete orthographic object per cell",
        "No perspective inset, seventh object",
        "full-width third row",
        "a photographed location, in that same location",
        "Do not add digits, values, claims, certification symbols or barcode/QR-like patterns",
    ):
        assert constraint in request["prompt"]
    assert ("descriptive generic headings" in request["prompt"]) == (policy == "plausible")
    assert cli(capsys, "reconstruct", "prepare", brief, job) == intake


def test_reconstruction_replays_unmarked_v6_image_template(
    reconstruction_brief, package_faces, tmp_path, capsys, monkeypatch
):
    import hashlib

    from r2s2r.real2sim.assembly import design_sheet
    from r2s2r.real2sim.assembly import reconstruction_order as order

    brief = reconstruction_brief()
    spec = json.loads(brief.read_bytes())
    del spec["prompt"]
    del spec["dimension_basis"]
    spec.update(
        print_layout="wrap",
        face_observations={
            "front": {"coverage": "full", "observations": package_faces["front"]["observations"]}
        },
    )
    brief.write_text(json.dumps(spec))
    job = tmp_path / "original"
    with monkeypatch.context() as previous_release:
        previous_release.setattr(order, "WORKFLOW", order.PACKAGE_WORKFLOW)
        cli(capsys, "reconstruct", "prepare", brief, job)
    path = job / "intake" / "record.json"
    record = order.document(path)
    del record["producer"]["image_template"], record["content_sha256"]
    record["prompt"] = design_sheet.package_prompt(
        "", record["dimensions_mm"], record, image_template=1
    )
    # Request exported by the first v6 release for this one-photo brief.
    assert hashlib.sha256(record["prompt"].encode()).hexdigest() == (
        "46509684230d42746d7f89534f9ba1ba046b889596619aeabdbbeca68680ae52"
    )
    record["content_sha256"] = order.content_digest(record)
    order.write(path, record)
    frozen = path.read_bytes()
    cli(capsys, "reconstruct", "prepare", brief, job)
    assert path.read_bytes() == frozen
    assert cli(capsys, "reconstruct", "image-request", job)["prompt"] == record["prompt"]


def test_reconstruction_replays_frozen_v4_print(
    reconstruction_brief, package_faces, tmp_path, capsys, monkeypatch
):
    import hashlib

    from PIL import Image

    from r2s2r.real2sim.assembly import reconstruction_order as order

    brief = reconstruction_brief()
    spec = json.loads(brief.read_bytes())
    del spec["dimension_basis"]
    spec.update(
        print_layout="labels",
        face_observations=package_faces,
        inferred_print={
            "front": {"region": "outer band", "layout": "grouped columns", "content": "ink strokes"}
        },
    )
    brief.write_text(json.dumps(spec))
    job = tmp_path / "old"
    with monkeypatch.context() as previous_release:
        previous_release.setattr(order, "WORKFLOW", order.INFERRED_PRINT_WORKFLOW)
        intake = cli(capsys, "reconstruct", "prepare", brief, job)
    assert cli(capsys, "reconstruct", "prepare", brief, job) == intake
    request = cli(capsys, "reconstruct", "image-request", job)
    # Digest of this exact request as exported by the v4 release.
    assert hashlib.sha256(request["prompt"].encode()).hexdigest() == (
        "c2d175598ce069a5776d96381e5a33f88d05c03a74b910062dcc9b23e5813620"
    )
    board = tmp_path / "printed.png"
    with Image.open(tmp_path / "board.png") as views:
        sheet = Image.new("RGB", (288, 288), "white")
        sheet.paste(views)
        sheet.paste(views.crop((0, 0, 288, 96)), (0, 192))
        sheet.save(board)
    actual = tmp_path / "call.json"
    actual.write_text(json.dumps(request))
    design = cli(capsys, "reconstruct", "register-design", job, "v4-call", actual, board)
    assert "inferred_print_matches_views_and_flat" in design["required_review_checks"]
    assert "whole_package_consistent" not in design["required_review_checks"]


def test_reconstruction_updates_face_coverage_in_a_new_revision(
    reconstruction_brief, package_faces, tmp_path, capsys
):
    from PIL import Image

    brief = reconstruction_brief()
    spec = json.loads(brief.read_bytes())
    front = package_faces["front"]["observations"][0]
    front.update(details="Gold stripe above unreadable fine print.")
    back = {
        "region": "rear band",
        "layout": "Two indigo columns.",
        "content": "Seed illustrations.",
    }
    spec.update(
        print_layout="wrap",
        face_observations={
            "front": {"coverage": "full", "observations": [front]},
            "back": package_faces["back"],
        },
        inferred_print={
            "back": back,
            "left": {"region": "side strip", "layout": "One column.", "content": "Leaf motif."},
        },
    )
    brief.write_text(json.dumps(spec))
    old, new = tmp_path / "original", tmp_path / "revision"
    initial = cli(capsys, "reconstruct", "prepare", brief, old)
    original = cli(capsys, "reconstruct", "image-request", old)
    original_record = (old / "intake/record.json").read_bytes()
    assert initial["print_face_sources"] == {"front": 0}
    assert len(original["referenced_image_paths"]) == 1
    assert "label centre (printed): Gold stripe above unreadable fine print." in original["prompt"]
    for field in ("completion", "basis", "unknown"):
        assert package_faces["back"][field] in original["prompt"]
    assert (
        f"back print in {back['region']}: {back['layout']} {back['content']}" in original["prompt"]
    )

    Image.new("RGB", (16, 24), "blue").save(tmp_path / "back.png")
    spec["references"].append("back.png")
    spec["face_observations"]["back"] = {
        "coverage": "full",
        "observations": [
            {
                "reference": 1,
                "region": back["region"],
                "print_status": "printed",
                "details": "Blue grid.",
            }
        ],
    }
    del spec["inferred_print"]["back"]
    brief.write_text(json.dumps(spec))
    intake = cli(capsys, "reconstruct", "prepare", brief, new)
    request = cli(capsys, "reconstruct", "image-request", new)
    assert intake["print_face_sources"] == {"front": 0, "back": 1}
    assert [sha256_file(Path(p)) for p in request["referenced_image_paths"]] == [
        sha256_file(tmp_path / name) for name in spec["references"]
    ]
    assert "reference 2, rear band (printed): Blue grid." in request["prompt"]
    assert front["details"] in request["prompt"]
    assert "Leaf motif." in request["prompt"]
    for obsolete in (back["layout"], back["content"], package_faces["back"]["completion"]):
        assert obsolete not in request["prompt"]
    with pytest.raises(SystemExit):
        cli(capsys, "reconstruct", "prepare", brief, old)
    capsys.readouterr()
    assert cli(capsys, "reconstruct", "image-request", old) == original
    assert (old / "intake/record.json").read_bytes() == original_record


def test_reconstruction_exports_all_documented_faces(
    reconstruction_brief, package_faces, tmp_path, capsys
):
    from PIL import Image

    brief = reconstruction_brief()
    spec = json.loads(brief.read_bytes())
    spec.update(print_layout="carton-net", face_observations=package_faces)
    # Six face photos plus an oblique image that documents another part of the front.
    for i, side in enumerate(package_faces, start=1):
        name = f"face-{side}.png"
        Image.new("RGB", (16, 24), (i * 30, 40, 50)).save(tmp_path / name)
        spec["references"].append(name)
        observation = {
            "reference": i,
            "region": f"{side} panel",
            "print_status": "blank" if side == "bottom" else "printed",
            "details": f"Photographed {side} finish.",
        }
        package_faces[side] = {"coverage": "full", "observations": [observation]}
    package_faces["front"]["observations"].append(
        {"reference": 0, "region": "corner", "print_status": "printed", "details": "Gold stripe."}
    )
    brief.write_text(json.dumps(spec))
    job = tmp_path / "complete"
    intake = cli(capsys, "reconstruct", "prepare", brief, job)
    request = cli(capsys, "reconstruct", "image-request", job)
    assert intake["print_face_sources"] == {"front": 1, "right": 2, "back": 3, "left": 4, "top": 5}
    assert intake["print_review_faces"] == []
    assert [sha256_file(Path(p)) for p in request["referenced_image_paths"]] == [
        sha256_file(tmp_path / name) for name in spec["references"]
    ]
    for index, side in enumerate(package_faces, start=2):
        status = "blank" if side == "bottom" else "printed"
        assert (
            f"reference {index}, {side} panel ({status}): Photographed {side} finish."
            in request["prompt"]
        )
    assert "Gold stripe." in request["prompt"]


def test_reconstruction_rejects_inconsistent_face_evidence(
    reconstruction_brief, package_faces, tmp_path, capsys
):
    brief = reconstruction_brief()
    spec = json.loads(brief.read_bytes())
    job = tmp_path / "order"
    front = package_faces["front"]
    observed = front["observations"][0]
    for invalid in (
        {**package_faces, "sideways": front},
        {**package_faces, "front": {**front, "coverage": "unseen"}},
        {**package_faces, "front": {**front, "coverage": "full"}},
        {**package_faces, "front": {**front, "basis": ""}},
        {**package_faces, "front": {**front, "observations": [{**observed, "reference": 1}]}},
        {**package_faces, "front": {**front, "observations": [{**observed, "region": ""}]}},
    ):
        brief.write_text(
            json.dumps({**spec, "print_layout": "labels", "face_observations": invalid})
        )
        with pytest.raises(SystemExit) as rejected:
            cli(capsys, "reconstruct", "prepare", brief, job)
        assert rejected.value.code == 2
        assert not (job / "intake").exists()
        capsys.readouterr()


def test_reconstruction_keeps_observations_for_unprinted_packaging(
    reconstruction_brief, package_faces, tmp_path, capsys
):
    brief = reconstruction_brief()
    spec = json.loads(brief.read_bytes())
    package_faces["front"]["observations"][0].update(print_status="blank", details="Bare glass.")
    package_faces["top"]["observations"][0].update(
        print_status="unknown", details="The glare obscures this corner."
    )
    brief.write_text(json.dumps({**spec, "face_observations": package_faces}))
    job = tmp_path / "unprinted"
    intake = cli(capsys, "reconstruct", "prepare", brief, job)
    assert intake["board_layout"] == "six-view" and intake["print_face_sources"] == {}
    request = cli(capsys, "reconstruct", "image-request", job)
    assert "Bare glass." in request["prompt"]
    assert "The glare obscures this corner." in request["prompt"]


@pytest.mark.parametrize(
    ("route", "evidence"),
    [
        ("web", {"dimensions": "measurements.json", "page": "catalog.html"}),
        (
            "ply",
            {"dimensions": "measurements.json", "selection": "selection.json", "scan": "scan.ply"},
        ),
        ("capture", {"measurements": "measurements.json"}),
        (
            "repair",
            {"dimensions": "measurements.json", "prior": "prior.json", "feedback": "review.txt"},
        ),
    ],
)
def test_reconstruction_freezes_each_input_route(
    route, evidence, reconstruction_brief, tmp_path, capsys
):
    for name, contents in {
        "catalog.html": "<p>Carton 80 x 45 x 120 mm</p>",
        "selection.json": '{"indices": [0]}',
        "scan.ply": "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n",
        "prior.json": '{"asset_id":"carton","revision":1}',
        "review.txt": "Repair the carton seam.",
    }.items():
        (tmp_path / name).write_text(contents)
    brief = reconstruction_brief(route, **evidence)
    job = tmp_path / "order"
    intake = cli(capsys, "reconstruct", "prepare", brief, job)
    assert b"\r" not in (job / "intake" / "record.json").read_bytes()
    assert intake["route"] == route and set(intake["evidence"]) == set(evidence)
    assert cli(capsys, "reconstruct", "prepare", brief, job) == intake
    (tmp_path / "front.png").unlink()
    request = cli(capsys, "reconstruct", "image-request", job)
    frozen_reference = Path(request["referenced_image_paths"][0])
    assert sha256_file(frozen_reference) in intake["files"].values()
    frozen_reference.write_bytes(b"changed")
    with pytest.raises(SystemExit) as stopped:
        main(["world", "reconstruct", "image-request", str(job)])
    assert stopped.value.code == 2


def test_reconstruction_binds_modeling_to_approved_design(reconstruction_brief, tmp_path, capsys):
    def run(*args):
        return cli(capsys, "reconstruct", *args)

    def rejected(*args):
        with pytest.raises(SystemExit) as stopped:
            main(["world", "reconstruct", *map(str, args)])
        assert stopped.value.code == 2
        capsys.readouterr()

    job = tmp_path / "order"
    event = tmp_path / "event.json"
    run("prepare", reconstruction_brief(), job)
    request = run("image-request", job)
    event.write_text(json.dumps({**request, "prompt": "Different product"}))
    rejected("register-design", job, "call-1", event, tmp_path / "front.png")
    event.write_text(json.dumps(request))
    incomplete = tmp_path / "missing-bottom"
    run("prepare", reconstruction_brief(), incomplete)
    failed = run("register-design", incomplete, "call-1", event, tmp_path / "incomplete.png")
    assert failed["board_check"]["status"] == "repair"
    rejected("approve-design", incomplete, event)
    design = run("register-design", job, "call-1", event, tmp_path / "board.png")
    rejected("modeler", job)
    approval = {
        "asset_id": "carton",
        "decision": "approved",
        "user_message_ref": "review-001",
        "board_sha256": design["board_sha256"],
        "design_record_sha256": design["record_sha256"],
    }
    event.write_text(json.dumps(approval))
    rejected("approve-design", job, event)
    approval["checks"] = {"same_unit": True, "face_order": True, "scale_and_appearance": True}
    event.write_text(json.dumps({**approval, "asset_id": "different-item"}))
    rejected("approve-design", job, event)
    event.write_text(json.dumps(approval))
    run("approve-design", job, event)
    binding = run("modeler", job)["binding"]
    started = {
        "schema": "asset.modeling-receipt/v1",
        "event": "modeling.started",
        "binding": binding,
        "worker_id": "modeler-1",
        "run_id": "job-12",
        "event_id": "start-1",
    }
    event.write_text(json.dumps({**started, "binding": {**binding, "board_sha256": "0" * 64}}))
    rejected("modeler", job, "--receipt", event)
    event.write_text(json.dumps(started))
    assert run("modeler", job, "--receipt", event) == run("modeler", job, "--receipt", event)
    event.write_text(json.dumps({**started, "run_id": "job-13"}))
    rejected("modeler", job, "--receipt", event)
    assert run("preflight", job)["dimensions_mm"] == [80, 45, 120]


def test_reconstruction_measurement_is_bound_to_the_selected_scan(
    reconstruction_brief, tmp_path, capsys
):
    scan = tmp_path / "scan.ply"
    scan.write_text(
        "ply\nformat ascii 1.0\nelement vertex 5\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
        "0 0 0\n8 0 0\n0 4.5 0\n0 0 12\n99 99 99\n"
    )
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "scan_sha256": sha256_file(scan),
                "mm_per_unit": 10,
                "tolerance_mm": 2,
                "axes": np.eye(3).tolist(),
                "vertex_indices": [0, 1, 2, 3],
            }
        )
    )
    result = cli(capsys, "reconstruct", "measure", "ply", scan, selection)
    assert result["dimensions_mm"] == [80, 45, 120] and result["selected_vertices"] == 4
    brief = reconstruction_brief(
        "ply", scan=scan.name, selection=selection.name, dimensions="measurements.json"
    )
    (tmp_path / "measurements.json").write_text(json.dumps(result))
    measured = cli(capsys, "reconstruct", "prepare", brief, tmp_path / "order")
    assert measured["dimensions_mm"] == result["dimensions_mm"]
    order = json.loads(brief.read_bytes())
    order["dimensions_mm"][0] += 20
    brief.write_text(json.dumps(order))
    with pytest.raises(SystemExit) as mismatch:
        main(["world", "reconstruct", "prepare", str(brief), str(tmp_path / "other")])
    assert mismatch.value.code == 2
    capsys.readouterr()
    scan.write_text(scan.read_text().replace("8 0 0", "9 0 0"))
    with pytest.raises(SystemExit) as stopped:
        main(["world", "reconstruct", "measure", "ply", str(scan), str(selection)])
    assert stopped.value.code == 2 and "different PLY" in capsys.readouterr().err


def test_reconstruction_measures_a_known_span_above_the_board(tmp_path, capsys):
    from PIL import Image

    # Parallel camera at 1000 mm, 500 px focal length. The 36 px span lies
    # 100 mm in front of the reference plane, so its physical length is 64.8 mm.
    photo = tmp_path / "front.png"
    Image.new("RGB", (640, 480)).save(photo)
    plan = {
        "tolerance_mm": 1,
        "views": {
            "front": {
                "photo": photo.name,
                "focal_px": 500,
                "board_size_mm": [180, 252],
                "board_corners_px": [[275, 177], [365, 177], [365, 303], [275, 303]],
            }
        },
        "axes": {
            "W": {
                "basis": "scaled_photo",
                "view": "front",
                "above_board_mm": 100,
                "endpoints_px": [[302, 240], [338, 240]],
            },
            "D": {"basis": "inferred", "from_axis": "W", "reason": "square cross section"},
            "H": {"basis": "direct_measurement", "mm": 120, "source": "caliper"},
        },
    }
    path = tmp_path / "measure.json"
    path.write_text(json.dumps(plan))
    result = cli(capsys, "reconstruct", "measure", "capture", path)
    assert result["dimensions_mm"] == pytest.approx([64.8, 64.8, 120], abs=0.001)
    assert result["views"]["front"]["photo_sha256"] == sha256_file(photo)
    assert result["views"]["front"]["reprojection_rms_px"] < 0.001


def test_reconstruction_station_keeps_the_selected_interpreter_symlink(
    tmp_path, monkeypatch, capsys
):
    import sys

    from r2s2r.real2sim.qc import isaac_process

    launcher = tmp_path / "env" / "bin" / "python"
    launcher.parent.mkdir(parents=True)
    try:
        launcher.symlink_to(sys.executable)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Creating interpreter symlinks requires permission on Windows")
        raise

    def run(job, python, **options):
        assert python == launcher
        receipt = {"status": "PASS"}
        isaac_process.result_path(job).write_text(json.dumps(receipt))
        return {"result": receipt}

    monkeypatch.setattr(isaac_process, "run", run)
    scene = tmp_path / "scene.json"
    scene.write_text("{}")
    options = ["--scene", scene, "--assets", tmp_path, "--isaac-python", launcher]
    cli(capsys, "reconstruct", "station", "impact", *options, "--out", tmp_path / "station")


def test_engineering_checks_the_composed_collider_budget_before_dispatch(
    tmp_path, capsys, monkeypatch
):
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics

    from r2s2r.real2sim.assembly import reconstruction

    base = tmp_path / "base.usda"
    stage = Usd.Stage.CreateNew(str(base))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Product").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    mount = "/Product/Visual"
    UsdGeom.Xform.Define(stage, mount)
    # A point instancer on the replaced visual branch does not survive composition.
    display = UsdGeom.PointInstancer.Define(stage, mount + "/Display")
    display.CreatePrototypesRel().AddTarget("/Product/Shape0")
    for i in range(21):
        shape = UsdGeom.Cube.Define(stage, f"/Product/Shape{i}").GetPrim()
        UsdGeom.Imageable(shape).CreatePurposeAttr(UsdGeom.Tokens.guide)
        collision = UsdPhysics.CollisionAPI.Apply(shape)
    collision.CreateCollisionEnabledAttr(False)
    stage.GetRootLayer().Save()
    digest = sha256_file(base)
    with Usd.StageCacheContext(Usd.StageCache()):
        source = Usd.Stage.Open(str(base))
        assert cli(capsys, "reconstruct", "check-colliders", base, mount) == {
            "count": 20,
            "limit": 20,
        }
        assert source.GetPrimAtPath(mount).IsActive()
    assert sha256_file(base) == digest

    UsdPhysics.SetStageKilogramsPerUnit(stage, 0.001)
    stage.GetRootLayer().Save()
    with pytest.raises(SystemExit):
        main(["world", "reconstruct", "check-colliders", str(base), mount])
    assert "kilogramsPerUnit=1" in capsys.readouterr().err
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    collision.GetCollisionEnabledAttr().Set(True)
    stage.GetRootLayer().Save()
    monkeypatch.setattr(reconstruction, "material_record", lambda job: {})
    for action in (
        ["check-colliders", str(base), mount],
        [
            "engineer",
            str(tmp_path),
            str(base),
            mount,
            "--out",
            str(tmp_path / "out"),
            "--isaac-python",
            str(tmp_path / "unused"),
        ],
    ):
        with pytest.raises(SystemExit) as stopped:
            main(["world", "reconstruct", *action])
        assert stopped.value.code == 2
        assert (
            "Expected 1 to 20 enabled shapes for one product; found 21" in capsys.readouterr().err
        )
    assert not (tmp_path / "out").exists()
