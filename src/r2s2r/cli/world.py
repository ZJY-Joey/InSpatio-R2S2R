"""`r2s2r world robot|object|station|register|compose|replay|audit|compare|export|run`: build the
world of a recorded episode, check it against the recording, and export split collect assets.

- ``robot``: a robot description (URDF), unchanged, into USD with Isaac Sim's importer.
- ``object``: one object asset: a built-in box, or the record of an external single-object USD.
- ``station``: the station layer from a station calibration (``calibration.json`` of
  ``r2s2r piper solve``; ``--legacy-rig`` for recordings older than that), the robot USDs and
  the station's simulation config.
- ``register``: where every object stands at the start of each episode, and the real final
  state, from RGB only. Reads files only.
- ``compose``: the episode's world, with ``--variants`` also its robustness variants.
- ``replay``: the recorded commands in the world's physics; writes a trace.
- ``audit``: the trace against the real final state, with thresholds from the task file; with
  ``--summary`` the robustness matrix. Reads files only.
- ``compare``: real and rendered views side by side: the single-frame check without
  ``--replay``, the whole-episode video with it.
- ``run``: run a job that ``--prepare-only`` left behind, on the machine that has Isaac Sim.

Steps that need Isaac Sim (``robot``, ``object``, ``station``, ``compose``, ``replay`` and the
rendering half of ``compare``) start it headless through ``--isaac-python`` (or the environment
variable ``R2S2R_ISAAC_PYTHON``), with timeouts, one retry, and a refusal to start while another
process computes on the GPU.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def _isaac_options(parser) -> None:
    parser.add_argument("--isaac-python", type=Path, help="Isaac Sim's Python (python.sh)")
    parser.add_argument("--start-timeout", type=float, default=180.0, help="seconds until it is up")
    parser.add_argument("--timeout", type=float, default=900.0, help="seconds for the whole job")
    parser.add_argument(
        "--allow-busy-gpu", action="store_true", help="start next to other GPU jobs"
    )
    parser.add_argument("--prepare-only", action="store_true", help="write the job, do not run it")


def _episode_options(parser, several: bool = False) -> None:
    parser.add_argument("--dataset", type=Path, required=True, help="LeRobot v2.1 dataset root")
    if several:
        parser.add_argument("--episodes", type=int, nargs="+", required=True)
    else:
        parser.add_argument("--episode", type=int, required=True)
    parser.add_argument(
        "--native-streams",
        help="folder with alignment.json and vectors.npz ('{episode}' is filled in): read "
        "commands and feedback from the native streams instead of the dataset's rows",
    )


def add_parser(commands) -> None:
    from r2s2r.cli import reconstruction

    parser = commands.add_parser("world", help="build and check the world of a recorded episode")
    sub = parser.add_subparsers(dest="world_command", required=True)
    reconstruction.add_parser(sub)

    preview = sub.add_parser(
        "ur-snapshot", help="check a static single-arm UR handoff and build provisional USD views"
    )
    for key in ("handoff", "urdf", "handeye", "layout", "out"):
        preview.add_argument(f"--{key}", type=Path, required=True)
    _isaac_options(preview)
    preview.set_defaults(handler=_ur_snapshot)

    phone = sub.add_parser(
        "photo-fit", help="fit a station and products from annotated photographs"
    )
    for key in ("annotation", "calibration", "simulation", "out"):
        phone.add_argument(f"--{key}", type=Path, required=True)
    phone.add_argument(
        "--aperture-annotation",
        type=Path,
        help="fit observed bin handles from registered photo-inspect contours",
    )
    phone.set_defaults(handler=_photo_fit)

    deliver = sub.add_parser(
        "photo-export", help="export the calibrated station with fitted products"
    )
    for key in ("fit", "calibration", "urdf", "robot-usd", "out"):
        deliver.add_argument(f"--{key}", type=Path, required=True)
    deliver.add_argument("--constructor-alias", action="append", default=[], metavar="ALIAS=ASSET")
    _isaac_options(deliver)
    deliver.set_defaults(handler=_photo_export)

    consumer = sub.add_parser(
        "consumer-source", help="extract only the pinned consumer Python tree"
    )
    consumer.add_argument("--checkout", type=Path, required=True)
    consumer.add_argument("--commit", required=True)
    consumer.add_argument("--out", type=Path, required=True)
    consumer.set_defaults(handler=_consumer_source)
    bind = sub.add_parser("bind-consumer", help="bind only digest-verified delivery files")
    for key in ("source", "receipt", "manifest"):
        bind.add_argument(f"--{key}", type=Path, required=True)
    bind.add_argument("--sku", required=True)
    bind.set_defaults(handler=_bind_consumer)

    live = sub.add_parser(
        "consumer-l1", help="check sampling motion, contact, live camera mounts and RGB"
    )
    for key in ("python", "source", "run", "out"):
        live.add_argument(f"--{key}", type=Path, required=True)
    live.set_defaults(handler=_consumer_l1)

    readback = sub.add_parser(
        "episode-readback", help="decode one final dataset and check each raw column"
    )
    for key in ("dataset", "physics", "out"):
        readback.add_argument(f"--{key}", type=Path, required=True)
    readback.set_defaults(handler=_episode_readback)

    support = sub.add_parser("container-support", help="review post-release geometry and support")
    for key in ("evidence", "physics", "out"):
        support.add_argument(f"--{key}", type=Path, required=True)
    support.add_argument(
        "--table-collider", required=True, help="external table collider prim path"
    )
    support.set_defaults(handler=_container_support)

    motion = sub.add_parser("asset-motion", help="probe free products at fixed grip sites")
    for key in ("layout", "out"):
        motion.add_argument(f"--{key}", type=Path, required=True)
    motion.add_argument("--fixture", type=Path, help="optional digest-pinned v3 reference fixture")
    motion.set_defaults(handler=_asset_motion)

    product = sub.add_parser(
        "product-harness", help="build and review a frozen tabletop product order"
    )
    for key in ("order", "out"):
        product.add_argument(f"--{key}", type=Path, required=True)
    product.add_argument("--isaac-python", help="native Isaac Python launcher")
    product.add_argument(
        "--reference-fixture", type=Path, help="also replay the original v3 motion protocol"
    )
    product.set_defaults(handler=_product_harness)

    inspect = sub.add_parser(
        "photo-inspect", help="render annotated phone views and log free settling"
    )
    for key in ("manifest", "fit", "annotation", "out"):
        inspect.add_argument(f"--{key}", type=Path, required=True)
    inspect.add_argument(
        "--baseline-inspection",
        type=Path,
        help="require robust aperture improvement against a paired native receipt",
    )
    inspect.add_argument(
        "--native-photos", action="store_true", help="render phone views at original resolution"
    )
    _isaac_options(inspect)
    inspect.set_defaults(handler=_photo_inspect)

    for cmd, key, task in (
        ("photo-atlas", "spec", "photo_atlas"),
        ("asset-surface", "usd", "contact_surface"),
        ("photo-assets", "fit", "photo_assets"),
        ("inspect-bundle", "manifest", "bundle_inspection"),
    ):
        operation = sub.add_parser(cmd)
        operation.add_argument(f"--{key}", type=Path, required=True)
        if task == "contact_surface":
            operation.add_argument(
                "--heldout", type=Path, help="registered photo and foreground mask"
            )
        operation.add_argument("--out", type=Path, required=True, help="job and evidence directory")
        _isaac_options(operation)
        operation.set_defaults(handler=_file_job, file_argument=key, job_task=task)

    robot = sub.add_parser("robot", help="import a robot description into USD (Isaac Sim)")
    robot.add_argument("--urdf", type=Path, required=True)
    robot.add_argument("--package", action="append", default=[], metavar="NAME=DIR")
    robot.add_argument("--out", type=Path, required=True)
    _isaac_options(robot)
    robot.set_defaults(handler=_robot)

    item = sub.add_parser("object", help="make or register one object asset")
    kind = item.add_mutually_exclusive_group(required=True)
    kind.add_argument("--box", type=float, nargs=3, metavar=("X", "Y", "Z"), help="size in metres")
    kind.add_argument("--usd", type=Path, help="an external single-object USD (not changed)")
    item.add_argument("--name", required=True)
    item.add_argument("--colour", type=float, nargs=3, default=[0.5, 0.5, 0.5], help="linear RGB")
    item.add_argument("--mass", type=float, help="kg")
    item.add_argument("--friction", type=float, nargs=2, metavar=("STATIC", "DYNAMIC"))
    item.add_argument("--restitution", type=float, default=0.0)
    item.add_argument("--source", default="prior", help="where mass and friction come from")
    item.add_argument("--yaw-symmetry", type=float, default=360.0, help="degrees (external USD)")
    item.add_argument("--role", choices=("object", "container"), default="object")
    item.add_argument("--label-zh", help="Chinese display label for downstream tasks")
    item.add_argument("--label-en", help="English display label for downstream tasks")
    item.add_argument(
        "--collider-mode",
        choices=("convexHull", "convexDecomposition"),
        default="convexHull",
        help="fallback mesh collider approximation when an external USD authors none",
    )
    item.add_argument(
        "--inner-half-extent",
        type=float,
        nargs=2,
        metavar=("HX", "HY"),
        help="container cavity half-extents in metres",
    )
    item.add_argument("--rim-height", type=float, help="container rim height above origin (m)")
    item.add_argument(
        "--floor-top", type=float, help="container inner floor height above origin (m)"
    )
    item.add_argument("--out", type=Path, required=True, help="the asset folder")
    _isaac_options(item)
    item.set_defaults(handler=_object)

    station = sub.add_parser("station", help="the station layer from a station calibration")
    rig = station.add_mutually_exclusive_group(required=True)
    rig.add_argument("--calibration", type=Path, help="calibration.json of `r2s2r piper solve`")
    rig.add_argument("--legacy-rig", type=Path, help="an older rig file (not the default path)")
    station.add_argument("--urdf", nargs="+", required=True, metavar="[ARM=]PATH")
    station.add_argument("--robot-usd", nargs="+", required=True, metavar="[ARM=]PATH")
    station.add_argument("--simulation", type=Path, required=True)
    station.add_argument(
        "--table-image", type=Path, help="the empty table seen by the fixed camera"
    )
    station.add_argument("--out", type=Path, required=True)
    _isaac_options(station)
    station.set_defaults(handler=_station)

    register = sub.add_parser("register", help="start poses and real final state from RGB")
    register.add_argument("--station", type=Path, required=True)
    register.add_argument("--task", type=Path, required=True)
    _episode_options(register, several=True)
    register.add_argument("--out", type=Path, required=True)
    register.set_defaults(handler=_register)

    compose = sub.add_parser("compose", help="the episode's world (and its variants)")
    compose.add_argument("--station", type=Path, required=True)
    compose.add_argument("--task", type=Path, required=True)
    compose.add_argument("--poses", type=Path, required=True)
    compose.add_argument("--variants", action="store_true")
    compose.add_argument("--out", type=Path, required=True)
    _isaac_options(compose)
    compose.set_defaults(handler=_compose)

    replay = sub.add_parser("replay", help="replay the recorded commands (Isaac Sim)")
    replay.add_argument("--world-dir", type=Path, required=True)
    replay.add_argument("--variant", help="one of the world's robustness variants")
    _episode_options(replay)
    replay.add_argument("--out", type=Path, required=True)
    _isaac_options(replay)
    replay.set_defaults(handler=_replay)

    audit = sub.add_parser("audit", help="audit a replay against the real final state")
    audit.add_argument("--world-dir", type=Path, required=True)
    what = audit.add_mutually_exclusive_group(required=True)
    what.add_argument("--replay", type=Path, help="a replay folder; audit.json is written into it")
    what.add_argument("--summary", type=Path, help="folder of replays: nominal/ and <variant>/")
    audit.add_argument("--variant")
    audit.add_argument("--reference", type=Path, help="reference.json of `world register`")
    audit.add_argument("--dataset", type=Path)
    audit.add_argument("--episode", type=int)
    audit.add_argument("--native-streams")
    audit.set_defaults(handler=_audit)

    compare = sub.add_parser("compare", help="real and rendered views side by side")
    compare.add_argument("--world-dir", type=Path, required=True)
    compare.add_argument(
        "--replay", type=Path, help="a replay folder: make the whole-episode video"
    )
    compare.add_argument("--stride", type=int, default=1, help="every n-th frame of the video")
    _episode_options(compare)
    compare.add_argument("--out", type=Path, required=True)
    _isaac_options(compare)
    compare.set_defaults(handler=_compare)

    export = sub.add_parser(
        "export", help="export split robot/scene/object assets for Stage-2 collection"
    )
    export.add_argument(
        "--station", type=Path, required=True, help="station.json of `world station`"
    )
    export.add_argument("--task", type=Path, help="optional task.json to export objects/containers")
    export.add_argument("--poses", type=Path, help="optional poses.json for object default poses")
    export.add_argument("--robot-name", help="robot asset folder name (default from simulation)")
    export.add_argument("--scene-name", help="scene asset folder name (default from simulation)")
    export.add_argument(
        "--no-flatten",
        action="store_true",
        help="keep USD references instead of flattening into self-contained files",
    )
    export.add_argument("--out", type=Path, required=True, help="export root directory")
    _isaac_options(export)
    export.set_defaults(handler=_export)

    run = sub.add_parser("run", help="run a prepared Isaac job")
    run.add_argument("job", type=Path)
    _isaac_options(run)
    run.set_defaults(handler=_run)


def _ur_snapshot(args) -> dict:
    from r2s2r.real2sim.assembly import static_station
    from r2s2r.real2sim.calibration import ur_snapshot
    from r2s2r.real2sim.qc import static_projection
    from r2s2r.real2sim.qc.isaac_process import write_job

    out = args.out.resolve() / "provisional"
    if out.is_relative_to(args.handoff.resolve()):
        raise ValueError("Choose an output directory outside the input handoff")
    ur_snapshot.register(args.handoff, args.urdf, args.handeye, out)
    static_station.build(out, args.urdf, args.layout)
    job = write_job(out / "render.json", "static_preview", {})
    result = _isaac(args, job)
    metrics = static_projection.check(args.handoff, out, rendered=not args.prepare_only)
    return {"status": metrics["status"], "output": str(out), "frames": metrics["frames"], **result}


def _photo_inspect(args) -> dict:
    from r2s2r.real2sim.importers.station_rig import relative
    from r2s2r.real2sim.qc.isaac_process import write_job

    if args.baseline_inspection and args.baseline_inspection.resolve().parent == args.out.resolve():
        raise ValueError("write the candidate inspection separately from its baseline")
    options = {k: relative(getattr(args, k), args.out) for k in ("manifest", "fit", "annotation")}
    if args.native_photos:
        options["native_photos"] = True
    if args.baseline_inspection:
        options["baseline_inspection"] = relative(args.baseline_inspection, args.out)
    result = _isaac(
        args,
        write_job(args.out / "inspection.json", "photo_inspection", {**options, "out_dir": "."}),
    )
    if result.get("result", {}).get("status") == "FAIL":
        raise ValueError(f"photo inspection failed; see {args.out / 'inspection.result.json'}")
    return result


def _consumer_l1(args) -> dict:
    from r2s2r.collect.acceptance.runtime import run_acceptance
    from r2s2r.collect.pipeline.store import RunStore
    from r2s2r.tasks.registry import task_entry

    # This process has no Isaac Lab, which a task config imports: the worker loads the task.
    task = task_entry(RunStore(args.run).plan()["task"])
    return run_acceptance(args.python, args.source, args.run, args.out, task)


def _episode_readback(args) -> dict:
    from r2s2r.real2sim.qc.episode_readback import verify_episode

    receipt = verify_episode(args.dataset, args.physics, args.out)
    if receipt["status"] != "PASS":
        raise ValueError(f"episode readback failed; see {args.out / 'readback.json'}")
    return receipt


def _consumer_source(args) -> dict:
    from r2s2r.collect.acceptance.binding import source_receipt

    return source_receipt(args.checkout, args.commit, args.out)


def _container_support(args) -> dict:
    from r2s2r.real2sim.qc.container_support import review_container_support

    receipt = review_container_support(args.evidence, args.physics, args.table_collider)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    if receipt["status"] != "PASS":
        raise ValueError(f"container support {receipt['status']}; see {args.out}")
    return receipt


def _asset_motion(args) -> dict:
    from r2s2r.real2sim.qc.product_motion import review

    receipt = review(args.layout, args.fixture, args.out)
    if receipt["status"] == "FAIL":
        raise ValueError(f"required product grip failed; see {args.out}")
    return {"status": receipt["status"], "receipt": str(args.out)}


def _product_harness(args) -> dict:
    from r2s2r.real2sim.qc.product_harness import run

    python = args.isaac_python or os.environ.get("R2S2R_ISAAC_PYTHON")
    if not python:
        raise ValueError("provide --isaac-python or R2S2R_ISAAC_PYTHON")
    result = run(args.order, args.out, python, args.reference_fixture)
    if result["status"] != "PASS":
        raise ValueError(f"product order {result['status']}; see {args.out / 'result.json'}")
    return {
        "status": result["status"],
        "receipt": str(args.out / "result.json"),
        "approved": str(args.out / "approved"),
    }


def _bind_consumer(args) -> dict:
    from r2s2r.collect.acceptance.binding import bind_assets

    return bind_assets(args.source, args.receipt, args.manifest, args.sku)


def _photo_fit(args) -> dict:
    from r2s2r.real2sim.assembly.photo_station import fit_photos

    return fit_photos(
        args.annotation,
        args.calibration,
        args.simulation,
        args.out,
        aperture_annotation=args.aperture_annotation,
    )


def _photo_export(args) -> dict:
    from r2s2r.real2sim.assembly.collect_export import prepare_export
    from r2s2r.real2sim.assembly.photo_station import describe_photo_station
    from r2s2r.real2sim.qc.isaac_process import write_job

    aliases = dict(item.split("=", 1) for item in args.constructor_alias)
    station = describe_photo_station(
        args.fit, args.calibration, args.urdf, args.robot_usd, aliases, args.out
    )
    folder = args.fit.parent
    prepare_export(station, args.out, task=folder / "task.json", poses=folder / "poses.json")
    return _isaac(
        args, write_job(args.out / "export.json", "export_collect", {"plan": "export-plan.json"})
    )


def _file_job(args) -> dict:
    from r2s2r.real2sim.importers.station_rig import relative
    from r2s2r.real2sim.qc.isaac_process import write_job

    key = args.file_argument
    arguments = {key: relative(getattr(args, key), args.out)}
    if getattr(args, "heldout", None):
        arguments["heldout"] = relative(args.heldout, args.out)
    job = write_job(
        args.out / f"{args.job_task}.json",
        args.job_task,
        arguments,
    )
    result = _isaac(args, job)
    if result.get("result", {}).get("status") == "FAIL":
        raise ValueError(f"inspection failed; see {job.with_suffix('.result.json')}")
    return result


def _isaac(args, job: Path) -> dict:
    """Run a job file under the watchdog, or leave it for `r2s2r world run`."""
    from r2s2r.real2sim.qc import isaac_process

    python = args.isaac_python or os.environ.get("R2S2R_ISAAC_PYTHON")
    if args.prepare_only:
        return {
            "prepared": str(job),
            "run_with": f"r2s2r world run {job} --isaac-python <python.sh>",
        }
    if not python:
        raise ValueError("give --isaac-python (or R2S2R_ISAAC_PYTHON), or use --prepare-only")
    report = isaac_process.run(job, python, args.start_timeout, args.timeout, args.allow_busy_gpu)
    outcome = report["result"]
    if outcome.get("profile") == "collect_bundle_structure/v1" and outcome["status"] != "PASS":
        receipt = job.with_suffix(".result.json")
        raise ValueError(f"bundle inspection {outcome['status']} (see {receipt})")
    return report


def _pairs(values: list[str], arms) -> dict[str, Path]:
    """`[ARM=]PATH ...`: one path for every arm, or one per arm."""
    named = dict(v.split("=", 1) for v in values if "=" in v)
    plain = [v for v in values if "=" not in v]
    if plain and (named or len(plain) > 1):
        raise ValueError("give one path for all arms, or ARM=PATH for each arm")
    out = {arm: Path(plain[0] if plain else named[arm]) for arm in arms}
    return out


def _log(args, station, episode: int):
    from r2s2r.datasets import episode_log

    mapping, cameras = station.record["dataset"], list(station.views)
    if args.native_streams:
        sidecar = args.native_streams.format(episode=episode)
        return episode_log.load_native_streams(
            args.dataset, episode, sidecar, mapping["arms"], cameras
        )
    return episode_log.load_lerobot(
        args.dataset, episode, mapping["arms"], mapping["gripper_axis"], cameras
    )


def _world(folder: Path):
    from r2s2r.real2sim.assembly.station_layer import Station
    from r2s2r.real2sim.assembly.world import Task

    record = json.loads((folder / "world.json").read_text(encoding="utf-8"))
    return record, Station(folder / record["station"]), Task(folder / record["task"])


def _robot(args) -> dict:
    from r2s2r.real2sim.importers.robot_description import audit_urdf_assets
    from r2s2r.real2sim.importers.station_rig import relative
    from r2s2r.real2sim.qc.isaac_process import write_job

    packages = dict(p.split("=", 1) for p in args.package)
    packages = {name: str(Path(folder).resolve()) for name, folder in packages.items()}
    audit = audit_urdf_assets(args.urdf, packages)
    arguments = {"urdf": relative(args.urdf, args.out), "out_dir": ".", "packages": packages}
    report = _isaac(args, write_job(args.out / "job-robot.json", "robot", arguments))
    report["asset_audit"] = audit
    if "result" in report:  # the importer names the USD from inside the output folder
        report["usd"] = str(args.out / report["result"]["usd"])
    return report


def _object(args) -> dict:
    from r2s2r.real2sim.importers.station_rig import relative
    from r2s2r.real2sim.qc.isaac_process import write_job

    physics = {"restitution": args.restitution, "source": args.source}
    if args.mass is not None:
        physics["mass_kg"] = args.mass
    if args.friction is not None:
        physics["static_friction"], physics["dynamic_friction"] = args.friction
    labels = {
        k: v for k, v in (("zh", args.label_zh), ("en", args.label_en)) if v is not None
    } or None
    container = None
    if any(v is not None for v in (args.inner_half_extent, args.rim_height, args.floor_top)):
        if None in (args.inner_half_extent, args.rim_height, args.floor_top):
            raise ValueError(
                "container geometry needs --inner-half-extent, --rim-height and --floor-top together"
            )
        container = {
            "inner_half_extent_m": list(args.inner_half_extent),
            "rim_height_m": args.rim_height,
            "floor_top_m": args.floor_top,
        }
    if args.box:
        if args.mass is None or args.friction is None:
            raise ValueError(
                "a box needs --mass and --friction (say where they come from: --source)"
            )
        arguments = {
            "out_dir": ".",
            "name": args.name,
            "size": args.box,
            "colour": args.colour,
            "physics": physics,
            "role": args.role,
            "labels": labels,
            "container": container,
        }
        job = write_job(args.out / "job-object.json", "object_box", arguments)
    else:
        arguments = {
            "usd": relative(args.usd, args.out),
            "out_dir": ".",
            "name": args.name,
            "priors": physics,
            "yaw_symmetry_deg": args.yaw_symmetry,
            "role": args.role,
            "labels": labels,
            "collider_mode": args.collider_mode,
            "container": container,
        }
        job = write_job(args.out / "job-object.json", "object_usd", arguments)
    return _isaac(args, job)


def _station(args) -> dict:
    from r2s2r.real2sim.assembly import station_layer
    from r2s2r.real2sim.importers import station_rig
    from r2s2r.real2sim.importers.robot_description import load_simulation
    from r2s2r.real2sim.qc.isaac_process import write_job

    simulation = load_simulation(args.simulation)
    if args.calibration:
        arms = list(json.loads(args.calibration.read_text(encoding="utf-8"))["arms"])
        urdfs = _pairs(args.urdf, arms)
        rig = station_rig.load_calibration(args.calibration, urdfs)
    else:
        rig = station_rig.load_legacy_rig(args.legacy_rig)
        urdfs = _pairs(args.urdf, rig.bases)
    args.out.mkdir(parents=True, exist_ok=True)
    record = station_layer.describe(
        rig, simulation, urdfs, _pairs(args.robot_usd, rig.bases), args.out
    )
    if args.table_image:
        import cv2

        front = rig.cameras[rig.fixed_camera]
        table = record["table"]
        image = cv2.imread(str(args.table_image))
        texture = station_layer.table_texture(
            image, front.kmat, front.pose, table["corners_m"], table["z_m"]
        )
        cv2.imwrite(str(args.out / "table.png"), texture)
        table["texture"] = "./table.png"
    path = args.out / "station.json"
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    result = _isaac(
        args, write_job(args.out / "job-station.json", "station", {"station": "station.json"})
    )
    return {
        "station": str(path),
        "arms": list(record["arms"]),
        "cameras": list(record["cameras"]),
        **result,
    }


def _register(args) -> dict:
    import cv2

    from r2s2r.datasets import episode_log
    from r2s2r.real2sim.assembly import camera_sync, registration
    from r2s2r.real2sim.assembly.station_layer import Station
    from r2s2r.real2sim.assembly.world import Task
    from r2s2r.real2sim.qc import reference

    station, task = Station(args.station), Task(args.task)
    args.out.mkdir(parents=True, exist_ok=True)
    logs = {episode: _log(args, station, episode) for episode in args.episodes}
    errors: dict[str, list] = {station.wrist_view(arm).key: [] for arm in station.arms}
    for log in logs.values():  # the wrist cameras' time offsets, pooled over these episodes
        for arm in station.arms:
            key = station.wrist_view(arm).key
            found = camera_sync.pair_errors(
                station, task, log, arm, episode_log.frames(log.videos[key])
            )
            if found is not None:
                errors[key].append(found)
    sync = {
        key: camera_sync.pooled_offset(found) if found else {"dt_s": 0.0, "pairs": 0}
        for key, found in errors.items()
    }
    (args.out / "camera_sync.json").write_text(json.dumps(sync, indent=1) + "\n", encoding="utf-8")
    offsets = {key: value["dt_s"] for key, value in sync.items()}
    report = {
        "camera_offset_ms": {key: round(1000 * dt, 2) for key, dt in offsets.items()},
        "episodes": {},
    }
    for episode, log in logs.items():
        folder = args.out / f"episode_{episode:06d}"
        frames = {key: list(episode_log.frames(video)) for key, video in log.videos.items()}
        poses = registration.register(station, task, log, frames, offsets, folder)
        poses["episode"] = episode
        (folder / "poses.json").write_text(json.dumps(poses, indent=1) + "\n", encoding="utf-8")
        last = reference.reference_frame(len(frames[station.front]), log.fps)
        final = reference.final_state(station, task, frames[station.front][last], last)
        final["episode"] = episode
        (folder / "reference.json").write_text(json.dumps(final, indent=1) + "\n", encoding="utf-8")
        cv2.imwrite(str(folder / "final-front.jpg"), frames[station.front][last])
        report["episodes"][episode] = {
            "poses": str(folder / "poses.json"),
            "objects": {
                name: {
                    "refined_by_wrist_camera": entry["refined"],
                    "frames_used": len(entry["frames"]),
                    "shift_mm": round(entry["shift_mm"], 2),
                    "why_not": entry.get("why_not"),
                }
                for name, entry in poses["objects"].items()
            },
            "final_order_bottom_to_top": final["order_bottom_to_top"],
        }
    return report


def _compose(args) -> dict:
    from r2s2r.real2sim.importers.station_rig import relative
    from r2s2r.real2sim.qc.isaac_process import write_job

    arguments = {
        key: relative(getattr(args, key), args.out) for key in ("station", "task", "poses")
    }
    arguments.update({"out_dir": ".", "variants": args.variants})
    job = write_job(args.out / "job-compose.json", "compose", arguments)
    return _isaac(args, job)


def _replay(args) -> dict:
    from r2s2r.real2sim.importers.station_rig import relative
    from r2s2r.real2sim.qc import replay
    from r2s2r.real2sim.qc.isaac_process import write_job

    record, station, task = _world(args.world_dir)
    variant = record["variants"][args.variant] if args.variant else {"world": record["world"]}
    rate = station.record["physics_hz"]
    if variant.get("kind") == "physics_hz":
        rate = round(rate * variant["scale"])
    replay.prepare(station, _log(args, station, args.episode), args.out / "commands.npz")
    arguments = {
        "world": relative(args.world_dir / variant["world"], args.out),
        "station": relative(station.path, args.out),
        "commands": "commands.npz",
        "out_dir": ".",
        "objects": list(task.objects),
        "physics_hz": rate,
    }
    return _isaac(args, write_job(args.out / "job-replay.json", "replay", arguments))


def _audit(args) -> dict:
    import numpy as np

    from r2s2r.real2sim.qc import audit

    record, station, task = _world(args.world_dir)
    if args.summary:

        def read(path: Path) -> dict | None:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

        nominal = read(args.summary / "nominal/audit.json")
        if nominal is None:
            raise ValueError(f"{args.summary}/nominal/audit.json is missing")
        matrix = audit.summarize(
            nominal, {v: read(args.summary / v / "audit.json") for v in record["variants"]}
        )
        (args.summary / "robustness.json").write_text(
            json.dumps(matrix, indent=1) + "\n", encoding="utf-8"
        )
        return matrix
    if args.reference is None or args.dataset is None or args.episode is None:
        raise ValueError("--replay needs --reference, --dataset and --episode")
    poses = record["variants"][args.variant]["poses"] if args.variant else record["poses"]
    start = json.loads((args.world_dir / poses).read_text(encoding="utf-8"))
    final = json.loads(args.reference.read_text(encoding="utf-8"))
    trace = np.load(args.replay / "trace.npz")
    result = audit.audit(station, task, _log(args, station, args.episode), trace, start, final)
    (args.replay / "audit.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return {
        key: result[key]
        for key in ("verdict", "passed", "checks_total", "failed", "transfers", "tracking")
    }


def _compare(args) -> dict:
    import numpy as np

    from r2s2r.datasets import episode_log
    from r2s2r.real2sim.importers.station_rig import relative
    from r2s2r.real2sim.qc import compare
    from r2s2r.real2sim.qc.isaac_process import write_job

    record, station, task = _world(args.world_dir)
    log = _log(args, station, args.episode)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.replay:
        states = compare.trace_states(station, log, np.load(args.replay / "trace.npz"), args.stride)
    else:
        poses = json.loads((args.world_dir / record["poses"]).read_text(encoding="utf-8"))
        states = compare.check_states(station, log, poses)
    np.savez_compressed(args.out / "states.npz", **states)
    arguments = {
        "world": relative(args.world_dir / record["world"], args.out),
        "station": relative(station.path, args.out),
        "states": "states.npz",
        "out_dir": "rendered",
        "subframes": 4 if args.replay else 16,
    }
    job = write_job(args.out / "job-render.json", "render", arguments)
    rendered = args.out / "rendered"
    result = (
        {"rendered": str(rendered)} if (rendered / "render.json").is_file() else _isaac(args, job)
    )
    if not (rendered / "render.json").is_file():
        return result
    if args.replay:
        caption = ""
        if (args.replay / "audit.json").is_file():
            verdict = json.loads((args.replay / "audit.json").read_text(encoding="utf-8"))
            caption = f"audit {verdict['verdict']} {verdict['passed']}/{verdict['checks_total']}"
        return compare.video(station, task, log, rendered, args.out, caption)
    real = {}
    for key, frame in log.start_frames().items():
        real[key] = next(
            image
            for index, image in enumerate(episode_log.frames(log.videos[key]))
            if index == frame
        )
    return compare.sheet(station, task, real, rendered, args.out)


def _export(args) -> dict:
    from r2s2r.real2sim.assembly import collect_export
    from r2s2r.real2sim.qc.isaac_process import write_job

    summary = collect_export.prepare_export(
        args.station,
        args.out,
        task=args.task,
        poses=args.poses,
        robot_name=args.robot_name,
        scene_name=args.scene_name,
        flatten=not args.no_flatten,
    )
    job = write_job(args.out / "job-export.json", "export_collect", {"plan": "export-plan.json"})
    result = _isaac(args, job)
    return {**summary, **result}


def _run(args) -> dict:
    args.prepare_only = False
    reply = _isaac(args, args.job)
    if (
        reply.get("result", {}).get("profile") == "native_contact_surface/v1"
        and reply["result"]["status"] != "PASS"
    ):
        raise ValueError(f"contact surface failed; see {args.job.with_suffix('.result.json')}")
    return reply
