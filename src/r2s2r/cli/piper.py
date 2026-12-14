"""`r2s2r piper plan|check|board|print-boards|printed-boards|home|run|observe|solve`: PiPER station
calibration.

- ``plan``: wrist-camera tours for both arms from the vendor robot description (which also gives
  the arm's joints and their number) and the station geometry
  (`stations/piper_dual/station.json`); every view is a capture stop, a seeded share of them
  ``holdout``. The views aim at ``--look-at`` or at the board a ``board`` check found. Writes a
  `r2s2r.piper_tour/v0` plan. Reads files only.
- ``check``: read-only station check: running programs, CAN queues, GPU jobs, both arms'
  firmware, feedback and limits, the cameras' factory intrinsics. Moves nothing.
- ``board``: read-only board check: front-camera frames (live, or image files), the ChArUco
  corners and the centre of every board on the table in the station frame, for ``plan``. Moves
  nothing.
- ``print-boards``: the boards of a board file as sheets to print, one A4 page each, with a
  millimetre scale along every side of the pattern: a vector PDF that asks to be printed at
  actual size, PNG images, or both.
- ``printed-boards``: the board file of the prints, from what a ruler reads on their scales. A
  print need not be at true size, nor at the same scale along both sides, but its size must be
  known.
- ``run``: drives a plan (or a probe) arm by arm. Without ``--live`` it runs on simulated arms
  and a simulated clock, with simulated cameras that see a synthetic board. With ``--live`` it
  refuses to start unless the read-only checks pass. With ``--capture-dir`` it writes a
  calibration recording at the plan's capture stops, once the front camera has been seen to
  show the board.
- ``observe``: ChArUco corners of calibration recordings (``session.json``, ``captures.jsonl``,
  ``frames/``; any recording in that format, however captured); writes
  ``r2s2r.piper_charuco_observations/v1``. Reads files only.
- ``solve``: station extrinsics from the observations (front camera, both arm bases, both
  hand-eyes; factory intrinsics and the vendor URDF unchanged), fitted on the fit captures only,
  with a validation report and holdout overlays. The rigid model (``calibration.json``) is the
  default; ``--compare-offsets`` adds a diagnostic static-offset model. Reads files only.

``--board`` takes a board set file (several boards that can lie on the table at once, told
apart by their marker ids; the default, `stations/piper_dual/charuco_boards_a4_7x5_36mm.json`,
has four) or a file of one board. Only the boards actually on the table are used: the front
camera places them, and every arm is fitted to that layout.

``home`` and ``run --live`` drive the arms directly over CAN, and ``run`` takes the frames from
the cameras over USB (``--backend direct``, the default). ``--backend ros2`` does both through
the station's ROS 2 node and its camera publisher instead (`r2s2r.hardware.piper.ros2.client`):
the node keeps the CAN buses and the cameras and bounds every motion, and ``--bindings`` is not
needed. ``check`` and ``board`` are direct only.

Station-local bindings (per arm the USB serial of its CAN adapter, or a CAN interface name;
camera serial per role) are read from a JSON file given with ``--bindings``; they never enter
the repository. Interface names change when the PC restarts, the adapters' serials do not.
"""

from __future__ import annotations

import json
from pathlib import Path

ARMS = ("left", "right")
DEFAULT_STATION = Path("stations/piper_dual/station.json")
DEFAULT_BOARD = Path("stations/piper_dual/charuco_boards_a4_7x5_36mm.json")
DEFAULT_LOOK_AT = (0.0, 0.30, 0.0)
BOARD_CHECK_SPEC = "r2s2r.piper_board_check/v1"
FRAME_WAIT_S = 0.05
FRAME_TIMEOUT_S = 10.0
ROS_NAMESPACE = "/inspatio/piper"
ROS_CAMERA_PREFIX = "/inspatio/piper/cameras"
BACKEND_HELP = (
    "live: drive the arms (and, for run, take the frames) directly over CAN and USB (direct),"
    " or through the station's ROS 2 node and camera publisher (ros2)"
)


def add_parser(commands) -> None:
    parser = commands.add_parser("piper", help="PiPER dual-arm station: tours and calibration")
    sub = parser.add_subparsers(dest="piper_command", required=True)

    audit = sub.add_parser("urdf-audit", help="offline vendor mesh and recording joint checks")
    audit.add_argument("--urdf", type=Path, required=True)
    audit.add_argument("--recordings", type=Path, nargs="+", required=True)
    audit.add_argument("--package", action="append", default=[], metavar="NAME=DIR")
    audit.set_defaults(handler=_urdf_audit)

    plan = sub.add_parser("plan", help="plan wrist-camera tours (reads files only)")
    plan.add_argument("--urdf", type=Path, required=True, help="vendor PiPER URDF with the D435")
    plan.add_argument("--station", type=Path, default=DEFAULT_STATION)
    plan.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    plan.add_argument("--views", type=int, default=12)
    plan.add_argument(
        "--holdout", type=int, help="views per arm kept for evaluation only (default: a quarter)"
    )
    target = plan.add_mutually_exclusive_group()
    target.add_argument(
        "--look-at",
        type=float,
        nargs=3,
        help=f"table point the wrist cameras look at, station frame (m); default {DEFAULT_LOOK_AT}",
    )
    target.add_argument(
        "--board-check",
        type=Path,
        help="a `piper board` result: look at every board it found, sharing the views among them",
    )
    plan.add_argument("--seed", type=int, default=0)
    plan.add_argument("--out", type=Path, required=True)
    plan.set_defaults(handler=_plan)

    check = sub.add_parser("check", help="read-only station check; moves nothing")
    check.add_argument("--bindings", type=Path, required=True)
    check.add_argument("--station", type=Path, default=DEFAULT_STATION)
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--no-cameras", action="store_true")
    check.set_defaults(handler=_check)

    board = sub.add_parser("board", help="read-only board check from front-camera frames")
    frames = board.add_mutually_exclusive_group(required=True)
    frames.add_argument("--bindings", type=Path, help="live: take frames with the station cameras")
    frames.add_argument("--image", type=Path, nargs="+", help="front-camera image files")
    board.add_argument(
        "--intrinsics",
        type=Path,
        help="with --image: a recording's session.json, for the front camera's factory K and D",
    )
    board.add_argument(
        "--calibration", type=Path, help="this station's calibration.json: exact station frame"
    )
    board.add_argument("--station", type=Path, default=DEFAULT_STATION)
    board.add_argument("--board", type=Path, default=DEFAULT_BOARD)
    board.add_argument("--frames", type=int, default=6, help="live frames per camera")
    board.add_argument("--out", type=Path, required=True, help="new output directory")
    board.set_defaults(handler=_board)

    sheets = sub.add_parser("print-boards", help="the boards as sheets to print, one A4 page each")
    sheets.add_argument("--board", type=Path, default=DEFAULT_BOARD)
    sheets.add_argument("--out", type=Path, help="write the sheets as this PDF")
    sheets.add_argument(
        "--images", type=Path, help="write the sheets as PNG images into this directory"
    )
    sheets.set_defaults(handler=_print_boards)

    prints = sub.add_parser("printed-boards", help="the board file of prints measured with a ruler")
    prints.add_argument(
        "--board", type=Path, default=DEFAULT_BOARD, help="the file the sheets were printed from"
    )
    prints.add_argument(
        "--measured",
        nargs="+",
        required=True,
        metavar="BOARD=LONG[xSHORT]",
        help="the length of each printed pattern's long side in mm (the sheet's long scale, "
        "end to end), better with its short side too: A=250.5 or A=250.5x178.9",
    )
    prints.add_argument("--out", type=Path, required=True, help="the board file to write")
    prints.set_defaults(handler=_printed_boards)

    home = sub.add_parser(
        "home",
        help="drive arms smoothly from a small start offset back to home, simulated unless --live",
    )
    home.add_argument("--station", type=Path, default=DEFAULT_STATION)
    home.add_argument(
        "--plan", type=Path, help="optional plan: use each arm's planned start_rad and joint limits"
    )
    home.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    home.add_argument(
        "--speed", type=float, default=5.0, help="percent of 90 deg/s and 180 deg/s^2 (default 5)"
    )
    home.add_argument(
        "--max-offset-deg",
        type=float,
        default=15.0,
        help="refuse homing if any joint is further from home than this (deg)",
    )
    home.add_argument(
        "--from-check",
        type=Path,
        help="dry run: start simulated arms at the pose_deg recorded by `piper check`",
    )
    home.add_argument("--live", action="store_true", help="drive the real arms")
    home.add_argument("--backend", choices=("direct", "ros2"), default="direct", help=BACKEND_HELP)
    home.add_argument(
        "--ros-namespace", default=ROS_NAMESPACE, help="ros2: the station node's namespace"
    )
    home.add_argument(
        "--allow-light-sim-jobs",
        action="store_true",
        help="live: share the PC with light simulator jobs while GPU < 50 %% and load < 80 %%",
    )
    home.add_argument("--bindings", type=Path)
    home.add_argument("--stop-file", type=Path, help="hold and end when this file appears")
    home.add_argument("--out", type=Path, required=True)
    home.set_defaults(handler=_home)

    run = sub.add_parser("run", help="drive a tour, simulated unless --live")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    run.add_argument("--moves", type=int, help="staged run: this many moves, then back")
    run.add_argument("--probe", action="store_true", help="J1 +-5 deg at the start pose only")
    run.add_argument(
        "--continuous",
        action="store_true",
        help="supervised single-approval run: J1 +-5 deg probe immediately followed by the tour",
    )
    run.add_argument(
        "--retreat", type=Path, help="stopped run: back along its moves to its start pose"
    )
    run.add_argument(
        "--from-check",
        type=Path,
        help="dry run: initialize simulated arms from pose_deg recorded by `piper check`",
    )
    run.add_argument(
        "--speed", type=float, default=10.0, help="percent of 90 deg/s and 180 deg/s^2"
    )
    run.add_argument("--corner-jump-s", type=float, default=0.15)
    run.add_argument(
        "--start-tolerance-deg",
        type=float,
        default=1.0,
        help="largest joint gap between an arm and the start of its tour before anything moves "
        "(at most 2.0): an arm that rests a little off the start after a hold",
    )
    run.add_argument("--live", action="store_true", help="drive the real arms")
    run.add_argument("--backend", choices=("direct", "ros2"), default="direct", help=BACKEND_HELP)
    run.add_argument(
        "--ros-namespace", default=ROS_NAMESPACE, help="ros2: the station node's namespace"
    )
    run.add_argument(
        "--camera-prefix",
        default=ROS_CAMERA_PREFIX,
        help="ros2: the camera publisher's topic prefix",
    )
    run.add_argument(
        "--allow-light-sim-jobs",
        action="store_true",
        help="live: let simulator jobs share the PC while the GPU is below 50 %% and the load "
        "below 80 %% of the CPUs (logged as warnings); a busier host is still refused",
    )
    run.add_argument("--bindings", type=Path)
    run.add_argument("--view", action="store_true", help="live view on this PC's screen")
    run.add_argument("--stop-file", type=Path, help="hold and end when this file appears")
    run.add_argument(
        "--capture-dir", type=Path, help="write a calibration recording here (a new directory)"
    )
    run.add_argument("--frames", type=int, default=6, help="frames per camera per capture")
    run.add_argument(
        "--urdf", type=Path, help="dry run with --capture-dir: the description to render with"
    )
    run.add_argument("--station", type=Path, default=DEFAULT_STATION)
    run.add_argument("--board", type=Path, default=DEFAULT_BOARD)
    run.add_argument("--out", type=Path, required=True)
    run.set_defaults(handler=_run)

    observe = sub.add_parser("observe", help="ChArUco corners of recordings (reads files only)")
    observe.add_argument(
        "--recordings",
        type=Path,
        nargs="+",
        required=True,
        help="directories holding session.json, captures.jsonl and frames/",
    )
    observe.add_argument("--board", type=Path, default=DEFAULT_BOARD)
    observe.add_argument("--out", type=Path, required=True)
    observe.set_defaults(handler=_observe)

    solve = sub.add_parser("solve", help="station extrinsics and their report (reads files only)")
    solve.add_argument("--observations", type=Path, required=True)
    solve.add_argument("--urdf", type=Path, required=True, help="vendor PiPER URDF with the D435")
    solve.add_argument("--station", type=Path, default=DEFAULT_STATION)
    solve.add_argument("--huber-px", type=float, default=3.0)
    solve.add_argument(
        "--compare-offsets",
        action="store_true",
        help="diagnostic: also fit static joint offsets, chosen per arm by 5-fold CV on the fit "
        "captures; never to be written back to the URDF or the joint zeros",
    )
    solve.add_argument("--no-overlays", action="store_true")
    solve.add_argument(
        "--package",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="ROS package folder for resolving package:// URDF collision meshes in urdf_self_check",
    )
    solve.add_argument("--out", type=Path, required=True, help="output directory")
    solve.set_defaults(handler=_solve)

    export = sub.add_parser(
        "export-collect",
        help="the arms of a rigid calibration as a collection checkout's robot files "
        "(reads files only)",
    )
    export.add_argument("--calibration", type=Path, required=True, help="a rigid calibration.json")
    export.add_argument(
        "--urdf", type=Path, required=True, help="the robot description it was solved with"
    )
    export.add_argument(
        "--collect-root",
        type=Path,
        required=True,
        help="a collection checkout: its assets/ gives the files, their layout and the robot frame",
    )
    export.add_argument("--robot", default="piper_dual", help="the checkout's robot entry")
    export.add_argument("--scene", default="workcell_sh", help="the scene giving the table top")
    export.add_argument(
        "--select", action="store_true", help="mark the calibration selected for the workspace"
    )
    export.add_argument("--out", type=Path, required=True, help="new output directory")
    export.set_defaults(handler=_export_collect)


def _bindings(path: Path) -> tuple[dict, dict, dict]:
    """The CAN interface of each arm, the cameras' serials, and how the arms were resolved (each
    arm's interface and the USB serial of its CAN adapter)."""
    from r2s2r.real2sim.capture.preflight import resolve_channels

    data = json.loads(path.read_text())
    resolved = resolve_channels({side: data["arms"][side] for side in ARMS})
    arms = {side: resolved[side]["channel"] for side in ARMS}
    return arms, dict(data.get("cameras", {})), resolved


def _camera_bindings(path: Path) -> dict:
    """The cameras' serials of the station bindings (the arms are not looked at)."""
    return dict(json.loads(path.read_text()).get("cameras", {}))


def _board_targets(path: Path) -> list[tuple[str, tuple[float, ...]]]:
    """The boards a board check found lying flat and whole on the table, with each table point."""
    check = json.loads(path.read_text())
    if check.get("spec") != BOARD_CHECK_SPEC:
        raise ValueError(f"Not a {BOARD_CHECK_SPEC} file: {path}")
    found = {name: b for name, b in check["boards"].items() if b["detected"]}
    clipped = [name for name, b in found.items() if b.get("in_frame") is False]
    if clipped:
        raise ValueError(
            f"{path}: boards {clipped} are clipped at the image edge; reposition them inside the frame"
        )
    tilted = [name for name, b in found.items() if b.get("on_table") is False]
    if tilted:
        raise ValueError(f"{path}: boards {tilted} do not lie flat on the table")
    targets = [
        (name, tuple(float(x) for x in b["plan_look_at"]))
        for name, b in found.items()
        if b["plan_look_at"] is not None
    ]
    if not targets:
        raise ValueError(f"{path}: no board found on the table in the station frame")
    return targets


def _plan(args) -> dict:
    from r2s2r.real2sim.calibration import tour

    look_at, targets = DEFAULT_LOOK_AT, None
    if args.board_check is not None:
        targets = _board_targets(args.board_check)
        look_at = targets[0][1]
    elif args.look_at is not None:
        look_at = tuple(args.look_at)
    holdout = args.views // 4 if args.holdout is None else args.holdout
    spec = tour.ViewSpec(look_at=look_at)
    plan = tour.plan_tours(
        args.urdf, args.station, args.arms, args.views, spec, args.seed, holdout, targets
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2))
    keys = ("views", "holdout", "views_by_target", "out_of_view", "vias", "min_clearance_m")
    keys = (*keys, "largest_joint_travel_rad")
    return {
        "plan": str(args.out),
        "joints": len(plan["joints"]),
        "look_at": list(look_at),
        "targets": plan["params"]["targets"],
        "arms": {s: {k: a[k] for k in keys} for s, a in plan["arms"].items()},
    }


def _check(args) -> dict:
    import math

    from r2s2r.hardware.piper.direct.js_arm import PiperJsArm
    from r2s2r.real2sim.capture import js_motion
    from r2s2r.real2sim.capture.preflight import preflight

    channels, serials, adapters = _bindings(args.bindings)
    home_deg = None
    if getattr(args, "station", None) is not None and Path(args.station).is_file():
        home_deg = json.loads(Path(args.station).read_text()).get("home_deg")
    start_tol = js_motion.MotionConfig().start_tolerance_deg
    report = {
        "preflight": preflight(list(channels.values())),
        "can_adapters": adapters,
        "arms": {},
        "cameras": None,
    }
    for side, channel in channels.items():
        arm = PiperJsArm(channel)
        try:
            info = arm.connect()
            sample = arm.read()
            info["drives"] = arm.drives()
            info["not_ready"] = arm.motion_ready(info["drives"])
            info["pose_deg"] = (
                None if sample is None else [round(math.degrees(x), 3) for x in sample.q]
            )
            if (
                info["pose_deg"] is not None
                and home_deg is not None
                and len(home_deg) == len(info["pose_deg"])
            ):
                off = max(abs(a - b) for a, b in zip(info["pose_deg"], home_deg, strict=True))
                info["max_home_offset_deg"] = round(off, 3)
                info["needs_home"] = bool(off > start_tol)
            info["status"] = (
                None
                if sample is None
                else {**sample.status, "controlled": sample.controlled, "fault": sample.fault}
            )
            report["arms"][side] = info
        except Exception as exc:
            report["arms"][side] = {"channel": channel, "error": repr(exc)}
        finally:
            arm.close()
    if serials and not args.no_cameras:
        from r2s2r.hardware.piper.direct.cameras import CameraRig

        rig = CameraRig(serials)
        try:
            report["cameras"] = rig.start()
            report["camera_warmup"] = rig.warmup
        except Exception as exc:
            report["cameras"] = {"error": repr(exc)}
        finally:
            rig.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str))
    return {
        "check": str(args.out),
        "channels": channels,
        "preflight_ok": report["preflight"]["ok"],
        "problems": report["preflight"]["problems"],
        "arms": {
            s: a.get("not_ready", [a.get("error")]) or "ready" for s, a in report["arms"].items()
        },
        "start_offset_deg": {s: a.get("max_home_offset_deg") for s, a in report["arms"].items()},
        "needs_home": {s: a.get("needs_home") for s, a in report["arms"].items()},
        "cameras": None if report["cameras"] is None else ("error" not in report["cameras"]),
    }


def _take_frames(source, folder: Path, label: str, samples: int, wait) -> dict:
    """Ask a frame source for ``samples`` frames of every camera and wait for its reply."""
    source.request(folder, label, samples)
    for _ in range(round(FRAME_TIMEOUT_S / FRAME_WAIT_S)):
        reply = source.poll()
        if reply is not None:
            return reply
        wait(FRAME_WAIT_S)
    return {"label": label, "error": f"no frames within {FRAME_TIMEOUT_S} s"}


def _front_images(reply: dict, folder: Path) -> list:
    import cv2

    paths = [folder / f["rgb"] for f in reply.get("frames", []) if f["camera"] == "front"]
    images = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths]
    if not images or any(image is None for image in images):
        raise ValueError(f"No readable front-camera frames: {reply.get('error', paths)}")
    return images


def _planned_boards(plan: dict) -> list[str]:
    """The boards a plan aims at by name (none for a plan that aims at a bare table point)."""
    return [t["board"] for t in plan["params"].get("targets", []) if t["board"]]


def _board_precheck(source, folder: Path, board_path: Path, samples: int, wait, expect=()) -> dict:
    """Frames of every camera (kept in ``folder/precheck``) before any motion: a capture tour
    starts only if the front camera's frames show every board of ``expect`` (none named: any
    board of the board file)."""
    from r2s2r.real2sim.calibration import charuco

    reply = _take_frames(source, folder, "precheck", samples, wait)
    if "error" in reply:
        return {"detected": False, "error": reply["error"]}
    boards = charuco.BoardSet.load(board_path)
    unknown = [name for name in expect if name not in boards.boards]
    if unknown:
        raise ValueError(f"The plan aims at boards {unknown}, which {board_path} does not have")
    images = _front_images(reply, folder)
    found = charuco.board_views(boards.detectors(), images)
    corners = {name: len(v["corner_ids"]) for name, v in found.items()}
    seen = [name for name, n in corners.items() if n >= charuco.MIN_CORNERS]
    missing = [name for name in expect if name not in seen]
    return {
        "detected": bool(seen) and not missing,
        "corners": corners,
        "missing": missing,
        "min_corners": charuco.MIN_CORNERS,
        "frames": len(images),
    }


def _board(args) -> dict:
    import time

    import cv2

    from r2s2r.real2sim.calibration import charuco, placement
    from r2s2r.real2sim.calibration.recordings import sha256_file

    if args.image is not None and args.intrinsics is None:
        raise ValueError("--image needs --intrinsics")
    if args.out.exists():
        raise ValueError(f"{args.out} exists; a board check goes to a new directory")
    if args.bindings is not None:
        from r2s2r.hardware.piper.direct.cameras import CameraRig
        from r2s2r.real2sim.capture.preflight import camera_users

        users = camera_users()
        if users:
            raise ValueError(f"Processes hold a camera: {users}")
        args.out.mkdir(parents=True)
        rig = CameraRig(_camera_bindings(args.bindings))
        try:
            camera = rig.start()["front"]
            warmup = rig.warmup
            reply = _take_frames(rig, args.out, "frames", args.frames, time.sleep)
        finally:
            rig.close()
        images = _front_images(reply, args.out)
        frames_from = {"source": "live front camera", "camera_warmup": warmup}
    else:
        camera = json.loads(args.intrinsics.read_text())["cameras"]["front"]
        images = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in args.image]
        if any(image is None for image in images):
            raise ValueError(f"Unreadable image among {[str(p) for p in args.image]}")
        frames_from = [str(p) for p in args.image]
        args.out.mkdir(parents=True)
    station_from_front, source = None, None
    if args.calibration is not None:
        station_from_front = placement.front_from_calibration(args.calibration)
        source = "calibration"
    else:
        station_from_front = placement.front_from_station(args.station)
        source = None if station_from_front is None else "station nominal"
    found = placement.locate(
        charuco.BoardSet.load(args.board), camera, images, station_from_front, source
    )
    record = {
        "spec": BOARD_CHECK_SPEC,
        **found,
        "inputs": {
            "frames": frames_from,
            "intrinsics": {k: camera[k] for k in ("K", "D")},
            "calibration": None if args.calibration is None else str(args.calibration),
            "station": {"path": str(args.station), "sha256": sha256_file(args.station)},
            "board": {"path": str(args.board), "sha256": sha256_file(args.board)},
        },
    }
    (args.out / "board.json").write_text(json.dumps(record, indent=2))
    keys = (
        "corners",
        "frame_margin_px",
        "in_frame",
        "whole_in_frame",
        "board_centre_station_m",
        "board_tilt_deg",
        "on_table",
        "plan_look_at",
    )
    return {
        "board_check": str(args.out / "board.json"),
        "detected": found["detected"],
        "clipped": found["clipped"],
        "front_pose_source": found["front_pose_source"],
        "boards": {
            name: {k: b.get(k) for k in keys}
            for name, b in found["boards"].items()
            if b["detected"]
        },
    }


def _print_boards(args) -> dict:
    from r2s2r.real2sim.calibration import charuco, sheets

    if args.out is None and args.images is None:
        raise ValueError("print-boards needs --out (a PDF), --images (a directory), or both")
    return sheets.write(charuco.BoardSet.load(args.board), args.out, args.images)


def _printed_boards(args) -> dict:
    from r2s2r.real2sim.calibration import charuco, sheets

    measured = {}
    for item in args.measured:
        name, _, sizes = item.partition("=")
        try:
            measured[name] = [float(x) for x in sizes.lower().split("x")]
        except ValueError:
            measured[name] = []
        if not name or len(measured[name]) not in (1, 2):
            raise ValueError(f"--measured takes BOARD=LONG or BOARD=LONGxSHORT in mm, not {item!r}")
    record = sheets.printed(charuco.BoardSet.load(args.board), measured)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2))
    return {
        "boards": str(args.out),
        "printed": {
            name: {
                "square_mm": round(b["square_length_m"] * 1e3, 3),
                "square_y_mm": round(b.get("square_length_y_m", b["square_length_m"]) * 1e3, 3),
                "marker_mm": round(b["marker_length_m"] * 1e3, 3),
                "scale_long": b["printed"]["scale_long"],
                "scale_short": b["printed"]["scale_short"],
            }
            for name, b in record["boards"].items()
        },
    }


def _retreat(path: Path) -> tuple[str, list[float], list[dict]]:
    """The arm, start pose (where it holds) and route back of a stopped run."""
    from r2s2r.real2sim.capture import js_motion

    session = json.loads((path / "session.json").read_text())
    where, hold = session.get("stopped_at"), session.get("hold") or {}
    if session.get("result") != "stopped" or not where or "q" not in hold:
        raise ValueError(f"{path} did not stop on a move with a held pose")
    start, route = js_motion.retreat_route(where, hold["q"])
    return where["arm"], start, route


def _recording_notes(args, plan: dict, mode: str) -> dict:
    from r2s2r.real2sim.calibration.recordings import sha256_file

    return {
        "source": "r2s2r piper run",
        "mode": mode,
        "plan_sha256": sha256_file(args.plan),
        "joints": plan.get("joints"),
        "targets": plan["params"].get("targets"),
    }


def _poses_from_check(path: Path, dof: int) -> dict[str, list[float]]:
    """Measured joint angles (rad) per arm from a `piper check` JSON report."""
    import math

    data = json.loads(path.read_text())
    out: dict[str, list[float]] = {}
    for side, info in data.get("arms", {}).items():
        pose = info.get("pose_deg")
        if pose is None:
            continue
        if len(pose) != dof:
            raise ValueError(f"{path}: {side} pose_deg has {len(pose)} joints, expected {dof}")
        out[side] = [math.radians(float(x)) for x in pose]
    if not out:
        raise ValueError(f"{path}: no arm pose_deg found")
    return out


def _home_targets(args) -> tuple[dict[str, list[float]], list | None]:
    """Home pose (rad) per arm and optional joint limits, from ``--plan`` or ``--station``."""
    import math

    from r2s2r.real2sim.capture import js_motion

    if args.plan is not None:
        plan = js_motion.load_tour(args.plan)
        targets = {side: list(plan["arms"][side]["start_rad"]) for side in args.arms}
        return targets, plan.get("limits_rad")
    station = json.loads(args.station.read_text())
    home = [math.radians(float(x)) for x in station["home_deg"]]
    return dict.fromkeys(args.arms, home), None


def _home(args) -> dict:
    from r2s2r.real2sim.capture import js_motion

    _check_backend(args)
    targets, limits = _home_targets(args)
    dof = len(next(iter(targets.values())))
    cfg = js_motion.MotionConfig(
        speed_percent=args.speed,
        hold_speed_percent=max(1, min(10, round(args.speed))),
    )
    if not args.live:
        from r2s2r.hardware.sim_arm import PIPER_LIMITS, FakeClock, SimArm

        clock = FakeClock()
        sim_limits = limits or PIPER_LIMITS
        if len(sim_limits) != dof:
            raise ValueError(f"Expected {dof} joint limits for simulated homing")
        starts = {side: list(targets.get(side, [0.0] * dof)) for side in ARMS}
        if args.from_check is not None:
            for side, q in _poses_from_check(args.from_check, dof).items():
                starts[side] = q
        routes = {
            side: js_motion.home_route(starts[side], targets[side], args.max_offset_deg)
            for side in args.arms
        }
        arms = {side: SimArm(clock, starts[side], limits=sim_limits) for side in ARMS}
        log = js_motion.RunLog(args.out)
        summary = js_motion.Executor(
            arms, cfg, log, clock=clock, sleep=clock.sleep, stop_file=args.stop_file
        ).run(None, args.arms, routes=routes)
        record = log.close({**summary, "mode": "dry_run", "home": True})
        return {
            "result": summary["result"],
            "reason": summary.get("reason"),
            "out": str(args.out),
            "log_complete": record["complete"],
        }
    if args.backend == "ros2":
        return _home_live_ros2(args, cfg, targets)
    from r2s2r.hardware.piper.direct.can_log import CanLog
    from r2s2r.hardware.piper.direct.js_arm import PiperJsArm
    from r2s2r.real2sim.capture.preflight import preflight

    if args.bindings is None:
        raise ValueError("--live needs --bindings")
    channels, _, adapters = _bindings(args.bindings)
    check = preflight(list(channels.values()), allow_light_sim_jobs=args.allow_light_sim_jobs)
    if not check["ok"]:
        return {"result": "refused", "problems": check["problems"]}
    log = js_motion.RunLog(args.out)
    arms, can = {}, None
    extra: dict = {"preflight": check, "mode": "live", "home": True, "can_adapters": adapters}
    summary = {"spec": js_motion.RUN_SPEC, "result": "refused", "reason": None}
    try:
        for side, channel in channels.items():
            arm = PiperJsArm(channel)
            arms[side] = arm
            extra.setdefault("arms_info", {})[side] = arm.connect()
        not_ready = [r for arm in arms.values() for r in arm.motion_ready()]
        if not_ready:
            extra["not_ready"] = not_ready
            summary["reason"] = "arms not ready"
            return {"result": "refused", "problems": not_ready}
        routes = {}
        for side in args.arms:
            sample = arms[side].read()
            if sample is None:
                summary["reason"] = f"{side}: no feedback"
                return {"result": "refused", "problems": [summary["reason"]]}
            routes[side] = js_motion.home_route(sample.q, targets[side], args.max_offset_deg)
        can = CanLog(list(channels.values()), args.out)
        can.start()
        summary = js_motion.Executor(arms, cfg, log, stop_file=args.stop_file).run(
            None, args.arms, routes=routes
        )
    finally:
        if can is not None:
            extra["can_log"] = can.stop()
        for arm in arms.values():
            arm.close()
        record = log.close({**summary, **extra})
    return {
        "result": summary["result"],
        "reason": summary.get("reason"),
        "out": str(args.out),
        "log_complete": record["complete"],
        "can_log_complete": extra.get("can_log", {}).get("complete"),
    }


def _run(args) -> dict:
    from r2s2r.real2sim.capture import js_motion

    plan = js_motion.load_tour(args.plan)
    cfg = js_motion.MotionConfig(
        speed_percent=args.speed,
        corner_jump_s=args.corner_jump_s,
        start_tolerance_deg=args.start_tolerance_deg,
    )
    sides, routes = list(args.arms), None
    if args.continuous and (args.probe or args.moves is not None or args.retreat is not None):
        raise ValueError("--continuous cannot be combined with --probe, --moves or --retreat")
    if args.from_check is not None and args.live:
        raise ValueError("--from-check is for dry runs only (live runs read the real arms)")
    _check_backend(args)
    if args.retreat is not None:
        side, start, route = _retreat(args.retreat)
        sides, routes = [side], {side: (start, route)}
    if args.capture_dir is not None:
        if args.probe or args.retreat is not None:
            raise ValueError("--capture-dir records a tour, not a probe or a retreat")
        if args.capture_dir.exists():
            raise ValueError(f"{args.capture_dir} exists; a recording goes to a new directory")
        if not args.live and args.urdf is None:
            raise ValueError("A dry run with --capture-dir needs --urdf for its synthetic cameras")
    if not args.live:
        return _run_dry(args, plan, cfg, sides, routes)
    if args.backend == "ros2":
        return _run_live_ros2(args, plan, cfg, sides, routes)
    return _run_live(args, plan, cfg, sides, routes)


def _run_dry(args, plan: dict, cfg, sides: list[str], routes: dict | None) -> dict:
    from r2s2r.hardware.sim_arm import PIPER_LIMITS, FakeClock, SimArm
    from r2s2r.real2sim.capture import js_motion

    clock = FakeClock()
    dof = len(plan.get("joints") or next(iter(plan["arms"].values()))["start_rad"])
    limits = plan.get("limits_rad") or PIPER_LIMITS
    if len(limits) != dof:
        raise ValueError(f"The plan has {dof} joints but no joint limits to simulate them with")
    # Both arms exist: the one not driven is watched while parked (at home if unplanned).
    starts = {side: plan["arms"].get(side, {}).get("start_rad", [0.0] * dof) for side in ARMS}
    if args.from_check is not None:
        for side, q in _poses_from_check(args.from_check, dof).items():
            starts[side] = q
    for side, (start, _) in (routes or {}).items():
        starts[side] = start  # a retreat starts where the stopped run held the arm
    arms = {side: SimArm(clock, starts[side], limits=limits) for side in ARMS}
    log = js_motion.RunLog(args.out)
    extra: dict = {"mode": "dry_run"}
    capture, summary = None, None
    if args.capture_dir is not None:
        capture, extra["board_precheck"] = _sim_capture(args, plan, arms, clock)
        if capture is None:
            summary = {"spec": js_motion.RUN_SPEC, "result": "refused"}
            summary["reason"] = "the front camera does not show the boards"
    if summary is None:
        summary = js_motion.Executor(
            arms,
            cfg,
            log,
            clock=clock,
            sleep=clock.sleep,
            stop_file=args.stop_file,
            capture=capture,
        ).run(plan, sides, args.moves, args.probe, routes, continuous=args.continuous)
    if capture is not None:
        extra["capture"] = capture.summary()
    record = log.close({**summary, **extra})
    return {
        "result": summary["result"],
        "reason": summary["reason"],
        "out": str(args.out),
        "log_complete": record["complete"],
        "capture": extra.get("capture"),
    }


def _sim_capture(args, plan: dict, arms: dict, clock):
    """Simulated cameras that see a synthetic board where the plan aims, the board precheck, and
    the recording (None when the precheck fails)."""
    from r2s2r.real2sim.calibration.charuco import BoardSet
    from r2s2r.real2sim.calibration.synthetic import SyntheticStation
    from r2s2r.real2sim.calibration.tour import Chain
    from r2s2r.real2sim.capture.capture import CaptureSession
    from r2s2r.real2sim.capture.sim_cameras import SimCameras

    boards = BoardSet.load(args.board)
    first = next(iter(boards.boards))
    aims = plan["params"].get("targets") or [{"board": None, "look_at": plan["params"]["look_at"]}]
    targets = {t["board"] or first: t["look_at"] for t in aims}
    unknown = [name for name in targets if name not in boards.boards]
    if unknown:
        raise ValueError(f"The plan aims at boards {unknown}, which {args.board} does not have")
    scene = SyntheticStation(Chain.load(args.urdf), args.station, boards, targets)

    def render(role: str):
        return scene.render(role, None if role == "front" else arms[role].q)

    cameras = SimCameras(scene.intrinsics(), render, clock)
    check = _board_precheck(
        cameras, args.out, args.board, args.frames, clock.sleep, _planned_boards(plan)
    )
    if not check["detected"]:
        return None, check
    notes = _recording_notes(args, plan, "dry_run: simulated arms and synthetic camera images")
    return CaptureSession(args.capture_dir, cameras, samples=args.frames, notes=notes), check


def _run_live(args, plan: dict, cfg, sides: list[str], routes: dict | None) -> dict:
    import time

    from r2s2r.hardware.piper.direct.can_log import CanLog
    from r2s2r.hardware.piper.direct.js_arm import PiperJsArm
    from r2s2r.real2sim.capture import js_motion
    from r2s2r.real2sim.capture.capture import CaptureSession
    from r2s2r.real2sim.capture.preflight import preflight

    if args.bindings is None:
        raise ValueError("--live needs --bindings")
    channels, serials, adapters = _bindings(args.bindings)
    if args.capture_dir is not None and not serials:
        raise ValueError("--capture-dir needs the cameras in --bindings")
    check = preflight(list(channels.values()), allow_light_sim_jobs=args.allow_light_sim_jobs)
    if not check["ok"]:
        return {"result": "refused", "problems": check["problems"]}
    log = js_motion.RunLog(args.out)
    arms, rig, can, capture = {}, None, None, None
    extra: dict = {"preflight": check, "mode": "live", "can_adapters": adapters}
    summary = {"spec": js_motion.RUN_SPEC, "result": "refused", "reason": None}
    try:
        for side, channel in channels.items():
            arm = PiperJsArm(channel)
            arms[side] = arm
            extra.setdefault("arms_info", {})[side] = arm.connect()
        not_ready = [r for arm in arms.values() for r in arm.motion_ready()]
        if not_ready:
            extra["not_ready"] = not_ready
            summary["reason"] = "arms not ready"
            return {"result": "refused", "problems": not_ready}
        can = CanLog(list(channels.values()), args.out)
        can.start()
        on_motion = None
        if serials:
            from r2s2r.hardware.piper.direct.cameras import CameraRig
            from r2s2r.real2sim.capture.live_view import viewer_command

            rig = CameraRig(serials)
            extra["cameras"] = rig.start()
            extra["camera_warmup"] = rig.warmup
            (args.out / "cameras.json").write_text(json.dumps(extra["cameras"], indent=2))
            if args.capture_dir is not None:
                extra["board_precheck"] = _board_precheck(
                    rig, args.out, args.board, args.frames, time.sleep, _planned_boards(plan)
                )
                if not extra["board_precheck"]["detected"]:
                    summary["reason"] = "the front camera does not show the boards"
                    return {"result": "refused", "problems": [summary["reason"]]}
                notes = _recording_notes(args, plan, "live")
                capture = CaptureSession(args.capture_dir, rig, samples=args.frames, notes=notes)
            if args.view and rig.viewer_capable:
                argv, env = viewer_command(f"PiPER calibration cameras: {args.out.name}")

                def on_motion(side, rig=rig, argv=argv, env=env):
                    rig.show(argv, env, f"{args.out.name}  {side} arm moving")

        executor = js_motion.Executor(
            arms, cfg, log, stop_file=args.stop_file, on_motion=on_motion, capture=capture
        )
        summary = executor.run(
            plan, sides, args.moves, args.probe, routes, continuous=args.continuous
        )
    finally:
        if capture is not None:
            extra["capture"] = capture.summary()
        if rig is not None:
            rig.close()
        if can is not None:
            extra["can_log"] = can.stop()
        for arm in arms.values():
            arm.close()
        record = log.close({**summary, **extra})
    return {
        "result": summary["result"],
        "reason": summary.get("reason"),
        "out": str(args.out),
        "log_complete": record["complete"],
        "can_log_complete": extra.get("can_log", {}).get("complete"),
        "capture": extra.get("capture"),
    }


def _check_backend(args) -> None:
    if args.backend == "ros2" and not args.live:
        raise ValueError(
            "--backend ros2 drives the station node: add --live (dry runs are simulated)"
        )


def _host_load(args) -> dict:
    """Simulator jobs and CPU load only: with --backend ros2 the station node legitimately holds
    the CAN interfaces and the cameras, which the direct preflight refuses."""
    import os

    from r2s2r.real2sim.capture import preflight

    gpu = preflight.gpu_jobs()
    load, cpus = os.getloadavg(), os.cpu_count() or 1
    problems, warnings = preflight.simulator_load(gpu, load[0], cpus, args.allow_light_sim_jobs)
    return {
        "ok": not problems,
        "problems": problems,
        "warnings": warnings,
        "gpu": gpu,
        "load_average": list(load),
        "cpus": cpus,
        "allow_light_sim_jobs": args.allow_light_sim_jobs,
    }


def _ros2_arms(args, link, extra: dict) -> tuple[dict, list[str]]:
    """Both followers through the station node; the reasons not to move, if any."""
    from r2s2r.hardware.piper.ros2.client import PiperRosArm

    arms = {}
    for side in ARMS:
        arm = PiperRosArm(link, side)
        arms[side] = arm
        extra.setdefault("arms_info", {})[side] = arm.connect()
    return arms, [r for arm in arms.values() for r in arm.motion_ready()]


def _home_live_ros2(args, cfg, targets: dict) -> dict:
    from r2s2r.hardware.piper.ros2.client import RosLink
    from r2s2r.real2sim.capture import js_motion

    check = _host_load(args)
    if not check["ok"]:
        return {"result": "refused", "problems": check["problems"]}
    log = js_motion.RunLog(args.out)
    link = RosLink(args.ros_namespace)
    arms: dict = {}
    extra: dict = {"preflight": check, "mode": "live", "backend": "ros2", "home": True}
    summary = {"spec": js_motion.RUN_SPEC, "result": "refused", "reason": None}
    try:
        arms, not_ready = _ros2_arms(args, link, extra)
        if not_ready:
            extra["not_ready"] = not_ready
            summary["reason"] = "arms not ready"
            return {"result": "refused", "problems": not_ready}
        routes = {}
        for side in args.arms:
            sample = arms[side].read()
            if sample is None:
                summary["reason"] = f"{side}: no feedback"
                return {"result": "refused", "problems": [summary["reason"]]}
            routes[side] = js_motion.home_route(sample.q, targets[side], args.max_offset_deg)
        summary = js_motion.Executor(arms, cfg, log, stop_file=args.stop_file).run(
            None, args.arms, routes=routes
        )
    finally:
        for arm in arms.values():
            arm.close()
        link.close()
        extra["ros2_publish_s_max"] = round(link.publish_s_max, 4)
        record = log.close({**summary, **extra})
    return {
        "result": summary["result"],
        "reason": summary.get("reason"),
        "out": str(args.out),
        "log_complete": record["complete"],
    }


def _run_live_ros2(args, plan: dict, cfg, sides: list[str], routes: dict | None) -> dict:
    import time

    from r2s2r.hardware.piper.ros2.client import UNPUBLISHED_DISTORTION, PiperRosCameras, RosLink
    from r2s2r.real2sim.capture import js_motion
    from r2s2r.real2sim.capture.capture import CaptureSession

    check = _host_load(args)
    if not check["ok"]:
        return {"result": "refused", "problems": check["problems"]}
    log = js_motion.RunLog(args.out)
    link = RosLink(args.ros_namespace)
    arms: dict = {}
    cameras, capture = None, None
    extra: dict = {"preflight": check, "mode": "live", "backend": "ros2"}
    summary = {"spec": js_motion.RUN_SPEC, "result": "refused", "reason": None}
    try:
        arms, not_ready = _ros2_arms(args, link, extra)
        if not_ready:
            extra["not_ready"] = not_ready
            summary["reason"] = "arms not ready"
            return {"result": "refused", "problems": not_ready}
        if args.capture_dir is not None:
            cameras = PiperRosCameras(link, prefix=args.camera_prefix)
            extra["cameras"] = cameras.start()
            (args.out / "cameras.json").write_text(json.dumps(extra["cameras"], indent=2))
            extra["board_precheck"] = _board_precheck(
                cameras, args.out, args.board, args.frames, time.sleep, _planned_boards(plan)
            )
            if not extra["board_precheck"]["detected"]:
                summary["reason"] = "the front camera does not show the boards"
                return {"result": "refused", "problems": [summary["reason"]]}
            notes = _recording_notes(args, plan, "live")
            notes["capture_backend"] = "ros2"
            assumed = sorted(
                role
                for role, c in extra["cameras"].items()
                if c["distortion"] == UNPUBLISHED_DISTORTION
            )
            if assumed:
                notes["distortion_assumed_zero"] = assumed
            capture = CaptureSession(args.capture_dir, cameras, samples=args.frames, notes=notes)
        if args.view:
            extra["view"] = "no live view with --backend ros2; watch the camera topics instead"
        executor = js_motion.Executor(arms, cfg, log, stop_file=args.stop_file, capture=capture)
        summary = executor.run(
            plan, sides, args.moves, args.probe, routes, continuous=args.continuous
        )
    finally:
        if capture is not None:
            extra["capture"] = capture.summary()
        if cameras is not None:
            cameras.close()
        for arm in arms.values():
            arm.close()
        link.close()
        extra["ros2_publish_s_max"] = round(link.publish_s_max, 4)
        record = log.close({**summary, **extra})
    return {
        "result": summary["result"],
        "reason": summary.get("reason"),
        "out": str(args.out),
        "log_complete": record["complete"],
        "capture": extra.get("capture"),
    }


def _urdf_audit(args) -> dict:
    from r2s2r.real2sim.calibration.validate import urdf_preflight

    packages = {k: Path(v) for k, v in (p.split("=", 1) for p in args.package)}
    return urdf_preflight(args.urdf, packages, args.recordings)


def _observe(args) -> dict:
    from collections import Counter

    from r2s2r.real2sim.calibration import charuco

    observations = charuco.observe(args.recordings, args.board)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(observations, indent=1))
    counts = Counter((v["camera"], v["kind"]) for v in observations["views"])
    by_camera: dict = {}
    for (camera, kind), n in sorted(counts.items()):
        by_camera.setdefault(camera, {})[kind] = n
    return {
        "observations": str(args.out),
        "boards": sorted({name for v in observations["views"] for name in v["corners"]}),
        "views": len(observations["views"]),
        "skipped": len(observations["skipped"]),
        "oblique": len(observations["oblique"]),
        "by_camera": by_camera,
    }


def _export_collect(args) -> dict:
    from r2s2r.real2sim.assembly.collect_robot import export_robot

    report = export_robot(
        args.calibration,
        args.urdf,
        args.collect_root,
        args.out,
        robot=args.robot,
        scene=args.scene,
        select=args.select,
    )
    (args.out / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return {"result": "completed", **report}


def _solve(args) -> dict:
    import platform
    from datetime import datetime, timezone

    import numpy as np

    from r2s2r.real2sim.calibration import charuco, extrinsics, validate
    from r2s2r.real2sim.calibration.tour import Chain, sha256_file

    observations = charuco.normalise(json.loads(args.observations.read_text()))
    chain = Chain.load(args.urdf)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    inputs = {
        "observations": {"path": str(args.observations), "sha256": sha256_file(args.observations)},
        "urdf": {"path": str(args.urdf), "sha256": sha256_file(args.urdf), "modified": False},
        "station": {"path": str(args.station), "sha256": sha256_file(args.station)},
        "boards_sha256": observations["boards_sha256"],
        "recordings": observations["recordings"],
        "software": {"python": platform.python_version(), "numpy": np.__version__},
    }
    models = {"rigid": extrinsics.calibrate(observations, chain, args.huber_px)}
    selection = None
    if args.compare_offsets:
        cv = extrinsics.cross_validate(observations, chain, args.huber_px)
        chosen = extrinsics.choose_offsets(cv)
        names = [extrinsics.joints_name(c) for c in extrinsics.offset_candidates(chain.dof)]
        selection = {
            "rule": f"per arm, the smallest of the nested candidates {names} whose 5-fold CV RMS "
            f"on the fit captures is within {extrinsics.SELECTION_TOLERANCE:.0%} of the best; "
            "holdout and repeat captures play no part",
            "use": extrinsics.USE["diagnostic"],
            "cv": cv,
            "chosen": {arm: extrinsics.joints_name(j) for arm, j in chosen.items()},
        }
        if any(chosen.values()):
            models["candidate"] = extrinsics.calibrate(observations, chain, args.huber_px, chosen)
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "spec": validate.REPORT_SPEC,
        "created_utc": created,
        "default": "rigid",
        "boards": list(models["rigid"].boards),
        "observations": {
            "views": len(observations["views"]),
            "skipped": len(observations["skipped"]),
            "min_corners": observations["min_corners"],
            "oblique": len(observations.get("oblique", [])),
            "max_incidence_deg": observations.get("max_incidence_deg"),
        },
        "models": {},
        "selection": selection,
        "cross_board": validate.cross_board(observations, chain, args.huber_px),
        "noise": validate.noise(observations),
        "inputs": inputs,
    }
    for name, cal in models.items():
        file = "calibration.json" if name == "rigid" else f"calibration_{name}.json"
        reprojection = validate.reprojection(cal, observations, chain)
        physical = validate.physical(cal, observations, args.station, chain)
        record = extrinsics.record(cal, observations, inputs)
        record["created_utc"] = created
        record["metrics"] = {
            "reprojection_rms_px": validate.summary(reprojection),
            "physical_within_review_limits": physical["all_within_review_limits"],
            "report": "report.json",
        }
        (args.out / file).write_text(json.dumps(record, indent=2))
        entry = {
            "calibration": file,
            "use": record["use"],
            "model": record["model"],
            "joint_offsets_deg": {
                arm: [round(float(np.degrees(x)), 4) for x in cal.arms[arm].offsets]
                for arm in extrinsics.ARMS
            },
            "summary": validate.summary(reprojection),
            "accuracy_mm": validate.accuracy_mm(cal, observations, chain),
            "reprojection": reprojection,
            "physical": physical,
        }
        if not args.no_overlays:
            entry["overlays"] = validate.overlays(
                cal, observations, chain, args.out / "overlays" / name
            )
        report["models"][name] = entry
    packages = {
        name: str(Path(folder).resolve())
        for name, folder in (p.split("=", 1) for p in args.package)
    }
    report["urdf_self_check"] = validate.urdf_self_check(
        models["rigid"],
        observations,
        args.urdf,
        chain,
        None if args.no_overlays else args.out / "overlays" / "rigid",
        packages=packages or None,
    )
    report["verdict"] = validate.verdict(report)
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    (args.out / "report.md").write_text(validate.markdown(report))
    return {
        "out": str(args.out),
        "default": "calibration.json",
        "status": report["verdict"]["status"],
        "boards": report["boards"],
        "rms_px": {name: m["summary"] for name, m in report["models"].items()},
        "wrist_holdout_mm": {
            name: {arm: m["accuracy_mm"][arm]["holdout"] for arm in extrinsics.ARMS}
            for name, m in report["models"].items()
        },
        "cross_board": {
            board: arms if "error" in arms else {arm: a["shift"] for arm, a in arms.items()}
            for board, arms in report["cross_board"].items()
        },
        "physical_within_review_limits": {
            name: m["physical"]["all_within_review_limits"] for name, m in report["models"].items()
        },
        "out_of_review_limits": report["verdict"]["out_of_review_limits"],
        "warnings": report["verdict"]["warnings"],
        "recommendations": report["verdict"]["recommendations"],
        "urdf_self_check": {
            "distal_max_z_from_wrist_mm": report["urdf_self_check"]["distal_max_z_from_wrist_mm"],
            "arms": report["urdf_self_check"]["arms"],
        },
        "chosen_offsets": None if selection is None else selection["chosen"],
    }
