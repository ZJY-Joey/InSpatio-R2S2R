"""CLI wiring for a single asset, from measurements to engineering delivery."""

from __future__ import annotations

import os
from pathlib import Path


def _author(args):
    from r2s2r.real2sim.assembly import reconstruction

    return args.operation(reconstruction, args)


def _measure(args):
    from r2s2r.real2sim.capture import product_measurements

    if args.measurement == "capture":
        return product_measurements.capture(args.plan)
    return product_measurements.ply(args.scan, args.selection)


def _launcher(args):
    launcher = args.isaac_python or os.environ.get("R2S2R_ISAAC_PYTHON")
    if not launcher:
        raise ValueError("provide --isaac-python or R2S2R_ISAAC_PYTHON")
    return launcher


def _station(args):
    from r2s2r.real2sim.qc import reconstruction

    launch = {
        "out": args.out,
        "isaac_python": _launcher(args),
        "allow_busy_gpu": args.allow_busy_gpu,
    }
    if args.station == "impact":
        return reconstruction.impact(scene=args.scene, assets=args.assets, **launch)
    if args.station == "local":
        return reconstruction.local(
            asset_id=args.asset_id,
            usd=args.usd,
            workcell=args.workcell,
            container=args.container,
            **launch,
        )
    return reconstruction.appearance(
        asset_id=args.asset_id, model=args.model, usd=args.usd, front_yaw=args.front_yaw, **launch
    )


def _submit(args):
    from r2s2r.real2sim.qc import reconstruction

    return reconstruction.submit(
        args.job, args.usd, args.local, args.appearance, args.review, args.impact
    )


def _deliver(args):
    if args.job is not None:
        from r2s2r.real2sim.qc.reconstruction import deliver_approved

        return deliver_approved(args.job, args.source, args.destination, args.root)
    from r2s2r.real2sim.qc.reconstruction_usd import publish

    return publish(args.source, args.destination, args.root)


def _engineer(args):
    from r2s2r.real2sim.qc.reconstruction import engineer

    return engineer(
        args.job, args.base, args.visual_prim, args.out, _launcher(args), args.allow_busy_gpu
    )


def _check_colliders(args):
    from r2s2r.real2sim.qc.reconstruction_usd import collider_budget

    return collider_budget(args.base.resolve(strict=True), visual_prim=args.visual_prim)


def _status(args):
    from r2s2r.real2sim.qc.reconstruction import status

    return status(args.job)


def _board_revision(args):
    from r2s2r.real2sim.assembly import design_revision

    if args.reconstruction_command == "retry-design":
        return design_revision.retry(args.job, args.review)
    return design_revision.calibrate(args.job, args.edits)


def add_parser(world):
    parser = world.add_parser("reconstruct", help="reconstruct and review a single product")
    actions = parser.add_subparsers(dest="reconstruction_command", required=True)

    measure = actions.add_parser("measure", help="derive source-supported object dimensions")
    measures = measure.add_subparsers(dest="measurement", required=True)
    capture = measures.add_parser("capture", help="resolve measured or inferred axes from a plan")
    capture.add_argument("plan", type=Path)
    scan = measures.add_parser("ply", help="measure a reviewed selection of point cloud vertices")
    scan.add_argument("scan", type=Path)
    scan.add_argument("selection", type=Path)
    measure.set_defaults(handler=_measure)

    prepare = actions.add_parser("prepare", help="freeze an asset brief and its source evidence")
    prepare.add_argument("brief", type=Path)
    prepare.add_argument("job", type=Path)
    prepare.set_defaults(handler=_author, operation=lambda api, a: api.prepare(a.brief, a.job))

    def job_action(name, help_text, operation):
        command = actions.add_parser(name, help=help_text)
        command.add_argument("job", type=Path)
        command.set_defaults(handler=_author, operation=operation)
        return command

    status = actions.add_parser(
        "status", help="inspect authoring checkpoints and recorded submission"
    )
    status.add_argument("job", type=Path)
    status.set_defaults(handler=_status)
    job_action(
        "image-request",
        "export the prompt and ordered images",
        lambda api, a: api.image_request(a.job),
    )
    retry = actions.add_parser("retry-design", help="open the budgeted full-board correction")
    retry.add_argument("job", type=Path)
    retry.add_argument("--review", type=Path, help="a reviewer finding bound to the source board")
    retry.set_defaults(handler=_board_revision)
    calibration = actions.add_parser(
        "calibrate-design", help="correct view crops on a registered board"
    )
    calibration.add_argument("job", type=Path)
    calibration.add_argument("edits", type=Path)
    calibration.set_defaults(handler=_board_revision)
    design = job_action(
        "register-design",
        "record an image call and its board",
        lambda api, a: api.register_design(a.job, a.call_id, a.arguments, a.board),
    )
    design.add_argument("call_id")
    design.add_argument("arguments", type=Path)
    design.add_argument("board", type=Path)
    approval = job_action(
        "approve-design",
        "record the human decision on this exact board",
        lambda api, a: api.approve_design(a.job, a.approval),
    )
    approval.add_argument("approval", type=Path)
    modeler = job_action(
        "modeler",
        "dispatch the approved board or record a modeling start",
        lambda api, a: api.modeler(a.job, a.receipt),
    )
    modeler.add_argument("--receipt", type=Path)
    job_action(
        "preflight",
        "check the frozen dimensions and modeling inputs",
        lambda api, a: api.preflight(a.job),
    )
    whitebox = job_action(
        "whitebox",
        "render the untextured model in Blender",
        lambda api, a: api.whitebox(a.job, a.model, a.blender),
    )
    review = job_action(
        "accept-whitebox",
        "record a review of the frozen whitebox views",
        lambda api, a: api.accept_whitebox(a.job, a.review),
    )
    review.add_argument("review", type=Path)
    material = job_action(
        "material",
        "render the colored model against the accepted geometry",
        lambda api, a: api.material(a.job, a.model, a.blender),
    )
    for command in (whitebox, material):
        command.add_argument("model", type=Path)
        command.add_argument("--blender", default=os.environ.get("BLENDER_BIN", "blender"))

    station = actions.add_parser("station", help="exercise candidate assets in Isaac Sim")
    stations = station.add_subparsers(dest="station", required=True)
    local = stations.add_parser("local", help="run placement, drop and angular-response trials")
    local.add_argument("--workcell", type=Path, required=True)
    local.add_argument("--container", action="store_true")
    appearance = stations.add_parser("appearance", help="render matching views of the GLB and USD")
    appearance.add_argument("--model", type=Path, required=True)
    appearance.add_argument("--front-yaw", type=float, default=0.0, help="front azimuth in degrees")
    for command in (local, appearance):
        command.add_argument("--asset-id", required=True)
        command.add_argument("--usd", type=Path, required=True)
    impact = stations.add_parser("impact", help="simulate a frozen impact scene")
    impact.add_argument("--scene", type=Path, required=True)
    impact.add_argument("--assets", type=Path, required=True)
    check = actions.add_parser("check-colliders", help="check the physics base before GPU dispatch")
    check.set_defaults(handler=_check_colliders)
    engineer = actions.add_parser("engineer", help="fit the approved model to a rigid physics base")
    engineer.add_argument("job", type=Path)
    for command in (engineer, check):
        command.add_argument("base", type=Path)
        command.add_argument(
            "visual_prim", help="dedicated visual prim to replace on the physics base"
        )
    engineer.set_defaults(handler=_engineer)
    for command in (local, appearance, impact, engineer):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--isaac-python", type=Path, help="Isaac Sim's Python launcher")
        command.add_argument("--allow-busy-gpu", action="store_true")
    station.set_defaults(handler=_station)
    submit = actions.add_parser(
        "submit", help="verify the model, native receipts and appearance review"
    )
    submit.add_argument("job", type=Path)
    for option in ("usd", "local", "appearance", "review"):
        submit.add_argument(f"--{option}", type=Path, required=True)
    submit.add_argument("--impact", type=Path)
    submit.set_defaults(handler=_submit)
    delivery = actions.add_parser("deliver", help="collect an engineering asset and its resources")
    formats = delivery.add_subparsers(required=True)
    usd = formats.add_parser("usd", help="publish a portable USD and verify its composed scene")
    usd.add_argument("source", type=Path)
    usd.add_argument("destination", type=Path)
    usd.add_argument(
        "--job", type=Path, help="require the exact USD and resources accepted for this order"
    )
    usd.add_argument(
        "--root", type=Path, help="common source root of the USD and its local resources"
    )
    usd.set_defaults(handler=_deliver)
