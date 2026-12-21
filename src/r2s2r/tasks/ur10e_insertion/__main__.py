"""Standalone UR10e stages using a prepared external station and the 5.1 runtime."""

import argparse
import logging
import sys
from pathlib import Path

from r2s2r.tasks.ur10e_insertion.task_cfg import Station


def main() -> None:
    """Run one deterministic stage per interpreter; module arguments precede Kit options."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stage",
        choices=[
            "extract",
            "plan",
            "physics",
            "audit",
            "preview",
            "render",
            "export",
            "check",
        ],
    )
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--visibility", choices=["strict", "global"], default="strict")
    parser.add_argument("--gpu", type=int, default=0)
    args, kit = parser.parse_known_args()
    if kit and args.stage not in ("physics", "preview", "render"):
        parser.error("Unknown options: " + " ".join(kit))
    logging.basicConfig(level=logging.INFO)
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled to keep audit checks active")
    station = Station(args.workspace)
    if args.stage == "extract":
        from r2s2r.tasks.ur10e_insertion.extract import extract

        extract(station)
        return
    if args.run is None:
        parser.error("--run is required")
    root = (station.root / args.run).resolve()
    if not root.is_relative_to(station.root) or root == station.root:
        parser.error("--run must be a subdirectory of the workspace")
    station.check()
    if args.stage != "plan":
        station.verify_plan(root)
    if args.stage == "plan":
        from r2s2r.tasks.ur10e_insertion.expert import run

        run(station, root, args.count, args.visibility, args.seed)
    elif args.stage in ("physics", "preview", "render"):
        from r2s2r.tasks.ur10e_insertion.worker import run

        sys.argv = [sys.argv[0], *kit]
        run(station, root, args.stage, args.gpu)
    elif args.stage == "audit":
        from r2s2r.tasks.ur10e_insertion.audit import run
        from r2s2r.tasks.ur10e_insertion.visibility import measure

        run(station, root)
        measure(station, root)
    elif args.stage == "export":
        from r2s2r.tasks.ur10e_insertion.export import run

        run(station, root)
    else:
        from r2s2r.tasks.ur10e_insertion.verify import verify

        verify(station, root)


if __name__ == "__main__":
    main()
