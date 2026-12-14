"""`r2s2r dataset <command>`: check a collected LeRobot dataset before training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Report keys that, when present and false, mark a dataset as invalid (exit status 1).
FAILURE_KEYS = ("ok", "valid", "passed")


def add_parser(commands) -> None:
    parser = commands.add_parser(
        "dataset", help="validate a LeRobot dataset (collect -> train hand-off)", add_help=False
    )
    parser.add_argument("dataset_args", nargs=argparse.REMAINDER)
    parser.set_defaults(handler=run)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="r2s2r dataset")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser(
        "validate", help="check a LeRobot dataset folder and print a JSON report"
    )
    validate.add_argument("dataset_dir", type=Path, help="root of the LeRobot dataset")
    args = parser.parse_args(argv)
    # Imported here so that `r2s2r --help` stays light.
    from r2s2r.datasets.inspect import validate_dataset

    try:
        report = validate_dataset(args.dataset_dir)
    except (ValueError, OSError) as error:
        report = {"ok": False, "error": str(error)}
    sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n")
    failed = any(key in report and not report[key] for key in FAILURE_KEYS)
    return 1 if failed else 0


def run(args: argparse.Namespace) -> int:
    return main(args.dataset_args)
