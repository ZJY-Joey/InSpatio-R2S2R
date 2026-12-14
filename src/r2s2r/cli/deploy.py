"""`r2s2r deploy <command>`: check and run the robot station.

`check` hands its arguments to `r2s2r.deploy.station.station_check:main`, `run` to
`r2s2r.deploy.station.run:main`. Both keep their own parsers and output.
"""

from __future__ import annotations

import argparse
import importlib

COMMANDS = {
    "check": ("r2s2r.deploy.station.station_check", "check the station before a run"),
    "run": ("r2s2r.deploy.station.run", "start the station runtime"),
}


def add_parser(commands) -> None:
    parser = commands.add_parser(
        "deploy", help="check and run the robot station (check | run)", add_help=False
    )
    parser.add_argument("deploy_args", nargs=argparse.REMAINDER)
    parser.set_defaults(handler=run)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="r2s2r deploy")
    parser.add_argument(
        "command",
        choices=sorted(COMMANDS),
        help="; ".join(f"{k}: {v[1]}" for k, v in COMMANDS.items()),
    )
    parser.add_argument("args", nargs=argparse.REMAINDER)
    parsed = parser.parse_args(argv)
    # Imported here: the station runtime pulls in ROS 2 and robot dependencies.
    result = importlib.import_module(COMMANDS[parsed.command][0]).main(parsed.args)
    return int(result or 0)


def run(args: argparse.Namespace) -> int:
    return main(args.deploy_args)
