"""Command-line entry point `r2s2r`.

`r2s2r piper`, `r2s2r world` and `r2s2r assets` print one JSON report on stdout per command.
Other commands hand their arguments to their own parsers and keep their own output. Every command imports its
module lazily, so `r2s2r --help` needs no heavy dependency.
"""

from __future__ import annotations

import argparse
import json
import sys

from r2s2r import __version__
from r2s2r.cli import collect, dataset, deploy, policy, serve, train
from r2s2r.cli import eval as evaluate

LOOP = """\
Workflow
  1  Real2Sim           piper                        calibrate the station
                        world                        assemble and check a world
                        assets                       fetch, verify or convert object packages
  2  Collect & Dataset  collect                      generate expert episodes
                        dataset validate             validate a LeRobot dataset
  3  Train (GPU)        train starvla                view | train | export
  3' Code-as-Policy     code-policy                  develop and evaluate in MuJoCo
  4  Serve (GPU)        serve starvla                run a policy server
     Evaluate (sim)     eval launch | policy | summary  closed-loop success rates in Isaac Lab
  5  Deploy (station)   deploy check | deploy run     check or start the station (no torch)

`r2s2r <command> --help` shows the options of a command.
"""

# Commands that parse everything after their name themselves, including their own --help.
PASSTHROUGH = {
    "collect": collect.main,
    "dataset": dataset.main,
    "train": train.main,
    "serve": serve.main,
    "eval": evaluate.main,
    "deploy": deploy.main,
    "code-policy": policy.main,
}


def build_parser() -> argparse.ArgumentParser:
    from r2s2r.cli import assets, piper, world

    parser = argparse.ArgumentParser(
        prog="r2s2r",
        description="Real2Sim2Real: calibrate, collect, train, serve and deploy a robot policy.",
        epilog=LOOP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    piper.add_parser(commands)
    world.add_parser(commands)
    assets.add_parser(commands)
    collect.add_parser(commands)
    dataset.add_parser(commands)
    train.add_parser(commands)
    policy.add_parser(commands)
    serve.add_parser(commands)
    evaluate.add_parser(commands)
    deploy.add_parser(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] and argv[0] in PASSTHROUGH:
        return int(PASSTHROUGH[argv[0]](argv[1:]) or 0)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in PASSTHROUGH:
        return int(args.handler(args) or 0)
    try:
        result = args.handler(args)
    except (ValueError, KeyError, OSError, ImportError, IndexError, TypeError) as error:
        parser.exit(2, f"r2s2r: {error}\n")
    sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
