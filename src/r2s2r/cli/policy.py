"""`r2s2r code-policy <command>`: the code-as-policy harness."""

from __future__ import annotations

import argparse


def add_parser(commands) -> None:
    parser = commands.add_parser(
        "code-policy",
        help="develop, evaluate, gate and freeze a code policy in MuJoCo",
        add_help=False,
    )
    parser.add_argument("policy_args", nargs=argparse.REMAINDER)
    parser.set_defaults(handler=run)


def main(argv: list[str]) -> int:
    # Imported here so that `r2s2r --help` stays light.
    from r2s2r.code_policy import commands

    return commands.main(argv)


def run(args: argparse.Namespace) -> int:
    return main(args.policy_args)
