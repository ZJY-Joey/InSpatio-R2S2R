"""Dispatch training commands to the selected policy family."""

from __future__ import annotations

import argparse


def add_parser(commands) -> None:
    parser = commands.add_parser(
        "train", help="prepare data, train and export a policy", add_help=False
    )
    parser.add_argument("args", nargs=argparse.REMAINDER)
    parser.set_defaults(handler=lambda args: main(args.args))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="r2s2r train")
    parser.add_argument("policy", choices=("starvla",), help="policy family")
    parser.parse_args(argv[:1])

    from r2s2r.train.starvla.cli import main as starvla_main

    return int(starvla_main(argv[1:]) or 0)
