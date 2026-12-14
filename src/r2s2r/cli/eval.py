"""Closed-loop policy evaluation in the collection simulation (`r2s2r eval launch|policy|summary`).

`summary` runs in any Python with r2s2r installed. `launch` and `policy` start Isaac Sim, so they
run in Isaac Lab's Python through `tools/collect/isaac.sh`:

    tools/collect/isaac.sh -m r2s2r.cli eval launch --model MODEL.json --layouts LAYOUTS \
        --gpus 0,1 --per-gpu 3
    r2s2r eval summary --out runs/eval/<task>/<model name>

The logic is in r2s2r.eval; this module only hands the arguments over, importing it lazily.
"""

from __future__ import annotations

import argparse


def add_parser(commands) -> None:
    parser = commands.add_parser(
        "eval",
        help="closed-loop policy evaluation in the collection simulation (launch|policy|summary)",
        add_help=False,
    )
    parser.add_argument("eval_args", nargs=argparse.REMAINDER)
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    return main(args.eval_args)


def main(argv: list[str] | None = None) -> int:
    from r2s2r.eval.run import main as evaluate

    return int(evaluate(argv) or 0)
