"""Command line of the simulation data-collection pipeline (`r2s2r collect <command>`).

`status`, `finalize` and `clean` run in any Python with r2s2r installed. `plan` reads the task
config, which imports Isaac Lab, and `physics` and `render` start the Isaac Sim app, so these
three run in Isaac Lab's Python through `tools/collect/isaac.sh`, which also sets
`R2S2R_ASSET_ROOT`:

    tools/collect/isaac.sh -m r2s2r.cli.collect plan    --run runs/demo \
        --task pick_place_basket_train --count 20
    tools/collect/isaac.sh -m r2s2r.cli.collect physics --run runs/demo [--shard 0/4] \
        [--expert module:function] [--cameras]
    tools/collect/isaac.sh -m r2s2r.cli.collect render  --run runs/demo [--shard 0/2]
    r2s2r collect finalize --run runs/demo   # writes output/demo
    r2s2r collect status   --run runs/demo
    r2s2r collect clean    --run runs/demo   # after checking the dataset: delete run videos
                                             # that are already in it

`python -m r2s2r.cli collect ...` is the same as `r2s2r collect ...`.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

DATASET_ROOT = Path("output")  # Without --dataset, finalize writes output/<run folder name>
KIT_ROOT_HELP = (
    "put this process's Kit caches, configuration and logs in this folder (no spaces in the path); "
    "without it they go into the Isaac Sim installation, shared by every process; give each "
    "parallel process its own folder"
)


def parse_shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    return int(index), int(count)


def expert_wants_cameras(run_dir: Path, expert_entry: str | None) -> bool:
    """Whether the expert of this physics stage declares ``needs_cameras``.

    This must be known before the simulation app starts, so nothing that uses the simulator is
    imported here: the expert entry comes from the command line or the collection plan, and the
    task config is not loaded.
    """
    from r2s2r.collect.experts.context import load_entry, wants_cameras
    from r2s2r.collect.pipeline.store import RunStore

    entry = expert_entry or RunStore(run_dir).plan().get("config", {}).get("expert")
    if not entry:
        raise ValueError(
            f"the collection plan of {run_dir} records no default expert; "
            "pass --expert module:function"
        )
    return wants_cameras(load_entry(entry))


def add_parser(commands) -> None:
    parser = commands.add_parser(
        "collect",
        help="collect expert episodes in Isaac Lab (plan|physics|render|finalize|status|clean)",
        add_help=False,
    )
    parser.add_argument("collect_args", nargs=argparse.REMAINDER)
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    return main(args.collect_args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="r2s2r collect", description="simulation data collection")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help_text):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument(
            "--run", type=Path, required=True, help="folder of this collection run, e.g. runs/demo"
        )
        return sub

    sub = command("plan", "write the episode list")
    sub.add_argument("--task", required=True)
    sub.add_argument("--count", type=int, required=True)
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument(
        "--only",
        nargs="*",
        default=[],
        metavar="KEY=V1,V2",
        help="restrict a variation to the given values",
    )

    sub = command("physics", "physics stage: run the expert in simulation, no rendering by default")
    sub.add_argument("--shard", type=parse_shard, default=(0, 1), metavar="i/n")
    sub.add_argument("--expert", help="override the task's default expert, as module:function")
    sub.add_argument(
        "--cameras",
        action="store_true",
        help=(
            "force the three cameras on. Not needed when the expert declares needs_cameras; "
            "with cameras on, the physics stage takes about 1.8x as long even without images"
        ),
    )
    sub.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="maximum failed executions per spec (each failure tries a new layout)",
    )
    sub.add_argument(
        "--max-layout-rejections",
        type=int,
        default=20,
        help=(
            "maximum layouts per spec the expert may reject as infeasible "
            "(LayoutInfeasible; not counted as failed executions)"
        ),
    )
    sub.add_argument("--limit", type=int, help="maximum number of episodes")
    sub.add_argument("--retry-failed", action="store_true", help="retry failed entries")
    sub.add_argument("--kit-root", type=Path, help=KIT_ROOT_HELP)

    sub = command("render", "render stage: replay successful trajectories for three cameras")
    sub.add_argument("--shard", type=parse_shard, default=(0, 1), metavar="i/n")
    sub.add_argument("--limit", type=int)
    sub.add_argument(
        "--retry-failed", action="store_true", help="re-render entries that failed acceptance"
    )
    sub.add_argument("--kit-root", type=Path, help=KIT_ROOT_HELP)

    sub = command("finalize", "collect accepted episodes into a LeRobot dataset")
    sub.add_argument(
        "--dataset", type=Path, help=f"dataset output folder; default {DATASET_ROOT}/<run name>"
    )

    command("status", "progress and failure reasons per stage")

    sub = command(
        "clean",
        "delete run videos already in the dataset; trajectories stay and can be re-rendered",
    )
    sub.add_argument(
        "--dataset",
        type=Path,
        help=f"dataset to compare with; default {DATASET_ROOT}/<run name>",
    )
    sub.add_argument("--dry-run", action="store_true", help="only list what would be deleted")
    args = parser.parse_args(argv)

    if args.command == "plan":
        from r2s2r.collect.pipeline.plan import plan
        from r2s2r.tasks.registry import get_task

        plan(args.run, get_task(args.task), args.count, args.seed, args.only)
    elif args.command == "status":
        from r2s2r.collect.pipeline.status import status

        status(args.run)
    elif args.command == "clean":
        from r2s2r.collect.pipeline.clean import clean

        clean(args.run, args.dataset or DATASET_ROOT / args.run.name, args.dry_run)
    elif args.command == "finalize":
        from r2s2r.collect.pipeline.finalize import finalize

        finalize(args.run, args.dataset or DATASET_ROOT / args.run.name)
    else:
        # These two stages start the simulation app first; modules using the simulator come after.
        from isaaclab.app import AppLauncher

        # Cameras are fixed when the app starts. Physics stage: forced on the command line, or the
        # expert declares that it needs images.
        cameras = (
            args.command == "render" or args.cameras or expert_wants_cameras(args.run, args.expert)
        )
        # Kit writes its collider and shader caches into the Isaac Sim installation by default,
        # shared by every process; --kit-root gives this process its own copy.
        launch = {"kit_args": f"--portable-root {args.kit_root.resolve()}"} if args.kit_root else {}
        app = AppLauncher(enable_cameras=True, **launch) if cameras else AppLauncher(**launch)
        try:
            # The entry point looks the task up by name and hands it to the pipeline; the pipeline
            # itself never imports tasks.
            from r2s2r.collect.pipeline.store import RunStore
            from r2s2r.tasks.registry import get_task

            task_cls = get_task(RunStore(args.run).plan()["task"])
            if args.command == "physics":
                from r2s2r.collect.pipeline.physics import run

                run(
                    args.run,
                    task_cls,
                    args.shard,
                    args.expert,
                    args.max_attempts,
                    args.limit,
                    args.retry_failed,
                    cameras,
                    args.max_layout_rejections,
                )
            else:
                from r2s2r.collect.pipeline.render import run

                run(args.run, task_cls, args.shard, args.limit, args.retry_failed)
        except BaseException:
            # Closing the simulation app ends the process before the exception is printed, so print
            # it first and exit with a non-zero status.
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        app.app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
