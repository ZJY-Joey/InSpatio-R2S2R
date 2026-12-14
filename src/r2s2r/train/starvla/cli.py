"""StarVLA training on dual-PiPER LeRobot v2.1 data (route A: π0.5, eager inference).

    r2s2r train starvla view   DATASET VIEW_ROOT
    r2s2r train starvla train  --dataset DATASET --view-root VIEW_ROOT \
        --config-yaml CONFIG [--num-processes N] [--accelerate-config FILE] [--dry-run] \
        [--num-machines M --machine-rank R --main-process-ip IP --main-process-port PORT] \
        [-- --trainer.max_train_steps 1000 ...]
    r2s2r train starvla export SOURCE [--steps final|latest|all|N,N,...] [--to FOLDER] \
        [--model-id ID] [--hash] [--for-sharing]

``view`` builds the whitelisted local view (``r2s2r.train.starvla.view``). ``train`` builds the
view, then runs ``accelerate launch -m r2s2r.train.starvla.entry`` with the view as StarVLA's
``data_root_dir``, the dual-PiPER data mix and its chunk length (``HORIZON_KEYS``); arguments
after ``--`` go to StarVLA's trainer. Without ``--accelerate-config`` the run uses DeepSpeed with
StarVLA's own settings (``deepspeed_config``), as StarVLA's training scripts do. For several
machines, run the same command on each of them with its own ``--machine-rank``; ``--num-processes``
is the total over all machines, and the view root must be on storage that all of them share.
``export`` writes policy packages (``r2s2r.train.starvla.export``): SOURCE is a checkpoint file, a
run folder (``--steps`` picks its checkpoints; default ``final``) or, with ``--hash``, a package
that gets its weights' SHA-256. StarVLA must be installed
(``python tools/upstreams.py install starvla``).
"""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import subprocess
import sys
from pathlib import Path

from r2s2r.policies.starvla import data_config

# The chunk length of the data config, under each name a StarVLA framework reads it by (at the
# pinned commit): π0 and π0.5 read framework.action_horizon, ACT reads framework.chunk_size, and
# the frameworks with an action_model section (QwenPI, QwenOFT, ...) read
# framework.action_model.action_horizon. A framework does not look at the other names. A model
# built with another length raises no error in training: StarVLA pads the chunks of the data with
# zeros (π0.5) or keeps only their last steps, and the trained policy then outputs those steps.
HORIZON_KEYS = (
    "framework.action_horizon",
    "framework.chunk_size",
    "framework.action_model.action_horizon",
)


# StarVLA's DeepSpeed settings (ZeRO stage 2, bf16), relative to the installed starVLA package.
DEEPSPEED_CONFIG = "config/deepseeds/ds_config.yaml"


def deepspeed_config() -> Path:
    """The DeepSpeed settings file of the installed StarVLA. StarVLA is located, not imported."""
    try:
        spec = importlib.util.find_spec("starVLA")
    except (ImportError, ValueError):
        spec = None
    for folder in (spec.submodule_search_locations or []) if spec else []:
        path = Path(folder) / DEEPSPEED_CONFIG
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"cannot find StarVLA's {DEEPSPEED_CONFIG}: install StarVLA "
        "(python tools/upstreams.py install starvla) or pass --accelerate-config"
    )


def train_command(
    view_root: Path,
    config_yaml: Path,
    *,
    num_processes: int = 1,
    accelerate_config: Path | None = None,
    deepspeed: Path | None = None,
    num_machines: int = 1,
    machine_rank: int = 0,
    main_process_ip: str | None = None,
    main_process_port: int | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    """The ``accelerate launch`` command of one training run, on one machine of ``num_machines``.

    StarVLA's trainer always builds a DeepSpeed plugin, so the launcher must set DeepSpeed up:
    either ``accelerate_config`` does, or the command names the DeepSpeed settings file
    ``deepspeed`` itself. The multi-node launcher is ``standard`` (every machine starts its own
    processes); accelerate's default, pdsh, starts them over ssh from one machine instead.
    """
    command = ["accelerate", "launch", "--num_processes", str(num_processes)]
    if num_machines > 1:
        command += ["--num_machines", str(num_machines), "--machine_rank", str(machine_rank)]
        command += ["--main_process_ip", str(main_process_ip), "--same_network"]
    if main_process_port is not None:
        command += ["--main_process_port", str(main_process_port)]
    if accelerate_config is not None:
        command += ["--config_file", str(accelerate_config)]
    elif deepspeed is not None:
        command += ["--use_deepspeed", "--deepspeed_config_file", str(deepspeed)]
    if num_machines > 1 or accelerate_config is None:
        command += ["--deepspeed_multinode_launcher", "standard"]
    command += ["-m", "r2s2r.train.starvla.entry", "--config_yaml", str(config_yaml)]
    command += ["--datasets.vla_data.data_root_dir", str(view_root)]
    command += ["--datasets.vla_data.data_mix", data_config.ROBOT_TYPE]
    for key in HORIZON_KEYS:
        command += [f"--{key}", str(data_config.ACTION_HORIZON)]
    return command + list(extra or [])


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        extra = argv[argv.index("--") + 1 :]
        argv = argv[: argv.index("--")]
    parser = argparse.ArgumentParser(
        prog="r2s2r train starvla", description=__doc__.splitlines()[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    view = commands.add_parser("view", help="build the local view of a dataset")
    view.add_argument("dataset", type=Path)
    view.add_argument("view_root", type=Path)
    train = commands.add_parser("train", help="build the view and start StarVLA training")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--view-root", type=Path, required=True)
    train.add_argument("--config-yaml", type=Path, required=True)
    train.add_argument("--num-processes", type=int, default=1)
    train.add_argument(
        "--accelerate-config",
        type=Path,
        help="an accelerate config file; default: DeepSpeed with StarVLA's own settings",
    )
    train.add_argument(
        "--num-machines", type=int, default=1, help="machines of the run; each runs this command"
    )
    train.add_argument(
        "--machine-rank", type=int, default=0, help="this machine: 0 is the main one"
    )
    train.add_argument("--main-process-ip", help="address of machine 0, reachable from the others")
    train.add_argument("--main-process-port", type=int, help="a free port on machine 0")
    train.add_argument("--dry-run", action="store_true", help="print the command, do not run it")
    export = commands.add_parser(
        "export",
        help="write policy packages from the checkpoints of a run",
        description="Write a policy package for each chosen checkpoint, into <run>.packages/ "
        "next to the run, named <run>-s<step> or <run>-final. A package already there for the "
        "same checkpoint is kept.",
    )
    export.add_argument(
        "source",
        type=Path,
        help="a checkpoint file, a training run folder, or (with --hash) a package",
    )
    export.add_argument(
        "--steps",
        help="checkpoints of a run folder: final (default), latest, all, or step numbers "
        "such as 2199,4398 (add final to include the final model)",
    )
    export.add_argument(
        "--to", type=Path, help="the folder the packages go into; default <run>.packages"
    )
    export.add_argument(
        "--model-id",
        help="the name the card and the server's handshake give the policy, for a single "
        "package; default the package's folder name",
    )
    export.add_argument(
        "--for-sharing",
        action="store_true",
        help="prepare one checkpoint for review in a new --to/--model-id folder, with a "
        "digest and minimal serving metadata. Supply any required tokenizer separately.",
    )
    export.add_argument(
        "--hash",
        action="store_true",
        help="record the SHA-256 of the weights in the card (reads all of them); needed before "
        "a package is shared or registered",
    )
    args = parser.parse_args(argv)

    if args.command == "view":
        from r2s2r.train.starvla.view import build_view

        sys.stdout.write(f"{build_view(args.dataset, args.view_root)}\n")
        return 0
    if args.command == "export":
        from r2s2r.train.starvla.export import export

        try:
            results = export(
                args.source,
                steps=args.steps,
                to=args.to,
                model_id=args.model_id,
                digest=args.hash,
                for_sharing=args.for_sharing,
            )
        except (ValueError, FileNotFoundError, FileExistsError) as error:
            parser.exit(2, f"r2s2r train starvla export: error: {error}\n")
        for result in results:
            weights = result.weights or "-"
            sys.stdout.write(f"{result.action:<9} {weights:<9} {result.package}\n")
        if any(result.digest is None for result in results):
            sys.stdout.write(
                "The weights of these packages carry no SHA-256 and are not checked when served; "
                "run the same command with --hash before a package is shared or registered.\n"
            )
        return 0
    from r2s2r.train.starvla.view import build_view

    if args.num_machines < 1 or args.num_processes % args.num_machines:
        parser.error("--num-processes is the total and must be a multiple of --num-machines")
    if not 0 <= args.machine_rank < args.num_machines:
        parser.error("--machine-rank must be between 0 and --num-machines - 1")
    if args.main_process_port is not None and not 1 <= args.main_process_port <= 65535:
        # accelerate offers 0 for "any free port", but the training processes then get port 0
        # to connect to and wait forever.
        parser.error("--main-process-port must be between 1 and 65535")
    if args.num_machines > 1 and not (args.main_process_ip and args.main_process_port):
        parser.error("several machines need --main-process-ip and --main-process-port")
    deepspeed = None
    if args.accelerate_config is None:
        try:
            deepspeed = deepspeed_config()
        except FileNotFoundError as error:
            parser.error(str(error))
    build_view(args.dataset, args.view_root)
    command = train_command(
        args.view_root.resolve(),
        args.config_yaml.resolve(),
        num_processes=args.num_processes,
        accelerate_config=args.accelerate_config,
        deepspeed=deepspeed,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        main_process_ip=args.main_process_ip,
        main_process_port=args.main_process_port,
        extra=extra,
    )
    sys.stdout.write(shlex.join(command) + "\n")
    if args.dry_run:
        return 0
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
