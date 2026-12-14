"""Select public object packages by ID or subset without importing a simulator."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from r2s2r import __version__

if TYPE_CHECKING:
    from r2s2r.real2sim.importers.object_packages import Selection

_SUBSETS = {
    "paper": {"train_id": 22, "simulation_ood": 10},
    "train": {"train_id": 22},
    "ood": {"simulation_ood": 10},
}


def subset_defaults(subset: str, ids: list[str] | None = None) -> tuple[Selection, Path]:
    """Give each selection its own directory, independent of ID order."""
    base = Path.home() / "r2s2r-data" / __version__
    if subset == "ids":
        from r2s2r.real2sim.importers.object_packages import OBJECT_ID

        if not ids or any(not OBJECT_ID.fullmatch(name) for name in ids):
            raise ValueError("Expected object IDs such as obj_000767")
        unique = frozenset(ids)
        if len(unique) != len(ids):
            raise ValueError("Duplicate object IDs")
        key = hashlib.sha256(",".join(sorted(unique)).encode()).hexdigest()[:16]
        return unique, base / (ids[0] if len(ids) == 1 else f"ids-{key}")
    if subset == "all":
        return "all", base / subset
    if subset not in _SUBSETS:
        raise ValueError(f"Unknown object subset: {subset}")
    return _SUBSETS[subset].copy(), base / subset


def add_parser(commands) -> None:
    parser = commands.add_parser(
        "assets",
        help="fetch, verify or convert public object packages",
        epilog="Fetch and verify default to the 32 paper objects. Conversion runs offline.",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    convert = actions.add_parser(
        "convert",
        help="convert verified USD objects into MuJoCo packages",
        epilog="For a selection from an existing paper download, use --subset paper --ids obj_000022.",
    )
    convert.add_argument("--target", choices=("mujoco",), default="mujoco")
    convert.add_argument("--root", type=Path, help="existing download directory")
    convert.add_argument("--out", type=Path, required=True, help="new directory outside Git")
    convert.add_argument(
        "--subset", choices=(*_SUBSETS, "all"), help="named subset originally downloaded"
    )
    convert.add_argument(
        "--ids",
        nargs="+",
        action="extend",
        metavar="ID",
        help="object IDs to convert (default: entire subset)",
    )
    convert.set_defaults(handler=_convert)
    for action in ("fetch", "verify"):
        cmd = actions.add_parser(
            action,
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "Examples\n"
                "  r2s2r assets fetch                         # Hugging Face, all 32 paper objects\n"
                "  r2s2r assets fetch --ids obj_000767 obj_000578\n"
                "  r2s2r assets fetch --subset all            # entire catalog\n"
                "  r2s2r assets fetch --source ms --ids obj_000767\n"
                "  r2s2r assets fetch --source local --local-dir /path/to/dataset"
                if action == "fetch"
                else "Repeat the fetch selection, e.g. r2s2r assets verify --ids obj_000767 obj_000578"
            ),
        )
        cmd.add_argument(
            "--root",
            type=Path,
            help=f"dedicated directory (default: ~/r2s2r-data/{__version__}/<selection>)",
        )
        choice = cmd.add_mutually_exclusive_group()
        choice.add_argument(
            "--subset",
            choices=(*_SUBSETS, "all"),
            help="paper (default, 32), train (22), ood (10) or all (entire catalog)",
        )
        choice.add_argument(
            "--ids", nargs="+", action="extend", metavar="ID", help="select individual object IDs"
        )
        cmd.add_argument(
            "--catalog-sha256",
            "--manifest-sha256",
            help="trusted SHA-256 of metadata/objects.parquet (default: registered release)",
        )
        if action == "fetch":
            cmd.add_argument(
                "--source",
                choices=("hf", "modelscope", "ms", "local"),
                default="hf",
                help="Hugging Face (default), ModelScope (ms) or a local mirror",
            )
            cmd.add_argument("--local-dir", type=Path, help="dataset mirror for --source local")
            cmd.add_argument(
                "--revision",
                help="40-character dataset commit, checked against the registered catalog unless overridden",
            )
        else:
            cmd.set_defaults(source=None, revision=None)
        cmd.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> dict:
    from r2s2r.real2sim.importers import object_packages

    # Apply the default after parsing so explicit --subset paper conflicts with --ids.
    subset = "ids" if args.ids is not None else (args.subset or "paper")
    selection, default_root = subset_defaults(subset, args.ids)
    source = "modelscope" if args.source == "ms" else args.source
    if args.action == "fetch" and args.local_dir is not None and source != "local":
        raise ValueError("--local-dir requires --source local")
    root = (args.root or default_root).expanduser().absolute()
    # An existing destination is always verified in place, even if the local mirror is gone.
    catalog_root = args.local_dir if source == "local" and not root.exists() else root
    digest, revision = object_packages.resolve_pins(
        args.catalog_sha256, source=source, revision=args.revision, root=catalog_root
    )
    if args.action == "fetch":
        count = object_packages.fetch(
            root,
            selection,
            digest,
            source=source,
            local_dir=args.local_dir,
            revision=revision,
        )
    else:
        count = object_packages.verify(root, selection, digest)
    return {
        "root": str(root),
        "subset": subset,
        **({"ids": sorted(args.ids)} if args.ids else {}),
        "verified_objects": count,
        "catalog_sha256": digest,
        "manifest_sha256": digest,  # Preserve the original CLI response key.
    }


def _convert(args: argparse.Namespace) -> dict:
    from r2s2r.real2sim.assembly.mujoco_catalog import convert_objects

    subset = args.subset or ("ids" if args.ids else "paper")
    selection, default_root = subset_defaults(subset, args.ids)
    return convert_objects(
        args.root or default_root,
        selection,
        args.out,
        ids=args.ids,
    )
