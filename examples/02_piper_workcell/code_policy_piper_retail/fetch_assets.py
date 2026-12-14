"""Fetch the retail example's external inputs and verify them against assets.sha256.

For the public MuJoCo example, use prepare_public.py. For the original experiment,
supply a local folder with the models and metadata:

    python fetch_assets.py /path/to/piper-retail-assets     # copy, then check
    PIPER_RETAIL_ASSET_SOURCE=/path/to/piper-retail-assets python fetch_assets.py
    python fetch_assets.py --check                           # only check the files in place

Use --group models for the mesh and product pack alone. Use --group metadata with a
local folder or --hub with a dataset ID and revision for the two metadata files.
Only listed files are copied. Each is checked before copying and again in place.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = HERE / "assets.sha256"
DEST = HERE / "assets"
ENV = "PIPER_RETAIL_ASSET_SOURCE"
METADATA = ("items_catalog.json", "cases_220_dev.json")
METADATA_DIR = "metadata/piper_retail/V1.0"


def expected() -> dict[str, str]:
    """Each line of assets.sha256 is `<sha256>  <path relative to assets/>`, as sha256sum writes it."""
    entries = {}
    for number, line in enumerate(LOCK.read_text(encoding="utf-8").splitlines(), start=1):
        digest, separator, rel = line.partition("  ")
        if (
            not separator
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or rel in entries
            or not rel
            or Path(rel).is_absolute()
            or ".." in Path(rel).parts
        ):
            sys.exit(f"{LOCK.name} line {number} is malformed: {line!r}")
        entries[rel] = digest
    if not entries:
        sys.exit(f"{LOCK.name} is empty")
    return entries


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def problems(base: Path, entries: dict[str, str]) -> list[str]:
    found = []
    for rel, digest in entries.items():
        path = base / rel
        if not path.is_file():
            found.append(f"missing: {rel}")
        elif sha256(path) != digest:
            found.append(f"content differs: {rel}")
    return found


def report(found: list[str], message: str) -> None:
    for line in found[:20]:
        print(line)
    if len(found) > 20:
        print(f"... and {len(found) - 20} more")
    sys.exit(message)


def copy_verified(source: Path, dest: Path, entries: dict[str, str]) -> None:
    """Check the whole group before installing any file, then verify each staged copy."""
    found = problems(source, entries)
    if found:
        report(
            found,
            f"{source} is not a complete asset folder: {len(found)} files missing or different",
        )
    for rel, digest in entries.items():
        target = dest / rel
        if target.is_file() and sha256(target) == digest:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".fetch-", dir=target.parent) as staging:
            partial = Path(staging) / target.name
            shutil.copyfile(source / rel, partial)
            if sha256(partial) != digest:
                sys.exit(f"staged copy differs: {rel}")
            partial.replace(target)


def fetch_metadata(
    hub: str, dataset: str, revision: str, dest: Path, entries: dict[str, str]
) -> None:
    """Use the operator's authenticated CLI to stage only the two pinned files."""
    files = [f"{METADATA_DIR}/{name}" for name in METADATA]
    with tempfile.TemporaryDirectory(prefix="piper-retail-") as cache:
        if hub == "hf":
            command = [
                "hf",
                "download",
                dataset,
                *files,
                "--repo-type",
                "dataset",
                "--local-dir",
                cache,
            ]
        else:
            command = ["modelscope", "download", "--dataset", dataset, *files, "--local_dir", cache]
        try:
            subprocess.run([*command, "--revision", revision], check=True)
        except FileNotFoundError:
            sys.exit(f"{hub} CLI not found. Use --group metadata with a local folder instead.")
        except subprocess.CalledProcessError as exc:
            sys.exit(f"{hub} download failed with exit code {exc.returncode}")
        copy_verified(Path(cache) / METADATA_DIR, dest, entries)


def main(argv: list[str] | None = None, dest: Path = DEST) -> None:
    parser = argparse.ArgumentParser(description="fetch and verify the retail example inputs")
    parser.add_argument(
        "source",
        nargs="?",
        help=f"dataset ID for --hub, or local folder (default: ${ENV})",
    )
    parser.add_argument("--group", choices=("all", "models", "metadata"))
    parser.add_argument(
        "--hub", choices=("hf", "modelscope"), help="fetch only the two metadata files"
    )
    parser.add_argument("--revision", help="dataset revision for --hub")
    parser.add_argument("--check", action="store_true", help="only check the files in place")
    args = parser.parse_args(argv)
    group = args.group or ("metadata" if args.hub else "all")
    entries = expected()
    if group == "metadata":
        if not set(METADATA) <= entries.keys():
            parser.error("missing retail metadata checksums")
        entries = {name: entries[name] for name in METADATA}
    elif group == "models":
        entries = {name: digest for name, digest in entries.items() if name not in METADATA}
    if args.hub:
        if args.check or group != "metadata" or not args.source or not args.revision:
            parser.error("--hub requires a dataset ID and --revision and only fetches metadata")
        if args.source.startswith("-") or args.revision.startswith("-"):
            parser.error("dataset ID and revision cannot start with '-'")
        fetch_metadata(args.hub, args.source, args.revision, dest, entries)
    elif args.revision:
        parser.error("--revision requires --hub")
    elif not args.check:
        source = args.source or os.environ.get(ENV)
        if not source:
            parser.error(f"no asset source: give a folder as an argument or set {ENV}")
        copy_verified(Path(source).expanduser().resolve(), dest, entries)
    found = problems(dest, entries)
    if found:
        report(
            found,
            f"{len(found)} asset files missing or different; see the README for how to get them",
        )
    print(f"{len(entries)} asset files match {LOCK.name}")


if __name__ == "__main__":
    main()
