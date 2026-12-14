"""Fetch the asset data of the collection pipeline and check it against assets.sha256.

For the bundled PiPER workcell and public objects, use stage_paper_objects.py.
For the original collection bundle, supply the asset source:

    COLLECT2_ASSET_SOURCE=/path/to/asset-checkout python3 tools/collect/fetch_assets.py
    python3 tools/collect/fetch_assets.py --check      # only check the files already in place

A local asset source is a checkout at SOURCE_COMMIT with its
Git LFS files pulled. It can also be a git URL: the script fetches assets/ of that commit into a
temporary folder and pulls its LFS files, which needs Git LFS and access to that repository. The
asset source is supplied by the operator. Only the files listed in
assets.sha256 (next to this script) are copied, never a .py file; every file is checked in the
source before copying and again after.

The data goes to R2S2R_ASSET_ROOT, or to ~/.cache/r2s2r/collect2-assets when it is unset (the
default of r2s2r.simulators.isaac.assets.registry and tools/collect/isaac.sh).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

LOCK = Path(__file__).resolve().with_name("assets.sha256")
DEST = Path(
    os.environ.get("R2S2R_ASSET_ROOT") or Path.home() / ".cache/r2s2r/collect2-assets"
).expanduser()
SOURCE_COMMIT = "231c7516c18613ecaa391339c5cdb36438e45d0f"
ENV = "COLLECT2_ASSET_SOURCE"


def expected() -> dict[str, str]:
    """Each line of assets.sha256 is `<sha256>  <path relative to the asset root>`, as sha256sum
    writes it."""
    entries = {}
    for number, line in enumerate(LOCK.read_text(encoding="utf-8").splitlines(), start=1):
        digest, separator, rel = line.partition("  ")
        if not separator or len(digest) != 64 or not rel.startswith("assets/"):
            sys.exit(f"{LOCK.name} line {number} is malformed: {line!r}")
        entries[rel] = digest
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


def git(*args: str, cwd: Path, skip_smudge: bool = True) -> None:
    env = dict(os.environ)
    if skip_smudge:
        env["GIT_LFS_SKIP_SMUDGE"] = "1"  # LFS files come at the end, in one git lfs pull
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True)


def clone(url: str, into: Path) -> Path:
    """Fetch only assets/ of SOURCE_COMMIT: shallow by commit id, or every branch when the server
    refuses that."""
    git("init", "--quiet", cwd=into)
    # Without this the final `git lfs pull` leaves pointer files on machines where `git lfs
    # install` was never run globally, and the copy fails as an incomplete checkout
    git("lfs", "install", "--local", cwd=into)
    git("remote", "add", "origin", url, cwd=into)
    try:
        git(
            "fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT, cwd=into
        )
    except subprocess.CalledProcessError:
        git("fetch", "--quiet", "--filter=blob:none", "origin", cwd=into)
    git("sparse-checkout", "set", "--no-cone", "/assets/", cwd=into)
    git("checkout", "--quiet", "--detach", SOURCE_COMMIT, cwd=into)
    git("lfs", "pull", "--include=assets/**", cwd=into, skip_smudge=False)
    return into


def copy(source: Path, entries: dict[str, str]) -> None:
    found = problems(source, entries)
    if found:
        report(
            found,
            f"the private source is not a complete checkout of {SOURCE_COMMIT[:7]} (pull its LFS "
            f"files first): {len(found)} files missing or different",
        )
    for rel in entries:
        target = DEST / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        shutil.copyfile(source / rel, partial)
        partial.replace(target)
    print(f"copied {len(entries)} files to {DEST}")


def main() -> None:
    parser = argparse.ArgumentParser(description="fetch the collection asset data and check it")
    parser.add_argument(
        "source",
        nargs="?",
        default=os.environ.get(ENV),
        help=f"private source: a git URL, or a checkout with its LFS files pulled; default ${ENV}",
    )
    parser.add_argument("--check", action="store_true", help="only check the files in place")
    args = parser.parse_args()
    entries = expected()
    if not args.check:
        if not args.source:
            parser.error(f"no private source: give it as an argument or set {ENV}")
        directory = Path(args.source).expanduser()
        if directory.is_dir():
            if directory.resolve() != DEST.resolve():
                copy(directory.resolve(), entries)
        else:
            with tempfile.TemporaryDirectory(prefix="collect2-assets-") as temporary:
                copy(clone(args.source, Path(temporary)), entries)
    found = problems(DEST, entries)
    if found:
        report(found, f"{len(found)} of {len(entries)} files in {DEST} are missing or differ")
    print(f"all {len(entries)} files in {DEST} match {LOCK.name}")


if __name__ == "__main__":
    main()
