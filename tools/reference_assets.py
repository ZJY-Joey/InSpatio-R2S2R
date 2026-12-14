"""Verify or install reference robot and retail descriptions from a local directory."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests/reference_assets.sha256"
GROUPS = {"robots": ".urdf", "retail": ".xml"}


def entries(group: str) -> dict[Path, str]:
    """Read sha256sum records with paths relative to a repository or matching source tree."""
    files = {}
    for number, line in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines(), 1):
        digest, _, name = line.partition("  ")
        path = Path(name)
        if (
            not re.fullmatch(r"[a-f0-9]{64}", digest)
            or path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != name
            or path.suffix not in GROUPS.values()
            or path in files
        ):
            raise ValueError(f"Invalid reference asset at {MANIFEST.name} line {number}")
        files[path] = digest
    selected = {path: digest for path, digest in files.items() if path.suffix == GROUPS[group]}
    if not selected:
        raise ValueError(f"No {group} entries in {MANIFEST.name}")
    return selected


def verify(root: Path, files: dict[Path, str]) -> None:
    """Check the whole group before installing anything."""
    for path, digest in files.items():
        file = root / path
        if not file.is_file():
            raise FileNotFoundError(f"Missing {file}. See manifests/README.md for setup.")
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {file}")


def install(source: Path, files: dict[Path, str]) -> None:
    verify(source, files)
    pending = []
    for path in files:
        target = ROOT / path
        if target.resolve() != target:
            raise ValueError(f"Refusing to install through a symlink: {target}")
        if target.exists():
            verify(ROOT, {path: files[path]})
        else:
            pending.append(path)
    for path in pending:
        data = (source / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != files[path]:
            raise ValueError(f"Source changed during installation: {path}")
        target = ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Verify installed files.")
    copy = commands.add_parser("install", help="Install missing files without replacing originals.")
    copy.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Local source directory with repository-relative paths.",
    )
    for command in (check, copy):
        command.add_argument("--group", choices=GROUPS, required=True)
    args = parser.parse_args(argv)
    try:
        files = entries(args.group)
        if args.command == "install":
            install(args.source.expanduser().resolve(), files)
        verify(ROOT, files)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{len(files)} {args.group} files match {MANIFEST.name}")


if __name__ == "__main__":
    main()
