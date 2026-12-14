"""Install upstream projects from pinned commits plus this repository's patches.

AGENTS.md rule 14: upstream frameworks (such as StarVLA and Isaac Lab) are never copied into this repository. Their
commits are pinned in requirements/upstreams.yaml, and our changes that are not merged upstream yet
are carried as patches in requirements/patches/<name>-<NNNN>-<topic>.patch.

Run from the repository root:

    python tools/upstreams.py list               # the pinned upstreams and their patches
    python tools/upstreams.py prepare starvla    # check out, patch and verify the source
    python tools/upstreams.py install starvla    # prepare, then `pip install --editable` it

The source goes to .cache/upstreams/<name> unless --dest is given. `prepare` fetches the pinned
commit, applies the patches in file-name order and compares the Git tree of the result with the
entry's `tree`, so a wrong, missing or partly applied patch stops the run before anything is
installed. An existing source directory is reused only while it is still exactly that tree with no
other edits and no added files (byte code, the metadata of an editable install and what its own
ignore rules name do not count); otherwise the run stops and leaves the directory alone. The
script needs Git and the standard library; it reads requirements/upstreams.yaml with PyYAML when
PyYAML is installed.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "requirements/upstreams.yaml"
PATCH_DIR = ROOT / "requirements/patches"
CACHE_DIR = ROOT / ".cache/upstreams"

FIELDS = ("name", "repo", "branch", "commit", "tree")
NAME = re.compile(r"^[a-z][a-z0-9_]*$")
OBJECT_ID = re.compile(r"^[0-9a-f]{40}$")
SIMPLE_YAML_ITEM = re.compile(r'^  - ([a-z_]+): "([^"]*)"$')
SIMPLE_YAML_FIELD = re.compile(r'^    ([a-z_]+): "([^"]*)"$')
# The checkout keeps the bytes of the pinned commit whatever the user's line-ending settings are.
GIT = ("git", "-c", "core.autocrlf=false", "-c", "advice.detachedHead=false")
# `git ls-files --others` options: files that are neither tracked nor ignored, nor left behind by
# importing or installing the source.
ADDED_FILES = ("--exclude-standard", "--exclude=__pycache__/", "--exclude=*.egg-info/")


class UpstreamError(Exception):
    """An upstream cannot be prepared exactly as recorded; the message says why."""


@dataclass(frozen=True)
class Upstream:
    """One entry of requirements/upstreams.yaml."""

    name: str
    repo: str
    branch: str
    commit: str
    tree: str

    def patches(self, patch_dir: Path = PATCH_DIR) -> list[Path]:
        """This upstream's patches in the order they apply."""
        pattern = re.compile(rf"^{self.name}-\d{{4}}-[a-z0-9][a-z0-9-]*\.patch$")
        found = sorted(patch_dir.glob(f"{self.name}-*.patch"))
        for path in found:
            if not pattern.match(path.name):
                raise UpstreamError(
                    f"{path.name}: patches are named {self.name}-<NNNN>-<topic>.patch"
                )
        return found


def parse_simple_yaml(text: str) -> list[dict[str, str]]:
    """Strict fallback parser for upstreams.yaml when PyYAML is not installed."""
    entries: list[dict[str, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#") or line == "upstreams:":
            continue
        if match := SIMPLE_YAML_ITEM.match(line):
            entries.append({match[1]: match[2]})
        elif (match := SIMPLE_YAML_FIELD.match(line)) and entries:
            entries[-1][match[1]] = match[2]
        else:
            raise UpstreamError(f"upstreams.yaml:{number}: unsupported syntax here; install PyYAML")
    return entries


def load(manifest: Path = MANIFEST) -> dict[str, Upstream]:
    """The entries of upstreams.yaml by name, each with full commit and tree ids."""
    text = manifest.read_text(encoding="utf-8")
    try:
        import yaml
    except ImportError:
        entries = parse_simple_yaml(text)
    else:
        entries = list((yaml.safe_load(text) or {}).get("upstreams") or [])
    upstreams: dict[str, Upstream] = {}
    for index, entry in enumerate(entries, start=1):
        label = entry.get("name") or f"entry {index}"
        missing = [field for field in FIELDS if not entry.get(field)]
        if missing:
            raise UpstreamError(f"{manifest.name}: {label}: missing {', '.join(missing)}")
        values = {field: str(entry[field]) for field in FIELDS}
        if not NAME.match(values["name"]) or values["name"] in upstreams:
            raise UpstreamError(f"{manifest.name}: {label}: names are unique snake_case words")
        for field in ("commit", "tree"):
            if not OBJECT_ID.match(values[field]):
                raise UpstreamError(f"{manifest.name}: {label}: {field} must be a full 40-digit id")
        upstreams[values["name"]] = Upstream(**values)
    return upstreams


def git(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run git in `cwd`; with `check`, a failure becomes an UpstreamError with git's message."""
    result = subprocess.run([*GIT, *args], cwd=cwd, capture_output=True, text=True, check=False)
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise UpstreamError(f"git {' '.join(args)} failed in {cwd}: {detail}")
    return result


def fetch(upstream: Upstream, source: Path) -> None:
    """Keep the pin and its parent for attribution. Fall back to a full fetch if needed."""
    by_commit = ("fetch", "--quiet", "--depth=2", "origin", upstream.commit)
    if git(*by_commit, cwd=source, check=False).returncode:
        git("fetch", "--quiet", "origin", cwd=source)
    if git("cat-file", "-e", f"{upstream.commit}^{{commit}}", cwd=source, check=False).returncode:
        raise UpstreamError(f"{upstream.repo} has no commit {upstream.commit}")


def problem_with(upstream: Upstream, source: Path) -> str | None:
    """Why `source` is not the pinned commit with exactly the recorded tree, or None."""
    if not (source / ".git").is_dir():
        return "is not a Git checkout"
    found = git("rev-parse", "HEAD", cwd=source, check=False)
    head = found.stdout.strip()
    if found.returncode and "dubious ownership" in found.stderr:
        # A checkout copied from another machine or made by another user.
        return (
            "belongs to another user, so Git refuses to read it (make it yours, or see "
            "`git config safe.directory`)"
        )
    if head != upstream.commit:
        return f"is at {head or 'no commit'}, not at the pinned {upstream.commit}"
    tree = git("write-tree", cwd=source, check=False).stdout.strip()
    if tree != upstream.tree:
        return f"holds tree {tree or '(none)'}, not the recorded {upstream.tree}"
    if git("diff", "--quiet", "--no-ext-diff", cwd=source, check=False).returncode:
        return "has edits beyond the patches"
    # An added file is not in the index, so the tree and the diff above do not see it; an added
    # module still changes what an editable install runs. Importing the source and installing it
    # leave byte code and *.egg-info behind: those are not additions.
    listing = git("ls-files", "--others", "-z", *ADDED_FILES, cwd=source, check=False)
    if listing.returncode:
        return "cannot be checked for added files"
    added = [name for name in listing.stdout.split("\0") if name]
    if added:
        shown = ", ".join(added[:5]) + (", ..." if len(added) > 5 else "")
        return f"holds files that are not in the pinned tree: {shown}"
    return None


def prepare(upstream: Upstream, dest: Path, patch_dir: Path = PATCH_DIR) -> str:
    """Make `dest` the pinned commit with the patches applied; returns "prepared" or "reused"."""
    if shutil.which("git") is None:
        raise UpstreamError("git is not installed")
    patches = upstream.patches(patch_dir)
    if dest.exists():
        problem = problem_with(upstream, dest)
        if problem:
            raise UpstreamError(f"{dest} {problem}; move it away and run again")
        return "reused"
    dest.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{dest.name}-", dir=dest.parent))
    try:
        git("init", "--quiet", cwd=work)
        git("remote", "add", "origin", upstream.repo, cwd=work)
        fetch(upstream, work)
        git("checkout", "--quiet", "--detach", upstream.commit, cwd=work)
        for patch in patches:
            git("apply", "--index", "--whitespace=nowarn", str(patch), cwd=work)
        tree = git("write-tree", cwd=work).stdout.strip()
        if tree != upstream.tree:
            raise UpstreamError(
                f"{upstream.commit[:12]} with {len(patches)} patch(es) hashes to tree {tree}, but "
                f"upstreams.yaml records {upstream.tree}; record the new tree only if the patches "
                "changed on purpose"
            )
        work.rename(dest)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return "prepared"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pinned upstreams with this repository's patches.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="the pinned upstreams and their patches")
    for command, text in (
        ("prepare", "check out the pinned commit, apply the patches and verify the result"),
        ("install", "prepare, then install the source with `pip install --editable`"),
    ):
        sub = commands.add_parser(command, help=text)
        sub.add_argument("name", help="an entry of requirements/upstreams.yaml")
        sub.add_argument(
            "--dest", type=Path, help="source directory (default .cache/upstreams/NAME)"
        )
    args = parser.parse_args(argv)

    try:
        upstreams = load()
        if args.command == "list":
            for upstream in upstreams.values():
                names = ", ".join(path.name for path in upstream.patches()) or "no patches"
                pin = f"{upstream.repo} {upstream.branch} @ {upstream.commit[:12]}"
                print(f"{upstream.name}: {pin}; {names}")
            return 0
        if args.name not in upstreams:
            raise UpstreamError(f"no upstream {args.name!r} in {MANIFEST.name}")
        upstream = upstreams[args.name]
        dest = (args.dest or CACHE_DIR / upstream.name).resolve()
        status = prepare(upstream, dest)
        count = len(upstream.patches())
    except UpstreamError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{upstream.name}: {status} {dest} ({upstream.commit[:12]} + {count} patch(es))")
    if args.command == "prepare":
        return 0
    command = [sys.executable, "-m", "pip", "install", "--editable", str(dest)]
    print("running:", " ".join(command))
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
