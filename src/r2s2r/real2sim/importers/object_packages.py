"""Import selected object ZIPs from a digest-pinned dataset into a separate directory."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, Literal
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from r2s2r import __version__

# Named paper splits specify exact counts. Only an explicit "all" selects every row.
Selection = dict[str, int] | frozenset[str] | Literal["all"]
OBJECT_ID = re.compile(r"obj_[0-9]{6}")
DOWNLOAD_BATCH = 64
PRODUCTS = Path("assets/objects/products")
CATALOG = "metadata/objects.parquet"
MAX_PACKAGE_BYTES = 512 * 1024 * 1024
MIRRORS = {"hf": ("huggingface", "inspatio/R2S2R"), "modelscope": ("modelscope", "InSpatio/R2S2R")}
# Only trust the registry next to the source checkout, never the current directory or download.
_SOURCE = Path(__file__).resolve().parents[3]
RELEASE_FILE = (
    _SOURCE.parent / "manifests" / "paper_objects.json" if _SOURCE.name == "src" else None
)


def resolve_pins(
    digest: str | None,
    *,
    source: str | None = None,
    revision: str | None = None,
    root: Path | None = None,
) -> tuple[str, str | None]:
    """Pin hub requests to one mirror. Offline, match the catalog against the registered hashes."""
    hub = source in MIRRORS
    if hub and digest is not None and revision is None:
        raise ValueError("A custom --catalog-sha256 requires --revision for hub downloads")
    if not hub and revision is not None:
        raise ValueError("Only hub imports accept --revision")
    if revision is not None and not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected a full lowercase dataset commit SHA")
    if digest is not None:
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Expected a lowercase catalog SHA-256")
        return digest, revision

    flags = "--revision and --catalog-sha256" if hub else "--catalog-sha256"
    hint = f"Use {flags} from the publisher or see manifests/README.md"
    if RELEASE_FILE is None or not RELEASE_FILE.is_file():
        raise ValueError(f"No bundled object release for {__version__}. {hint}")
    entry = json.loads(RELEASE_FILE.read_text(encoding="utf-8"))
    if (
        not isinstance(entry, dict)
        or entry.get("id") != "asset/paper-objects"
        or entry.get("kind") != "asset"
        or entry.get("version") != __version__
        or entry.get("path") != CATALOG
    ):
        raise ValueError(f"Unexpected object release for {__version__}. {hint}")
    hashes = entry.get("sha256")
    if not isinstance(hashes, dict):
        raise ValueError(f"No catalog hashes registered for {__version__}. {hint}")
    if not hub and root is not None:
        root = root.expanduser()
        catalog = root / CATALOG
        if (
            root.is_symlink()
            or catalog.parent.is_symlink()
            or catalog.is_symlink()
            or not catalog.is_file()
        ):
            raise ValueError(f"Expected a regular catalog file: {catalog}")
        with catalog.open("rb") as stream:
            actual = _digest(stream)
        for key, repo in MIRRORS.values():
            if entry.get(key) == repo and hashes.get(key) == actual:
                return actual, None
        raise ValueError(f"SHA-256 mismatch: {catalog}. {hint}")

    key, repo = MIRRORS[source] if source in MIRRORS else MIRRORS["hf"]
    digest = hashes.get(key)
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError(f"No valid {key} catalog SHA-256 registered for {__version__}. {hint}")
    if hub:
        if revision is None:
            revisions = entry.get("revision")
            revision = revisions.get(key) if isinstance(revisions, dict) else None
        if (
            entry.get(key) != repo
            or not isinstance(revision, str)
            or not re.fullmatch("[0-9a-f]{40}", revision)
        ):
            if source == "modelscope":
                hint = "Use --source hf or supply --revision with a verified ModelScope commit."
            raise ValueError(f"No pinned {source} revision for {repo} at {__version__}. {hint}")
    return digest, revision


def _digest(stream: BinaryIO, copy_to: BinaryIO | None = None) -> str:
    actual = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        actual.update(block)
        if copy_to is not None:
            copy_to.write(block)
    return actual.hexdigest()


def _check(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if _digest(stream) != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")


def _read_catalog(path: Path) -> list[dict]:
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError as exc:
        raise ImportError("Reading the object catalog requires pyarrow (real2sim extra)") from exc

    columns = [
        "object_id",
        "paper_role",
        "asset_path",
        "entry",
        "package_bytes",
        "package_sha256",
        "entry_sha256",
    ]
    with ParquetFile(path) as catalog:
        if not set(columns).issubset(catalog.schema_arrow.names):
            raise ValueError(f"Missing required object catalog columns: {path}")
        return catalog.read(columns=columns).to_pylist()


def _selection(root: Path, selection: Selection, digest: str) -> list[dict]:
    catalog = root / CATALOG
    _check(catalog, digest)
    selected = []
    counts = dict.fromkeys(selection, 0) if isinstance(selection, dict) else {}
    seen = set()
    for row in _read_catalog(catalog):
        object_id = row["object_id"]
        if not OBJECT_ID.fullmatch(object_id) or object_id in seen:
            raise ValueError(f"Invalid or duplicate object ID: {object_id}")
        seen.add(object_id)
        if isinstance(selection, dict):
            role = row["paper_role"]
            if role not in counts:
                continue
            counts[role] += 1
        elif isinstance(selection, frozenset):
            if object_id not in selection:
                continue
        elif selection != "all":
            raise ValueError("Unknown catalog selection")
        if not re.fullmatch(rf"objects/[0-9]{{3}}/{object_id}\.zip", row["asset_path"]):
            raise ValueError(f"Invalid package path for {object_id}")
        if (
            row["entry"] != "model.usdc"
            or type(row["package_bytes"]) is not int
            or not 0 < row["package_bytes"] <= MAX_PACKAGE_BYTES
            or not re.fullmatch("[0-9a-f]{64}", row["package_sha256"])
            or not re.fullmatch("[0-9a-f]{64}", row["entry_sha256"])
        ):
            raise ValueError(f"Invalid package metadata for {object_id}")
        selected.append(row)
    if isinstance(selection, dict) and counts != selection:
        raise ValueError(f"Unexpected paper split sizes: expected {selection}, got {counts}")
    if isinstance(selection, frozenset) and selection - seen:
        raise ValueError(f"Unknown object IDs: {', '.join(sorted(selection - seen))}")
    if not selected:
        raise ValueError("No objects selected from the catalog")
    return selected


def _check_package(root: Path, row: dict, *, install: bool) -> set[Path]:
    """Use the authenticated ZIP as the offline reference for textures and materials."""
    package = Path(row["asset_path"])
    path = root / package
    if path.stat().st_size != row["package_bytes"]:
        raise ValueError(f"Size mismatch: {path}")
    _check(path, row["package_sha256"])
    expected = {package}
    with ZipFile(path) as archive:
        entries = archive.infolist()
        names = {item.filename for item in entries}
        if len(names) != len(entries) or "model.usdc" not in names:
            raise ValueError(f"Duplicate members or missing model.usdc in {path}")
        if sum(item.file_size for item in entries) > MAX_PACKAGE_BYTES:
            raise ValueError(f"Object exceeds the unpacked size limit: {path}")
        for item in entries:
            name = item.filename
            if (
                item.orig_filename != name
                or (name != "model.usdc" and not name.startswith(("textures/", "materials/")))
                or "\\" in name
                or ":" in name
                or any(part in {"", ".", ".."} for part in name.split("/"))
                or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)
                or item.flag_bits & 1
            ):
                raise ValueError(f"Invalid object member in {path}: {name}")
            relative = PRODUCTS / row["object_id"] / name
            target = root / relative
            with archive.open(item) as src:
                if install:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as out:
                        digest = _digest(src, out)
                else:
                    digest = _digest(src)
            if name == "model.usdc" and digest != row["entry_sha256"]:
                raise ValueError(f"SHA-256 mismatch for model.usdc in {path}")
            _check(target, digest)
            expected.add(relative)
    return expected


def _check_packages(root: Path, rows: list[dict], *, install: bool) -> set[Path]:
    expected = {Path(CATALOG)}
    for row in rows:
        try:
            expected.update(_check_package(root, row, install=install))
        except (BadZipFile, NotImplementedError) as exc:
            raise ValueError(f"Invalid ZIP for {row['object_id']}") from exc
    return expected


def verify(root: Path, selection: Selection, digest: str) -> int:
    """Check every installed file against the pinned catalog and ZIPs, fully offline."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a dedicated object directory: {root}")
    files = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unexpected link or special file: {path}")
        if path.is_file():
            files.add(path.relative_to(root))
    rows = _selection(root, selection, digest)
    if files != _check_packages(root, rows, install=False):
        raise ValueError(f"Unexpected files in {root}. Use a separate directory for each subset.")
    return len(rows)


def _download_modelscope(url: str, target: Path) -> None:
    """Stream a public file at a fixed commit, retrying transient transport failures only."""
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response, target.open("wb") as out:
                while block := response.read(1024 * 1024):
                    if out.tell() + len(block) > MAX_PACKAGE_BYTES:
                        raise ValueError(f"ModelScope download exceeds size limit: {target.name}")
                    out.write(block)
            return
        except (HTTPError, URLError, HTTPException, ConnectionError, TimeoutError) as exc:
            status = exc.code if isinstance(exc, HTTPError) else None
            if isinstance(exc, HTTPError):
                exc.close()
            if attempt == 2 or (status is not None and status < 500 and status not in (408, 429)):
                reason = f"HTTP {status}" if status else type(exc).__name__
                raise ValueError(
                    f"ModelScope download failed for {target.name} ({reason})"
                ) from exc
            time.sleep(2**attempt)


def _download(source: str, revision: str, cache: Path, files: list[str]) -> None:
    _, repo = MIRRORS[source]
    if source == "modelscope":
        base = f"https://www.modelscope.cn/datasets/{repo}/resolve/{revision}"
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [
                pool.submit(_download_modelscope, f"{base}/{name}", cache / name) for name in files
            ]
            for job in jobs:
                job.result()
        return

    command = ["hf", "download", repo, *files, "--repo-type", "dataset", "--local-dir"]
    try:
        subprocess.run(
            [*command, str(cache), "--revision", revision], check=True, stdout=sys.stderr
        )
    except FileNotFoundError as exc:
        raise ValueError(
            f"Install the {source} CLI to download packages. See manifests/README.md"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"{source} download failed with exit code {exc.returncode}") from exc


def fetch(
    root: Path,
    selection: Selection,
    digest: str,
    *,
    source: str,
    local_dir: Path | None,
    revision: str | None,
) -> int:
    """Stage a complete selection on the destination filesystem before installing it."""
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Expected a lowercase catalog SHA-256")
    if source == "local":
        if not local_dir or revision is not None:
            raise ValueError("Local imports require --local-dir and take no --revision")
    elif (
        source not in MIRRORS
        or local_dir
        or not revision
        or not re.fullmatch("[0-9a-f]{40}", revision)
    ):
        raise ValueError("Hub imports require --revision and take no --local-dir")
    if root.exists() or root.is_symlink():
        return verify(root, selection, digest)
    destination = root.resolve()
    if local_dir and destination.is_relative_to(local_dir.expanduser().resolve()):
        raise ValueError("Choose a destination outside the local dataset")
    if any((directory / ".git").exists() for directory in destination.parents):
        raise ValueError("Choose a destination outside Git checkouts")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temp:
        stage = Path(temp) / "install"
        cache = local_dir.expanduser() if local_dir else Path(temp) / "download"
        if revision:
            _download(source, revision, cache, [CATALOG])
        (stage / CATALOG).parent.mkdir(parents=True)
        shutil.copyfile(cache / CATALOG, stage / CATALOG)
        rows = _selection(stage, selection, digest)
        # Bound CLI argument length, concurrent work and temporary storage for the full catalog.
        for offset in range(0, len(rows), DOWNLOAD_BATCH):
            batch = rows[offset : offset + DOWNLOAD_BATCH]
            packages = [row["asset_path"] for row in batch]
            if revision:
                _download(source, revision, cache, packages)
            for name in packages:
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if revision and not (cache / name).is_symlink():
                    (cache / name).rename(target)
                else:
                    shutil.copyfile(cache / name, target)
            _check_packages(stage, batch, install=True)
            if len(rows) > DOWNLOAD_BATCH:
                sys.stderr.write(f"Verified {offset + len(batch)}/{len(rows)} objects\n")
        stage.rename(root)
        return len(rows)
