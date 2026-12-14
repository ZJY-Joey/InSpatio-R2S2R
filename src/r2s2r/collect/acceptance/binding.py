"""Assemble an isolated consumer namespace from pinned source and a verified asset manifest.

`source_receipt` copies only the Python files of a pinned Git tree; `bind_assets` checks them
against that receipt and links the digest-verified files of a delivery into `<source>/assets/`,
which then serves as the asset root of `r2s2r.collect.acceptance.runtime.run_acceptance`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


def source_receipt(checkout: Path, commit: str, out: Path) -> dict:
    """Copy only Python files from the named Git tree. Never import consumer stock assets."""

    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args])

    rev = git("rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    files = {}
    for line in git("ls-tree", "-r", "-z", rev).split(b"\0"):
        if not line:
            continue
        meta, raw = line.split(b"\t", 1)
        name = raw.decode()
        if not name.endswith(".py"):
            continue
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        blob = meta.split()[2].decode()
        target.write_bytes(git("cat-file", "blob", blob))
        files[name] = blob
    return {"commit": rev, "git_blob_sha1": files}


def bind_assets(source: Path, receipt: Path, manifest: Path, sku: str) -> dict:
    """Verify source bytes and link only the new bundle's data into the consumer namespace."""
    proof = json.loads(receipt.read_text())
    entries = proof["git_blob_sha1"]
    if {p.relative_to(source).as_posix() for p in source.rglob("*.py")} != set(entries):
        raise ValueError("consumer Python file inventory differs from the pinned revision")
    for name, expected in entries.items():
        data = (source / name).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
            raise ValueError(f"modified consumer source: {name}")
    manifest = manifest.resolve()
    root = manifest.parent.parent
    data = json.loads(manifest.read_text())
    if sku not in data["objects"] or data["objects"][sku].get("constructor_only"):
        raise ValueError("selected SKU must be the reconstructed asset")
    files = {f["path"]: f["sha256"] for f in data["files"]}
    files[manifest.relative_to(root).as_posix()] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    existing = {
        p.relative_to(source).as_posix()
        for p in (source / "assets").rglob("*")
        if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts
    }
    if existing - set(files):
        raise ValueError("foreign assets in the consumer namespace")
    for name, digest in files.items():
        path = (root / name).resolve()
        dst = source / name
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or not path.is_relative_to(manifest.parent)
            or path.suffix == ".py"
        ):
            raise ValueError(f"invalid asset path: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"asset digest mismatch: {name}")
        if dst.is_symlink() and dst.resolve() == path:
            continue
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(path)
    return {
        "commit": proof["commit"],
        "verified_source_files": len(entries),
        "manifest_sha256": files[manifest.relative_to(root).as_posix()],
        "data_files": len(files),
        "selected_sku": sku,
        "selected_usd": str(root / data["objects"][sku]["usd"]),
    }
