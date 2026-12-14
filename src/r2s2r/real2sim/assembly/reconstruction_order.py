"""Immutable checkpoints for a single reconstruction order.

A checkpoint and its files are staged together and published by directory rename.
Each record pins the preceding record and the byte contents of its own inputs.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

STAGES = (
    "intake",
    "design",
    "approval",
    "modeling",
    "preflight",
    "whitebox",
    "whitebox-review",
    "material",
)
SPEC = "r2s2r.reconstruction.checkpoint/v1"
LEGACY_WORKFLOW = "r2s2r.reconstruction/v1"
PRINT_WORKFLOW = "r2s2r.reconstruction/v2"
OBSERVATION_WORKFLOW = "r2s2r.reconstruction/v3"
INFERRED_PRINT_WORKFLOW = "r2s2r.reconstruction/v4"
PACKAGE_WORKFLOW = "r2s2r.reconstruction/v6"
SCALED_WORKFLOW = "r2s2r.reconstruction/v7"
WORKFLOW = SCALED_WORKFLOW


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def document(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write(path: Path, value: dict) -> None:
    # These exact bytes bind later reviews to this record, including across hosts.
    text = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    path.write_bytes((text + "\n").encode("utf-8"))


def copy(source: Path, destination: Path) -> None:
    if not source.is_file() or not source.stat().st_size:
        raise ValueError(f"Missing or empty input: {source}")
    shutil.copyfile(source, destination)
    if digest(source) != digest(destination):
        raise ValueError(f"Input changed during capture: {source}")


def files(folder: Path) -> dict[str, str]:
    """Checkpoints contain only regular files, indexed by portable relative names."""
    result = {}
    for path in folder.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Unexpected checkpoint entry: {path}")
        if path.name != "record.json":
            result[path.name] = digest(path)
    return result


@contextmanager
def staging(job: Path):
    job.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=job) as temporary:
        folder = Path(temporary) / "stage"
        folder.mkdir()
        yield folder


def content_digest(record: dict) -> str:
    payload = json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def history(job: Path, stage: str) -> dict[str, dict]:
    """Read each checkpoint once, validating its file inventory and link to its parent."""
    records = {}
    parent = None
    asset_id = None
    for name in STAGES[: STAGES.index(stage) + 1]:
        folder = job / name
        path = folder / "record.json"
        if not path.is_file():
            raise ValueError(f"Missing {name} checkpoint in {job}")
        record = document(path)
        if name == "intake" and record.get("producer", {}).get("workflow") not in (
            LEGACY_WORKFLOW,
            PRINT_WORKFLOW,
            OBSERVATION_WORKFLOW,
            INFERRED_PRINT_WORKFLOW,
            PACKAGE_WORKFLOW,
            SCALED_WORKFLOW,
        ):
            raise ValueError(
                "Unsupported reconstruction workflow; resume this order with its original version"
            )
        checksum = record.pop("content_sha256", None)
        if (
            content_digest(record) != checksum
            or record["spec"] != SPEC
            or record["stage"] != name
            or record["parent_sha256"] != parent
            or record["files"] != files(folder)
            or (asset_id is not None and record["asset_id"] != asset_id)
        ):
            raise ValueError(f"Changed {name} checkpoint in {job}")
        parent = digest(path)
        asset_id = record["asset_id"]
        records[name] = {**record, "record_sha256": parent}
    return records


def load(job: Path, stage: str) -> dict:
    return history(job, stage)[stage]


def publish(
    job: Path, stage: str, folder: Path, parent: dict | None, fields: dict, *, render: bool = False
) -> dict:
    record = {
        **fields,
        "spec": SPEC,
        "stage": stage,
        "asset_id": parent["asset_id"] if parent else fields["asset_id"],
        "parent_sha256": parent["record_sha256"] if parent else None,
        "files": files(folder),
    }
    record["content_sha256"] = content_digest(record)
    write(folder / "record.json", record)
    destination = job / stage
    try:
        folder.rename(destination)
    except OSError:
        if not destination.is_dir():
            raise
        previous = document(destination / "record.json")
        # Concurrent Blender renders of identical inputs may differ in PNG metadata.
        # Keep the first complete output and verify it before returning.
        same_render = render and all(
            previous.get(key) == record[key] for key in ("parent_sha256", "model_sha256")
        )
        if previous != record and not same_render:
            raise ValueError(
                f"A different {stage} checkpoint exists. Open a new revision."
            ) from None
    return load(job, stage)
