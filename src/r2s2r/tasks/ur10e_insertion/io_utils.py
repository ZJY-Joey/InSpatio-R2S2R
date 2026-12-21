"""Local JSON and provenance helpers. No station input is opened at import time."""

import hashlib
import json
import logging
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path: Path, data: dict) -> None:
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _log(*args: object) -> None:
    logging.getLogger(__package__).info(" ".join(str(a) for a in args))
