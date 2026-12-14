"""The release checks use only the repository's own ignore rules and checksum lists."""

import hashlib
import os
import runpy
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.fast


def test_reference_assets_cannot_be_silently_replaced_or_force_added(tmp_path, monkeypatch):
    checks = runpy.run_path(str(ROOT / "tools/repo_checks.py"))
    check = checks["check_reference_assets"]
    monkeypatch.setitem(check.__globals__, "ROOT", tmp_path)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    original = b"example description"
    digest = hashlib.sha256(original).hexdigest()
    for name in (
        checks["REFERENCE_ASSETS"],
        checks["RETAIL"] + "/assets.sha256",
        "tools/collect/assets.sha256",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{digest}  external.xml\n")
    manifest = tmp_path / checks["REFERENCE_ASSETS"]
    monkeypatch.setitem(
        check.__globals__,
        "REFERENCE_ASSETS_SHA256",
        hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    (tmp_path / ".gitignore").write_text("external.xml\n")

    def problems(*files):
        findings = checks["Findings"]("hygiene")
        check(list(files), findings)
        return {name for name, _, _ in findings.items}

    assert not problems()
    model = tmp_path / "external.xml"
    model.write_bytes(original)
    assert not problems()
    subprocess.run(["git", "add", "-f", "external.xml"], cwd=tmp_path, check=True)
    assert problems("external.xml") == {"external.xml"}
    (tmp_path / "renamed.xml").write_bytes(original)
    assert problems("renamed.xml") == {"renamed.xml"}
    model.write_bytes(b"different")
    assert problems() == {"external.xml"}
    manifest.write_text("")
    assert problems() == {checks["REFERENCE_ASSETS"]}
