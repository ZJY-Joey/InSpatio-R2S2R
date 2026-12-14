"""Exercise local installation without reading or changing a station's own descriptions."""

from __future__ import annotations

import hashlib
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.fast


@pytest.fixture
def reference_setup(tmp_path, monkeypatch):
    tool = runpy.run_path(str(ROOT / "tools/reference_assets.py"))
    main = tool["main"]
    source, checkout = tmp_path / "source", tmp_path / "checkout"
    manifest = tmp_path / "reference_assets.sha256"
    records = []
    for name in ("assets/arm.urdf", "assets/view.urdf", "scene/table.xml"):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"synthetic {path.stem}")
        records.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}")
    manifest.write_text("\n".join(records) + "\n")
    monkeypatch.setitem(main.__globals__, "ROOT", checkout)
    monkeypatch.setitem(main.__globals__, "MANIFEST", manifest)
    return main, source, checkout, manifest


def test_install_verifies_selected_group_and_preserves_existing_files(reference_setup):
    main, source, checkout, _ = reference_setup
    install = ["install", "--group", "robots", "--source", str(source)]
    main(install)
    main(["check", "--group", "robots"])
    assert not (checkout / "scene/table.xml").exists()
    model = checkout / "assets/arm.urdf"
    assert model.read_bytes() == (source / "assets/arm.urdf").read_bytes()
    original = model.stat().st_mtime_ns
    main(install)
    assert model.stat().st_mtime_ns == original
    model.write_bytes(b"local changes")
    for command in (install, ["check", "--group", "robots"]):
        with pytest.raises(SystemExit, match="2"):
            main(command)
    assert model.read_bytes() == b"local changes"


def test_bad_source_aborts_before_copying_any_files(reference_setup, capsys):
    main, source, checkout, _ = reference_setup
    (source / "assets/view.urdf").write_bytes(b"wrong")
    with pytest.raises(SystemExit, match="2"):
        main(["install", "--source", str(source), "--group", "robots"])
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not checkout.exists()
    main(["install", "--source", str(source), "--group", "retail"])
    assert (checkout / "scene/table.xml").read_bytes() == (source / "scene/table.xml").read_bytes()


def test_install_rejects_manifest_traversal_and_symlink_targets(reference_setup, tmp_path):
    main, source, checkout, manifest = reference_setup
    checkout.mkdir()
    (checkout / "scene").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(SystemExit, match="2"):
        main(["install", "--source", str(source), "--group", "retail"])
    assert not (tmp_path / "table.xml").exists()
    manifest.write_text("a" * 64 + "  ../outside.xml\n")
    with pytest.raises(SystemExit, match="2"):
        main(["install", "--source", str(source), "--group", "retail"])
