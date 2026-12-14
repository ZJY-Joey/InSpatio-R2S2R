"""Exercise the offline Object OOD import with tiny, local stand-ins for both asset sources."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from tools.collect import import_object_ood as importer

from r2s2r.tasks.pick_place_basket import OBJECT_OOD_SKUS

pytestmark = pytest.mark.fast


def _model(sku: str) -> str:
    return f"assets/objects/products/{sku}/model.usdc"


def _record(path: str, data: bytes) -> dict:
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest()}


@pytest.fixture
def delivery(tmp_path: Path, monkeypatch):
    root, source = tmp_path / "workcell", tmp_path / "release"
    (source / "assets").mkdir(parents=True)
    (source / "packages").mkdir()
    local = {"objects": {}, "files": []}
    release = {"objects": {}, "files": []}
    for sku in OBJECT_OOD_SKUS:
        name = _model(sku)
        release["objects"][sku] = {"usd": name, "mass_kg": 0.1}
        if sku.startswith("Capture_RI_"):
            (root / name).parent.mkdir(parents=True)
            (root / name).write_bytes(b"original")
            local["objects"][sku] = {"usd": name, "mass_kg": 0.2}
            local["files"].append(_record(name, b"original"))
            continue
        texture = f"assets/textures/products/{sku}/label.png"
        with ZipFile(source / "packages" / f"{sku}.zip", "w") as archive:
            for path in (name, texture):
                data = path.encode()
                archive.writestr(path, data)
                release["files"].append(_record(path, data))
            archive.writestr("unlisted.txt", b"unrelated")
    release["objects"]["unused"] = {}
    (root / "assets/asset_manifest.json").write_text(json.dumps(local))
    manifest = source / "assets/asset_manifest.json"
    manifest.write_text(json.dumps(release))
    lock = {item["path"]: item["sha256"] for item in local["files"]}
    monkeypatch.setattr(importer, "expected", lambda: lock)
    monkeypatch.setattr(importer, "MANIFEST_SHA256", importer.sha256(manifest))
    return source, root


def test_import_preserves_reference_models_and_is_idempotent(delivery):
    source, root = delivery
    path = root / "assets/asset_manifest.json"
    importer.import_objects(source, root)
    first = path.read_bytes()
    importer.import_objects(source, root)
    assert path.read_bytes() == first
    merged = json.loads(first)
    assert len(merged["objects"]) == 10
    assert set(merged["objects"]) == set(OBJECT_OOD_SKUS)
    assert len(merged["files"]) == 18
    for record in merged["files"]:
        assert importer.sha256(root / record["path"]) == record["sha256"]
    for sku in ("Capture_RI_010", "Capture_RI_016"):
        assert merged["objects"][sku]["mass_kg"] == 0.2
        assert (root / _model(sku)).read_bytes() == b"original"
    assert not (root / "unlisted.txt").exists()


@pytest.mark.parametrize("bad", ["manifest", "bottle", "archive"])
def test_bad_source_leaves_the_workcell_untouched(delivery, bad):
    source, root = delivery
    if bad == "manifest":
        (source / "assets/asset_manifest.json").write_text("{}")
    elif bad == "bottle":
        (root / _model("Capture_RI_016")).write_bytes(b"wrong")
    else:
        sku = OBJECT_OOD_SKUS[-1]
        with ZipFile(source / "packages" / f"{sku}.zip", "w") as archive:
            archive.writestr(_model(sku), b"wrong")
    before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    with pytest.raises(ValueError):
        importer.import_objects(source, root)
    assert before == {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
