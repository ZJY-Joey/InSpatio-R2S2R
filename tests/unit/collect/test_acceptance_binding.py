"""Check the clean consumer binding with no simulator or external checkout."""

import hashlib
import json

import pytest

from r2s2r.collect.acceptance.binding import bind_assets

pytestmark = pytest.mark.fast


def test_alias_cannot_be_selected_and_digest_drift_fails(tmp_path):
    src = tmp_path / "consumer"
    src.mkdir()
    mod = src / "registry.py"
    mod.write_bytes(b"pass\n")
    proof = tmp_path / "source.json"
    proof.write_text(
        json.dumps(
            {
                "commit": "fixture",
                "git_blob_sha1": {mod.name: hashlib.sha1(b"blob 5\0pass\n").hexdigest()},
            }
        )
    )
    assets = tmp_path / "delivery" / "assets"
    assets.mkdir(parents=True)
    usd = assets / "product.usda"
    usd.write_bytes(b"#usda 1.0\n")
    manifest = assets / "asset_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "objects": {
                    "item": {"usd": "assets/product.usda"},
                    "bootstrap": {"constructor_only": True},
                },
                "files": [
                    {
                        "path": "assets/product.usda",
                        "sha256": hashlib.sha256(usd.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="SKU"):
        bind_assets(src, proof, manifest, "bootstrap")
    assert bind_assets(src, proof, manifest, "item")["data_files"] == 2
    assert (src / "assets/product.usda").resolve() == usd
    usd.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        bind_assets(src, proof, manifest, "item")
