"""Import the Object OOD products from a local, authorized sim-assets release.

Run with python -m tools.collect.import_object_ood RELEASE_DIR after fetching the
reference assets. Keep the pinned reference models wherever the two sets overlap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from tools.collect.fetch_assets import expected, sha256

from r2s2r.simulators.isaac.assets.registry import asset_root
from r2s2r.tasks.pick_place_basket import OBJECT_OOD_SKUS

MANIFEST_SHA256 = "479442645187b98aaa4e9879768a0f6f1dc04522080581ea4d40d24e5f72b3ec"


def import_objects(source: Path, root: Path) -> None:
    """Check the complete set before installing any file. Publish the manifest last."""
    manifest = root / "assets/asset_manifest.json"
    local = json.loads(manifest.read_bytes())
    locked = expected()
    listed = {item["path"]: item["sha256"] for item in local["files"]}
    data = (source / "assets/asset_manifest.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"Expected a product manifest with SHA-256 {MANIFEST_SHA256}")
    release = json.loads(data)
    additions = {}
    for sku in OBJECT_OOD_SKUS:
        model = f"assets/objects/products/{sku}/model.usdc"
        entry = local["objects"].get(sku)
        if model in locked:
            if (
                not entry
                or entry["usd"] != model
                or listed.get(model) != locked[model]
                or sha256(root / model) != locked[model]
            ):
                raise ValueError(f"Restore the reference asset for {sku} before importing")
            continue
        product = release["objects"][sku]
        if entry is not None and entry != product:
            raise ValueError(f"Conflicting object entry for {sku}")
        additions[sku] = product

    with TemporaryDirectory(dir=manifest.parent) as temp:
        stage = Path(temp)
        pending = []
        for sku in additions:
            prefixes = (f"assets/objects/products/{sku}/", f"assets/textures/products/{sku}/")
            with ZipFile(source / "packages" / f"{sku}.zip") as package:
                for record in release["files"]:
                    name, digest = record["path"], record["sha256"]
                    if not name.startswith(prefixes):
                        continue
                    # Read only members named by the pinned manifest, never extract the archive.
                    payload = package.read(name)
                    if hashlib.sha256(payload).hexdigest() != digest:
                        raise ValueError(f"Wrong digest for {name}")
                    dest = root / name
                    if listed.get(name, digest) != digest or (
                        dest.exists() and sha256(dest) != digest
                    ):
                        raise ValueError(f"Conflicting asset at {name}")
                    if name not in listed:
                        local["files"].append(record)
                    if not dest.exists():
                        staged = stage / name
                        staged.parent.mkdir(parents=True, exist_ok=True)
                        staged.write_bytes(payload)
                        pending.append((staged, dest))

        local["objects"].update(additions)
        local.setdefault("provenance", {})["object_ood"] = {"manifest_sha256": MANIFEST_SHA256}
        updated = stage / "asset_manifest.json"
        updated.write_text(json.dumps(local, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        for staged, dest in pending:
            dest.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(dest)
        updated.replace(manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_dir", type=Path, help="directory containing assets/ and packages/")
    args = parser.parse_args()
    import_objects(args.release_dir, asset_root())
    print(f"Verified all {len(OBJECT_OOD_SKUS)} Object OOD products in {asset_root()}")


if __name__ == "__main__":
    main()
