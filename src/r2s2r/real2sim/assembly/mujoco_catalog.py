"""Convert a verified public object download into a separate directory of MuJoCo assets."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from r2s2r.real2sim.importers import object_packages
from r2s2r.real2sim.importers.station_rig import sha256_file


@contextmanager
def new_asset_directory(destination: Path, *sources: Path):
    """Build on the destination filesystem and publish only complete exports."""
    destination = destination.expanduser().absolute()
    if destination.is_symlink() or destination.exists():
        raise FileExistsError(f"Choose a new directory: {destination}")
    resolved = destination.resolve()
    if any(resolved.is_relative_to(source.expanduser().resolve()) for source in sources):
        raise ValueError("Keep generated files outside the input directories")
    if any((d / ".git").exists() for d in resolved.parents):
        raise ValueError("Choose a destination outside Git checkouts")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        yield stage
        stage.rename(destination)


def _read_rows(path: Path) -> list[dict]:
    from pyarrow import parquet

    with parquet.ParquetFile(path) as catalog:
        return catalog.read().to_pylist()


def convert_objects(
    root: Path,
    selection: object_packages.Selection,
    destination: Path,
    *,
    ids: list[str] | None = None,
) -> dict:
    """Verify the original selection in full, then convert only the requested IDs."""
    from r2s2r.real2sim.assembly.mujoco_object import export_object

    root = root.expanduser().absolute()
    with new_asset_directory(destination, root) as stage:
        digest, _ = object_packages.resolve_pins(None, root=root)
        object_packages.verify(root, selection, digest)
        products = root / object_packages.PRODUCTS
        installed = {p.parent.name for p in products.glob("*/model.usdc")}
        selected = sorted(installed) if ids is None else list(ids)
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= installed:
            raise ValueError("Select unique IDs from the verified download")
        rows = {r["object_id"]: r for r in _read_rows(root / object_packages.CATALOG)}
        objects = []
        for name in selected:
            try:
                record = export_object(products / name, rows[name], stage)
            except (ValueError, RuntimeError, KeyError) as exc:
                raise ValueError(f"Cannot convert {name}: {exc}") from exc
            record["package_sha256"] = sha256_file(stage / name / "product.zip")
            objects.append(record)
        manifest = {"catalog_sha256": digest, "objects": objects}
        (stage / "conversion.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return {
        "root": str(destination.expanduser().absolute()),
        "converted_objects": len(objects),
        "catalog_sha256": digest,
        "warnings": {r["object_id"]: r["warnings"] for r in objects if r.get("warnings")},
    }
