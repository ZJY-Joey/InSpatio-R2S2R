"""Exercise the texture importers with tiny local images and no Isaac installation."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

pytestmark = pytest.mark.fast
TOOLS = Path(__file__).resolve().parents[3] / "tools/collect"


@pytest.fixture
def importer(monkeypatch, tmp_path):
    # Isolate the simulator-only configuration. All image handling and hashing run unchanged.
    scene = SimpleNamespace(
        __file__=str(tmp_path / "scene_cfg.py"), WALL_FACES=(), AppearanceRandomizationCfg=None
    )
    cfg = SimpleNamespace(
        APPEARANCE_OOD_TEXTURES=("table",),
        APPEARANCE_OOD_BASKET_TEXTURES=("basket",),
        APPEARANCE_OOD_WALLS=(),
    )
    package = "r2s2r.simulators.isaac.assets.scenes.workcell_sh"
    monkeypatch.setitem(sys.modules, package, SimpleNamespace(scene_cfg=scene))
    monkeypatch.setitem(sys.modules, f"{package}.scene_cfg", scene)
    monkeypatch.setitem(sys.modules, "r2s2r.tasks.pick_place_basket.task_cfg", cfg)
    monkeypatch.setitem(
        sys.modules,
        "tools.collect.build_mount",
        SimpleNamespace(refresh_hashes=lambda *args, **kwargs: []),
    )

    def load(name):
        spec = importlib.util.spec_from_file_location(name, TOOLS / f"import_{name}_textures.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


def test_rich_local_files_never_gain_a_license_from_their_name(importer, tmp_path, monkeypatch):
    rich = importer("rich")
    local = tmp_path / "local"
    mirror = tmp_path / "mirror"
    (mirror / "stone").mkdir(parents=True)
    local.mkdir()
    Image.new("RGB", (4, 4)).save(mirror / "stone/diffuse.jpg")
    meta = {"roles": ["table"], "category": "stone"}
    rich.LOCK_PATH.write_text(json.dumps({"assets": {"stone": meta}}))
    old = {"materials": {"stone": {"source": "Poly Haven (stone, CC0)", "license": "CC0"}}}
    catalog = local / "catalog.json"
    catalog.write_text(json.dumps(old))
    monkeypatch.setattr(rich, "get_scene", lambda name: SimpleNamespace(table_textures=local))
    monkeypatch.setattr(rich, "fetch_json", lambda url: pytest.fail("unexpected network call"))
    monkeypatch.setattr(sys, "argv", ["importer", "--from-dir", str(mirror)])
    rich.main()
    cached = catalog.read_bytes()
    entry = json.loads(cached)["materials"]["stone"]
    assert entry["license"] == "NOASSERTION"
    assert "Poly Haven" not in entry["source"]
    monkeypatch.setattr(sys, "argv", ["importer"])
    rich.main()
    assert catalog.read_bytes() == cached


def test_rich_download_hashes_cover_optional_maps(importer, tmp_path, monkeypatch):
    rich = importer("rich")
    image = tmp_path / "upstream.jpg"
    Image.new("RGB", (4, 4)).save(image)
    maps = {key: {"1k": {"jpg": {"url": key}}} for key in ("Diffuse", "Rough")}
    monkeypatch.setattr(rich, "fetch_json", lambda url: maps)
    monkeypatch.setattr(rich, "fetch_bytes", lambda url: image.read_bytes())
    meta = {"roles": ["table"], "category": "stone"}
    _, first, error = rich.download_asset("stone", meta, tmp_path)
    assert not error and first["license"] == "CC0"
    monkeypatch.setattr(rich, "fetch_json", lambda url: pytest.fail("unexpected network call"))
    _, again, _ = rich.download_asset("stone", meta, tmp_path, previous=first)
    assert first == again
    Image.new("L", (4, 4), 255).save(tmp_path / "stone/roughness.jpg")
    _, changed, _ = rich.download_asset("stone", meta, tmp_path, previous=first)
    assert changed["license"] == "NOASSERTION"
    assert "polyhaven_sha256" not in changed


def test_rich_mirror_requires_an_offline_lock(importer, tmp_path, monkeypatch):
    rich = importer("rich")
    monkeypatch.setattr(rich, "fetch_json", lambda url: pytest.fail("unexpected network call"))
    monkeypatch.setattr(sys, "argv", ["importer", "--from-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        rich.main()
    rich.LOCK_PATH.write_text("{}")
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--refresh-lock"])
    with pytest.raises(SystemExit, match="2"):
        rich.main()


def test_ood_mirror_cannot_certify_its_own_images(importer, tmp_path, monkeypatch):
    ood = importer("ood")
    out = tmp_path / "out"
    out.mkdir()
    files = {}
    for name in ("table", "basket"):
        path = tmp_path / f"{name}.png"
        Image.new("RGB", (3, 2)).save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files[name] = {
            "file": path.name,
            "dimensions": [3, 2],
            "source": "Poly Haven",
            "license": "CC0",
            "polyhaven_png_sha256": digest,
        }
    (tmp_path / "catalog.json").write_text(json.dumps({"materials": files}))
    monkeypatch.setattr(ood, "POLY_HAVEN", {"table": ("0" * 64, 0.3)})
    monkeypatch.setattr(ood, "IMAGES", {"basket": ("official source", digest, 0.7)})
    catalog = {"materials": {}}
    ood.import_from_mirror(tmp_path, catalog, out)
    table = catalog["materials"]["table"]
    assert table["license"] == "NOASSERTION"
    assert "Poly Haven" not in table["source"] and "polyhaven_png_sha256" not in table
    assert catalog["materials"]["basket"]["source"] == "official source (CC0-1.0)"
    (tmp_path / "basket.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        ood.import_from_mirror(tmp_path, catalog, out)


def test_ood_raw_source_requires_pinned_bytes(importer, tmp_path, monkeypatch):
    ood = importer("ood")
    (tmp_path / "table").mkdir()
    color = tmp_path / "table/albedo.jpg"
    Image.new("RGB", (4, 4)).save(color)
    digest = hashlib.sha256(color.read_bytes()).hexdigest()
    monkeypatch.setattr(ood, "POLY_HAVEN", {"table": (digest, 0.4)})
    catalog = {"materials": {}}
    ood.import_textures(tmp_path, catalog, tmp_path)
    assert catalog["materials"]["table"]["source"] == "https://polyhaven.com/a/table (CC0-1.0)"
    monkeypatch.setattr(ood, "APPEARANCE_OOD_BASKET_TEXTURES", ())
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    snapshot = json.dumps(catalog)
    (tmp_path / "catalog.json").write_text(snapshot)
    ood.import_from_mirror(tmp_path, catalog, mirror)
    assert json.dumps(catalog) == snapshot
    Image.new("RGB", (4, 4), "red").save(color)
    (tmp_path / "surfaces.json").write_text(json.dumps({"license": "CC0"}))
    ood.import_textures(tmp_path, catalog, tmp_path)
    entry = catalog["materials"]["table"]
    assert entry["license"] == "NOASSERTION" and entry["declared_license"] == "CC0"
