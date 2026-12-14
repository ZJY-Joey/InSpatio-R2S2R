"""Stage a synthetic paper object without a running simulator or downloaded files."""

import hashlib
import json
from pathlib import Path

import pytest
from tools.collect import stage_paper_objects as stage

pytestmark = pytest.mark.fast

ID = "obj_000002"
PRODUCT = Path("assets/objects/products") / ID
MS_CATALOG = b"synthetic mirror catalog"
MODELS = ("assets/scene.usda", "assets/robot.usda", "assets/basket.usda")


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    station, root = tmp_path / "station", tmp_path / "download"
    old = "assets/objects/products/old/model.usdc"
    files = []
    for name in (*MODELS, old, "assets/textures/products/old.png"):
        path = station / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        files.append({"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {
        "schema": "inspatio.assets/v2",
        "provenance": {"source": "synthetic"},
        "scenes": {
            "workcell_sh": {
                "usd": MODELS[0],
                "left_wall_x_m": -1,
                "backdrop_y_m": 1,
                "table_top_z_m": 0.2,
            }
        },
        "robots": {"piper_dual": {"usd": MODELS[1]}},
        "containers": {
            "basket_shallow": {
                "usd": MODELS[2],
                "inner_half_extent_m": [0.1, 0.1],
                "outer_half_extent_m": [0.11, 0.11],
                "wall_thickness_m": 0.01,
            }
        },
        "objects": {"old": {"usd": old}},
        "files": files,
    }
    (station / stage.MANIFEST).write_text(json.dumps(manifest))
    (station / "assets/unlisted.txt").write_bytes(b"private")
    (root / PRODUCT / "textures").mkdir(parents=True)
    (root / PRODUCT / "model.usdc").write_bytes(b"model")
    (root / PRODUCT / "textures/test.png").write_bytes(b"texture")

    catalog = root / stage.object_packages.CATALOG
    catalog.parent.mkdir()
    catalog.write_bytes(MS_CATALOG)
    registry = json.loads(stage.object_packages.RELEASE_FILE.read_text())
    registry["sha256"]["modelscope"] = hashlib.sha256(MS_CATALOG).hexdigest()
    release = tmp_path / "release.json"
    release.write_text(json.dumps(registry))
    monkeypatch.setattr(stage.object_packages, "RELEASE_FILE", release)

    def verify(folder, groups, digest):
        assert folder == root and groups == {"train_id": 22}
        assert digest == hashlib.sha256(MS_CATALOG).hexdigest()
        return 22

    def inspect(usd, out_dir, name):
        assert name == ID and Path(usd).read_bytes() == b"model"
        extent = [[-0.02, -0.02, -0.01], [0.02, 0.02, 0.01]]
        return {
            "extent_m": extent,
            "hull_m": extent,
            "physics": {"mass_kg": 0.25, "in_asset": {"rigid_body": True, "colliders": 2}},
        }

    monkeypatch.setattr(stage.object_packages, "verify", verify)
    monkeypatch.setattr(stage.object_asset, "inspect_usd", inspect)
    return station, root, tmp_path / "workcell"


def test_copy_station_and_selected_product_with_fresh_hashes(inputs):
    station, root, out = inputs
    before = _files(station), _files(root)
    manifest = json.loads(stage.prepare(*inputs, "train", [ID]).read_bytes())
    assert (_files(station), _files(root)) == before
    assert set(manifest["objects"]) == {ID}
    entry = manifest["objects"][ID]
    assert entry["usd"] == (PRODUCT / "model.usdc").as_posix()
    assert entry["mass_kg"] == 0.25
    assert entry["default_pose"][2][3] == pytest.approx(0.2105)
    release = manifest["provenance"]["paper_objects"]
    assert release["ids"] == [ID] and release["subset"] == "train"
    assert release["catalog_sha256"] == hashlib.sha256(MS_CATALOG).hexdigest()
    expected = {name: before[0][name] for name in MODELS} | before[1]
    expected.pop(stage.object_packages.CATALOG)
    actual = _files(out)
    actual.pop(stage.MANIFEST.as_posix())
    assert actual == expected
    assert {f["path"]: f["sha256"] for f in manifest["files"]} == {
        name: hashlib.sha256(data).hexdigest() for name, data in expected.items()
    }


@pytest.mark.parametrize(("subset", "selection"), [("all", "all"), ("ids", frozenset([ID]))])
def test_verify_original_selection_before_staging(inputs, monkeypatch, subset, selection):
    calls = []

    def verify(root, requested, digest):
        calls.append((root, requested, digest))

    monkeypatch.setattr(stage.object_packages, "verify", verify)
    manifest = json.loads(stage.prepare(*inputs, subset, [ID]).read_bytes())
    assert calls == [(inputs[1], selection, hashlib.sha256(MS_CATALOG).hexdigest())]
    assert manifest["provenance"]["paper_objects"]["subset"] == subset
    assert set(manifest["objects"]) == {ID}


def test_failed_download_verification_stops_staging(inputs, monkeypatch):
    def reject(*args, **kwargs):
        raise ValueError("corrupt download")

    monkeypatch.setattr(stage.object_packages, "verify", reject)
    with pytest.raises(ValueError, match="corrupt download"):
        stage.prepare(*inputs, "train", [ID])
    assert not inputs[2].exists()


@pytest.mark.parametrize("issue", ["missing", "changed", "traversal", "unlisted"])
def test_invalid_station_never_publishes_output(inputs, issue):
    station, _, out = inputs
    path = station / stage.MANIFEST
    if issue == "missing":
        path.rename(station / "missing")
    elif issue == "changed":
        (station / MODELS[1]).write_bytes(b"changed")
    else:
        data = json.loads(path.read_bytes())
        if issue == "traversal":
            data["files"][0]["path"] = "assets/../other"
        else:
            data["files"].pop(0)
        path.write_text(json.dumps(data))
    with pytest.raises((FileNotFoundError, ValueError)):
        stage.prepare(*inputs, "train", [ID])
    assert not out.exists()


@pytest.mark.parametrize("ids", [[], [ID, ID], ["obj_999999"], ["../other"]])
def test_reject_invalid_selection(inputs, ids):
    with pytest.raises(ValueError):
        stage.prepare(*inputs, "train", ids)
    assert not inputs[2].exists()


def test_protect_inputs_existing_outputs_and_git_checkouts(inputs):
    station, root, out = inputs
    out.mkdir()
    (out / ".git").mkdir()
    for parent in (station, root, out):
        with pytest.raises(ValueError):
            stage.prepare(station, root, parent / "nested", "train", [ID])
        assert not (parent / "nested").exists()
    with pytest.raises(FileExistsError):
        stage.prepare(*inputs, "train", [ID])
    assert (out / ".git").is_dir()


def test_bundled_workcell_is_the_default_station(tmp_path, monkeypatch):
    import sys

    base = Path(stage.__file__).resolve().parents[2] / "stations/piper_dual"
    root = tmp_path / "paper"
    out = tmp_path / "out"

    def prepare(station, download, destination, subset, ids):
        assert (station, download, destination, subset, ids) == (base, root, out, "paper", [ID])
        data = stage._copy_station(station, destination)
        assert not data["objects"]
        robot = data["robots"]["piper_dual"]
        assert (destination / robot["usd"]).read_bytes().startswith(b"PXR-USDC")
        for side in ("left", "right"):
            assert (destination / robot["kinematics"] / f"{side}.urdf").is_file()
        assert (destination / data["containers"]["basket_shallow"]["usd"]).is_file()
        return destination / stage.MANIFEST

    monkeypatch.setattr(stage, "prepare", prepare)
    monkeypatch.setattr(sys, "argv", ["stage", "--out", str(out), "--root", str(root), "--ids", ID])
    stage.main()
