"""Exercise the assets CLI with tiny synthetic packages and offline copies of both hubs."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from urllib.error import HTTPError
from zipfile import ZipFile

import pytest

from r2s2r.cli.__main__ import main
from r2s2r.real2sim.importers import object_packages

pytestmark = pytest.mark.fast

CATALOG = "metadata/objects.parquet"
REVISION = "a" * 40
# Interleave the roles so selection must follow paper_role, regardless of ID or row order.
PAPER = tuple(f"obj_{n:06d}" for n in range(1, 33))
EXTRA = "obj_000033"
ALL = (*PAPER, EXTRA)
OOD = PAPER[2::3]
TRAIN = tuple(name for name in PAPER if name not in OOD)
PRODUCTS = Path("assets/objects/products")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def write_catalog(monkeypatch):
    # Minimal CPU CI has no PyArrow. Substitute just the codec in that environment.
    if find_spec("pyarrow") is None:
        monkeypatch.setattr(
            object_packages, "_read_catalog", lambda path: json.loads(path.read_bytes())
        )
        return lambda path, rows: path.write_text(json.dumps(rows))

    from pyarrow import Table, parquet

    return lambda path, rows: parquet.write_table(Table.from_pylist(rows), path)


@pytest.fixture
def rows(tmp_path):
    source = tmp_path / "source"
    (source / "objects/000").mkdir(parents=True)
    roles = dict.fromkeys(TRAIN, "train_id") | dict.fromkeys(OOD, "simulation_ood")
    assets = []
    for name in ALL:
        package = f"objects/000/{name}.zip"
        with ZipFile(source / package, "w") as archive:
            archive.writestr("model.usdc", name.encode())
            archive.writestr("textures/test.png", b"texture")
        data = (source / package).read_bytes()
        assets.append(
            {
                "object_id": name,
                "paper_role": roles.get(name, ""),
                "asset_path": package,
                "entry": "model.usdc",
                "package_bytes": len(data),
                "package_sha256": digest(data),
                "entry_sha256": digest(name.encode()),
            }
        )
    return assets


@pytest.fixture
def release(tmp_path, rows, write_catalog) -> Path:
    source = tmp_path / "source"
    (source / CATALOG).parent.mkdir()
    write_catalog(source / CATALOG, rows)
    return source


def args(source, action, subset="paper", hub="local", *, ids=None):
    pin = digest((source / CATALOG).read_bytes())
    root = source.parent / "dest"
    selection = ["--ids", *ids] if ids is not None else ["--subset", subset]
    argv = ["assets", action, "--root", str(root), *selection, "--catalog-sha256", pin]
    if action == "fetch":
        argv += ["--source", hub]
        argv += ["--local-dir", str(source)] if hub == "local" else ["--revision", REVISION]
    return argv


def rejected(argv):
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2


@pytest.mark.parametrize(
    ("subset", "expected"), [("paper", PAPER), ("train", TRAIN), ("ood", OOD), ("all", ALL)]
)
def test_offline_install_and_verify(release, tmp_path, subset, expected, monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected download"))
    assert (len(TRAIN), len(OOD), len(set(PAPER))) == (22, 10, 32)
    fetch = args(release, "fetch", subset)
    verify = args(release, "verify", subset)
    assert main(fetch) == 0
    assert json.loads(capsys.readouterr().out)["verified_objects"] == len(expected)
    assert main(fetch) == 0
    products = tmp_path / "dest" / PRODUCTS
    assert {path.name for path in products.iterdir()} == set(expected)
    for name in expected:
        assert (products / name / "model.usdc").read_bytes() == name.encode()
        assert (products / name / "textures/test.png").read_bytes() == b"texture"
    assert {p.stem for p in (tmp_path / "dest/objects").rglob("*.zip")} == set(expected)
    if subset != "paper":
        rejected(args(release, "verify"))
    release.rename(tmp_path / "unavailable")
    assert main(verify) == 0
    rejected([*verify[:-1], "0" * 64])


def test_verify_and_fetch_refuse_to_overwrite_local_changes(release, tmp_path):
    fetch = args(release, "fetch")
    assert main(fetch) == 0
    texture = tmp_path / "dest" / PRODUCTS / TRAIN[0] / "textures/test.png"
    texture.write_bytes(b"changed")
    rejected(args(release, "verify"))
    rejected(fetch)
    assert texture.read_bytes() == b"changed"


def test_offline_verify_rejects_same_size_zip_change(release, tmp_path, capsys):
    assert main(args(release, "fetch", "ood")) == 0
    relative = Path(f"objects/000/{OOD[0]}.zip")
    path = tmp_path / "dest" / relative
    original = (release / relative).read_bytes()
    # Reverse the order without changing either member, the ZIP size or its validity.
    with ZipFile(path, "w") as package:
        package.writestr("textures/test.png", b"texture")
        package.writestr("model.usdc", OOD[0].encode())
    assert path.stat().st_size == len(original)
    assert (release / relative).read_bytes() == original
    rejected(args(release, "verify", "ood"))
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_verify_catalog_before_decoding(release, tmp_path, monkeypatch):
    fetch = args(release, "fetch")
    (release / CATALOG).write_bytes(b"changed")
    monkeypatch.setattr(object_packages, "_read_catalog", lambda *_: pytest.fail("untrusted input"))
    rejected(fetch)
    assert not (tmp_path / "dest").exists()


@pytest.mark.parametrize(
    "issue", ["package", "entry", "texture", "escape", "split", "duplicate", "path", "size"]
)
def test_invalid_release_is_rejected(release, tmp_path, rows, write_catalog, issue):
    row = rows[0]
    archive = release / row["asset_path"]
    if issue == "split":
        row["paper_role"] = ""
    elif issue == "duplicate":
        rows[1] = row.copy()
    elif issue == "path":
        row["asset_path"] = "../source/" + row["asset_path"]
    elif issue == "size":
        row["package_bytes"] += 1
    elif issue == "escape":
        with ZipFile(archive, "a") as package:
            package.writestr("textures/../../escape", b"unsafe")
        row["package_sha256"] = digest(archive.read_bytes())
        row["package_bytes"] = archive.stat().st_size
    elif issue == "texture":
        with ZipFile(archive, "w") as package:
            package.writestr("model.usdc", row["object_id"].encode())
            package.writestr("textures/test.png", b"changed")
    else:
        row[f"{issue}_sha256"] = "0" * 64
    write_catalog(release / CATALOG, rows)
    rejected(args(release, "fetch"))
    assert not (tmp_path / "dest").exists()
    assert not list(tmp_path.rglob("escape"))


@pytest.mark.parametrize(
    ("hub", "subset", "objects"),
    [
        ("hf", "train", TRAIN),
        ("modelscope", "ood", OOD),
        ("hf", "all", ALL),
        ("modelscope", "all", ALL),
        ("hf", None, (EXTRA,)),
        ("modelscope", None, (EXTRA, PAPER[0])),
    ],
)
def test_hub_downloads_only_selected_packages(release, monkeypatch, hub, subset, objects):
    ids = objects if subset is None else None
    requested = []
    packages = {f"objects/000/{name}.zip" for name in objects}
    allowed = packages | {CATALOG}

    def download(command, *, check, stdout):
        assert check and stdout is sys.stderr
        cache = Path(command[-3])
        assert hub == "hf"
        assert command[:3] == ["hf", "download", "inspatio/R2S2R"]
        assert command[-6:-3] == ["--repo-type", "dataset", "--local-dir"]
        files = command[3:-6]
        assert command[-2:] == ["--revision", REVISION]
        assert files
        for name in files:
            assert name in allowed
            requested.append(name)
            (cache / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(release / name, cache / name)

    def open_public(url, *, timeout):
        assert hub == "modelscope" and timeout > 0
        base = f"https://www.modelscope.cn/datasets/InSpatio/R2S2R/resolve/{REVISION}/"
        name = url.removeprefix(base)
        assert name in allowed
        requested.append(name)
        return (release / name).open("rb")

    monkeypatch.setattr(object_packages, "urlopen", open_public)
    monkeypatch.setattr(subprocess, "run", download)
    assert main(args(release, "fetch", subset, hub, ids=ids)) == 0
    assert requested[0] == CATALOG
    assert sorted(requested[1:]) == sorted(packages)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected download"))
    assert main(args(release, "verify", subset, ids=ids)) == 0
    assert len(requested) == len(allowed)


@pytest.mark.parametrize("problem", ["extra", "symlink", "missing", "model", "catalog"])
def test_verify_rejects_changes_to_the_installed_file_set(release, tmp_path, problem):
    assert main(args(release, "fetch", "ood")) == 0
    root = tmp_path / "dest"
    product = root / PRODUCTS / OOD[0]
    if problem == "extra":
        (product / "extra.usdc").write_bytes(b"extra")
    elif problem == "catalog":
        (root / CATALOG).write_bytes(b"changed")
    elif problem == "model":
        (product / "model.usdc").write_bytes(b"changed")
    else:
        entry = product / "model.usdc"
        entry.rename(tmp_path / "outside.usdc")
        if problem == "symlink":
            entry.symlink_to(tmp_path / "outside.usdc")
    rejected(args(release, "verify", "ood"))


@pytest.mark.parametrize("via_link", [False, True])
def test_local_import_leaves_the_source_installation_untouched(release, tmp_path, via_link):
    assert main(args(release, "fetch")) == 0
    source = tmp_path / "dest"
    parent = source
    if via_link:
        parent = tmp_path / "alias"
        parent.symlink_to(source, target_is_directory=True)
    train = args(source, "fetch", "train")
    train[train.index("--root") + 1] = str(parent / "nested/train")
    rejected(train)
    assert not (source / "nested").exists()
    assert main(args(release, "verify")) == 0


def test_refuse_to_stage_in_git_checkout(release, tmp_path):
    (tmp_path / ".git").mkdir()
    rejected(args(release, "fetch"))
    assert not (tmp_path / "dest").exists()


def test_require_a_hub_revision_before_downloading(release, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected download"))
    rejected(args(release, "fetch", hub="hf")[:-2])


@pytest.fixture
def pins(release, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(release)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected download"))
    entry = json.loads(object_packages.RELEASE_FILE.read_text())
    entry.update(
        sha256=dict.fromkeys(
            ("huggingface", "modelscope"), digest((release / CATALOG).read_bytes())
        ),
        revision={"huggingface": "a" * 40, "modelscope": "b" * 40},
        license="CC0-1.0",
    )
    path = tmp_path / "paper_objects.json"
    path.write_text(json.dumps(entry))
    monkeypatch.setattr(object_packages, "RELEASE_FILE", path)
    return entry


@pytest.mark.parametrize(("hub", "mirror"), [("hf", "huggingface"), ("modelscope", "modelscope")])
@pytest.mark.parametrize(("subset", "objects"), [("paper", PAPER), ("train", TRAIN), ("ood", OOD)])
def test_release_defaults(
    release, pins, tmp_path, monkeypatch, capsys, hub, mirror, subset, objects
):
    requests = []

    def download(source, revision, cache, files):
        assert (source, revision) == (hub, pins["revision"][mirror])
        requests.append(set(files))
        for name in files:
            (cache / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(release / name, cache / name)

    monkeypatch.setattr(object_packages, "_download", download)
    assert main(["assets", "fetch", "--source", hub, "--subset", subset]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["catalog_sha256"] == report["manifest_sha256"] == pins["sha256"][mirror]
    assert Path(report["root"]) == tmp_path / "r2s2r-data" / "V1.0" / subset
    assert report["verified_objects"] == len(objects)
    assert main(["assets", "verify", "--subset", subset]) == 0
    assert requests == [
        {CATALOG},
        {f"objects/000/{name}.zip" for name in objects},
    ]


def test_local_defaults_use_the_trusted_digest(release, pins, tmp_path):
    command = ["assets", "fetch", "--source", "local", "--local-dir", str(release)]
    assert main(command) == 0
    assert main(["assets", "verify"]) == 0
    pins["sha256"] = dict.fromkeys(("huggingface", "modelscope"), "0" * 64)
    object_packages.RELEASE_FILE.write_text(json.dumps(pins))
    rejected(["assets", "verify"])
    rejected([*command, "--root", str(tmp_path / "other")])
    assert not (tmp_path / "other").exists()


def test_id_selections_have_separate_order_independent_roots(release, pins, tmp_path, capsys):
    fetch = ["assets", "fetch", "--source", "local", "--local-dir", str(release)]
    base = tmp_path / "r2s2r-data" / "V1.0"
    roots = {base / name for name in ("paper", "train", "ood", "all")}
    for ids in [(EXTRA,), (EXTRA, PAPER[0]), (EXTRA, PAPER[1])]:
        assert main([*fetch, "--ids", *ids]) == 0
        report = json.loads(capsys.readouterr().out)
        root = Path(report["root"])
        assert root not in roots
        roots.add(root)
        assert report["verified_objects"] == len(ids)
        assert report["catalog_sha256"] == pins["sha256"]["huggingface"]
        assert {p.name for p in (root / PRODUCTS).iterdir()} == set(ids)
        assert main(["assets", "verify", "--ids", *reversed(ids)]) == 0
        assert Path(json.loads(capsys.readouterr().out)["root"]) == root


@pytest.mark.parametrize(
    "selection",
    [
        ["--ids"],
        ["--ids", "../obj_000033"],
        ["--ids", EXTRA, EXTRA],
        ["--ids", EXTRA, "obj_999999"],
        ["--subset", "paper", "--ids", EXTRA],
        ["--ids", EXTRA, "--subset", "all"],
    ],
)
def test_invalid_selection_never_requests_packages(release, pins, tmp_path, monkeypatch, selection):
    def catalog_only(source, revision, cache, files):
        assert files == [CATALOG]
        (cache / CATALOG).parent.mkdir(parents=True)
        shutil.copyfile(release / CATALOG, cache / CATALOG)

    monkeypatch.setattr(object_packages, "_download", catalog_only)
    root = tmp_path / "out"
    rejected(["assets", "fetch", "--root", str(root), *selection])
    assert not root.exists()


@pytest.mark.parametrize("selection", [["--ids", EXTRA], ["--subset", "all"]])
def test_non_paper_files_are_checked_on_verify_and_repeated_fetch(
    release, pins, tmp_path, selection
):
    root = tmp_path / "out"
    options = ["--root", str(root), *selection]
    fetch = ["assets", "fetch", "--source", "local", "--local-dir", str(release), *options]
    assert main(fetch) == 0
    texture = root / PRODUCTS / EXTRA / "textures/test.png"
    texture.write_bytes(b"changed")
    rejected(["assets", "verify", *options])
    rejected(fetch)
    assert texture.read_bytes() == b"changed"
    texture.rename(tmp_path / "missing.png")
    rejected(["assets", "verify", *options])


@pytest.mark.parametrize(
    "issue", ["missing", "unpublished", "version", "sha256", "revision", "main"]
)
def test_invalid_pins_stop_before_staging(pins, tmp_path, monkeypatch, issue):
    if issue == "missing":
        monkeypatch.setattr(object_packages, "RELEASE_FILE", tmp_path / "missing.json")
    elif issue == "unpublished":
        pins.update(sha256=None, revision={"huggingface": None, "modelscope": None}, license=None)
    elif issue == "version":
        pins["version"] = "other"
    elif issue == "sha256":
        pins["sha256"]["huggingface"] = "x" * 64
    else:
        pins["revision"]["huggingface"] = None if issue == "revision" else "main"
    if issue != "missing":
        object_packages.RELEASE_FILE.write_text(json.dumps(pins))
    rejected(["assets", "fetch", "--source", "hf"])
    assert not (tmp_path / "r2s2r-data").exists()


def test_custom_hub_digest_requires_an_immutable_revision(pins, tmp_path):
    command = ["assets", "fetch", "--source", "hf"]
    rejected([*command, "--manifest-sha256", pins["sha256"]["huggingface"]])
    rejected([*command, "--catalog-sha256", pins["sha256"]["huggingface"], "--revision", "main"])
    for revision in ("main", "master", "A" * 40, "a" * 39):
        rejected([*command, "--revision", revision])
    assert not (tmp_path / "r2s2r-data").exists()


def test_explicit_pins_work_without_a_release_file(release, tmp_path, monkeypatch):
    monkeypatch.setattr(object_packages, "RELEASE_FILE", tmp_path / "missing.json")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected download"))
    rejected(["assets", "fetch", "--revision", REVISION])
    assert main(args(release, "fetch")) == 0
    assert main(args(release, "fetch", hub="hf")) == 0
    verify = args(release, "verify")
    verify[verify.index("--catalog-sha256")] = "--manifest-sha256"
    assert main(verify) == 0


def test_bundled_release_record_matches_the_source_checkout(tmp_path, monkeypatch):
    from r2s2r import __version__

    monkeypatch.chdir(tmp_path)
    path = Path(__file__).resolve().parents[3] / "manifests/paper_objects.json"
    assert path == object_packages.RELEASE_FILE
    record = json.loads(path.read_text())
    assert record["version"] == __version__
    assert record["id"] == "asset/paper-objects" and record["kind"] == "asset"
    assert record["path"] == CATALOG
    assert set(record["sha256"]) == {"huggingface", "modelscope"}
    assert record["license"] == "CC-BY-4.0"
    for hub, (key, dataset) in object_packages.MIRRORS.items():
        assert record[key] == dataset
        revision = record["revision"][key]
        assert revision is not None
        assert object_packages.resolve_pins(None, source=hub) == (record["sha256"][key], revision)


def test_only_the_selected_mirror_needs_a_revision(pins):
    pins["revision"]["modelscope"] = None
    object_packages.RELEASE_FILE.write_text(json.dumps(pins))
    assert object_packages.resolve_pins(None, source="hf") == (
        pins["sha256"]["huggingface"],
        "a" * 40,
    )
    assert object_packages.resolve_pins(None) == (pins["sha256"]["huggingface"], None)
    with pytest.raises(ValueError, match="modelscope"):
        object_packages.resolve_pins(None, source="modelscope")


@pytest.mark.parametrize(
    ("options", "hub", "revision"),
    [
        ([], "hf", REVISION),
        (["--source", "ms"], "modelscope", "b" * 40),
        (["--source", "ms", "--revision", "c" * 40], "modelscope", "c" * 40),
        (["--revision", "c" * 40], "hf", "c" * 40),
    ],
)
def test_short_fetch_uses_only_the_selected_source(
    release, pins, tmp_path, monkeypatch, capsys, options, hub, revision
):
    if "--revision" in options:
        pins["revision"]["modelscope"] = None
        object_packages.RELEASE_FILE.write_text(json.dumps(pins))

    def download(source, commit, cache, files):
        assert (source, commit) == (hub, revision)
        for name in files:
            (cache / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(release / name, cache / name)

    monkeypatch.setattr(object_packages, "_download", download)
    assert main(["assets", "fetch", *options]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["subset"] == "paper" and report["verified_objects"] == 32
    assert report["catalog_sha256"] == pins["sha256"][object_packages.MIRRORS[hub][0]]
    assert Path(report["root"]) == tmp_path / "r2s2r-data" / "V1.0" / "paper"
    assert main(["assets", "verify"]) == 0


def test_mirror_commit_cannot_override_the_trusted_catalog(pins, monkeypatch, tmp_path, capsys):
    pins["revision"]["modelscope"] = None
    object_packages.RELEASE_FILE.write_text(json.dumps(pins))

    def download(source, revision, cache, files):
        assert (source, revision, files) == ("modelscope", REVISION, [CATALOG])
        (cache / CATALOG).parent.mkdir(parents=True)
        (cache / CATALOG).write_bytes(b"untrusted catalog")

    monkeypatch.setattr(object_packages, "_download", download)
    rejected(["assets", "fetch", "--source", "ms", "--revision", REVISION])
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not (tmp_path / "r2s2r-data" / "V1.0" / "paper").exists()


def test_missing_mirror_and_ambiguous_local_source_never_download(pins, tmp_path, capsys):
    pins["revision"]["modelscope"] = None
    object_packages.RELEASE_FILE.write_text(json.dumps(pins))
    for mirror in ("ms", "modelscope"):
        rejected(["assets", "fetch", "--source", mirror])
        assert "--source hf" in capsys.readouterr().err
    rejected(["assets", "fetch", "--local-dir", str(tmp_path)])
    assert "--source local" in capsys.readouterr().err
    assert not (tmp_path / "r2s2r-data").exists()


def test_modelscope_uses_its_own_catalog_for_fetch_verify_and_local_import(
    release, pins, tmp_path, monkeypatch, capsys
):
    pins["sha256"]["huggingface"] = digest(b"published catalog with extra preview columns")
    object_packages.RELEASE_FILE.write_text(json.dumps(pins))

    def download(source, revision, cache, files):
        assert source == "modelscope"
        for name in files:
            (cache / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(release / name, cache / name)

    monkeypatch.setattr(object_packages, "_download", download)
    assert main(["assets", "fetch", "--source", "ms"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["catalog_sha256"] == pins["sha256"]["modelscope"]
    monkeypatch.setattr(object_packages, "_download", lambda *a: pytest.fail("unexpected download"))
    assert main(["assets", "verify"]) == 0
    assert main(["assets", "fetch", "--source", "ms"]) == 0
    rejected(["assets", "fetch", "--source", "hf"])
    assert (
        main(
            [
                "assets",
                "fetch",
                "--source",
                "local",
                "--local-dir",
                report["root"],
                "--subset",
                "train",
            ]
        )
        == 0
    )
    assert main(["assets", "verify", "--subset", "train"]) == 0
    assert (
        main(["assets", "fetch", "--source", "local", "--local-dir", str(tmp_path / "gone")]) == 0
    )


def test_modelscope_never_accepts_the_other_hubs_catalog(release, pins, monkeypatch, tmp_path):
    pins["sha256"]["modelscope"] = digest(b"different published catalog")
    object_packages.RELEASE_FILE.write_text(json.dumps(pins))

    def open_public(url, *, timeout):
        assert url.endswith("/" + CATALOG)
        return (release / CATALOG).open("rb")

    monkeypatch.setattr(object_packages, "urlopen", open_public)
    rejected(["assets", "fetch", "--source", "ms"])
    assert not (tmp_path / "r2s2r-data/V1.0/paper").exists()


@pytest.mark.parametrize(("status", "attempts"), [(404, 1), (503, 3)])
def test_modelscope_http_failure_does_not_publish_or_leak_redirects(
    pins, tmp_path, monkeypatch, capsys, status, attempts
):
    urls = []

    def fail(url, *, timeout):
        urls.append(url)
        raise HTTPError(url + "?signed=secret", status, "failure", {}, None)

    monkeypatch.setattr(object_packages, "urlopen", fail)
    monkeypatch.setattr(object_packages.time, "sleep", lambda seconds: None)
    rejected(["assets", "fetch", "--source", "ms"])
    assert len(urls) == attempts
    error = capsys.readouterr().err
    assert "secret" not in error and f"HTTP {status}" in error
    assert not (tmp_path / "r2s2r-data/V1.0/paper").exists()


def test_interrupted_batch_never_publishes_partial_catalog(release, pins, tmp_path, monkeypatch):
    root = tmp_path / "all"
    command = ["assets", "fetch", "--subset", "all", "--root", str(root)]
    monkeypatch.setattr(object_packages, "DOWNLOAD_BATCH", 10)
    batches = []
    interrupt = True

    def download(source, revision, cache, files):
        if files != [CATALOG]:
            batches.append(len(files))
            if interrupt and len(batches) == 2:
                raise OSError("interrupted transfer")
        for name in files:
            (cache / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(release / name, cache / name)

    monkeypatch.setattr(object_packages, "_download", download)
    rejected(command)
    assert batches == [10, 10]
    assert not root.exists()
    interrupt = False
    batches.clear()
    assert main(command) == 0
    assert batches == [10, 10, 10, 3]
    assert main(["assets", "verify", "--subset", "all", "--root", str(root)]) == 0


def test_convert_accepts_a_smaller_selection_and_keeps_source_immutable(
    release, pins, tmp_path, monkeypatch, capsys, rows
):
    from r2s2r.real2sim.assembly import mujoco_catalog, mujoco_object

    assert main(["assets", "fetch", "--source", "local", "--local-dir", str(release)]) == 0
    src = Path(json.loads(capsys.readouterr().out)["root"])
    out = tmp_path / "objects"
    monkeypatch.setattr(mujoco_catalog, "_read_rows", lambda path: rows)

    def export(folder, row, stage):
        assert folder == src / PRODUCTS / row["object_id"]
        dest = stage / folder.name
        dest.mkdir()
        (dest / "product.zip").write_bytes(b"test")
        return {"object_id": folder.name, "warnings": ["material approximation"]}

    monkeypatch.setattr(mujoco_object, "export_object", export)
    cmd = ["assets", "convert", "--subset", "paper", "--out", str(out), "--ids"]
    rejected([*cmd, EXTRA])
    rejected([*cmd, PAPER[0], PAPER[0]])
    assert not out.exists()
    assert main([*cmd, PAPER[1]]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["converted_objects"] == 1
    assert result["warnings"] == {PAPER[1]: ["material approximation"]}
    meta = json.loads((out / "conversion.json").read_text())
    assert meta["objects"][0]["package_sha256"] == digest(b"test")
    rejected([*cmd, PAPER[1]])
    assert main(["assets", "verify"]) == 0


def test_convert_checks_original_files_and_stages_all_or_nothing(
    release, pins, tmp_path, monkeypatch, capsys, rows
):
    from r2s2r.real2sim.assembly import mujoco_catalog, mujoco_object

    ids = [EXTRA, PAPER[0]]
    fetch = ["assets", "fetch", "--source", "local", "--local-dir", str(release)]
    assert main([*fetch, "--ids", *ids]) == 0
    src = Path(json.loads(capsys.readouterr().out)["root"])
    calls = []

    def fail(folder, row, stage):
        calls.append(folder.name)
        if len(calls) > 1:
            raise ValueError("unsupported material")
        dest = stage / folder.name
        dest.mkdir()
        (dest / "product.zip").write_bytes(b"test")
        return {"object_id": folder.name}

    monkeypatch.setattr(mujoco_catalog, "_read_rows", lambda path: rows)
    monkeypatch.setattr(mujoco_object, "export_object", fail)
    cmd = ["assets", "convert", "--target", "mujoco", "--ids", ids[0], "--ids", ids[1], "--out"]
    rejected([*cmd, str(src / "nested")])
    (tmp_path / "git" / ".git").mkdir(parents=True)
    rejected([*cmd, str(tmp_path / "git" / "export")])
    assert not calls
    out = tmp_path / "export"
    rejected([*cmd, str(out)])
    assert calls == ids and not out.exists()
    (src / PRODUCTS / EXTRA / "model.usdc").write_bytes(b"modified")
    rejected([*cmd, str(out)])
    assert calls == ids and not out.exists()
