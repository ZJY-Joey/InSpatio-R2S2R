"""File size limits, private diagnostics and source archive checks."""

import runpy
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.fast


@pytest.mark.parametrize(
    ("name", "limit_mib"),
    [
        ("docs/InSpatio-R2S2R.pdf", 25),
        ("stations/piper_dual/assets/robots/piper_dual/robot.usdc", 27),
        ("stations/piper_dual/assets/textures/wood/sample.png", 9),
        ("stations/piper_dual/assets/textures/wood/sample.zip", 1),
        ("stations/piper_dual/assets/robots/piper_dual/extra.usdc", 1),
        ("docs/InSpatio-R2S2R.pdf.bak", 1),
        ("docs/inspatio-r2s2r.pdf", 1),
        ("docs/other.pdf", 1),
        ("InSpatio-R2S2R.pdf", 1),
        ("docs/assets/InSpatio-R2S2R.pdf", 2),
        ("tests/fixtures/InSpatio-R2S2R.pdf", 5),
    ],
)
def test_file_size_limits(tmp_path, monkeypatch, name, limit_mib):
    check_layout = runpy.run_path(str(ROOT / "tools/repo_checks.py"))["check_layout"]
    monkeypatch.setitem(check_layout.__globals__, "ROOT", tmp_path)
    files = [name]
    for directory in Path(name).parents:
        if directory == Path():
            continue
        readme = directory / "README.md"
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)
        if directory.is_relative_to("stations/piper_dual/assets"):
            continue  # Workcell resources have no directory READMEs.
        (tmp_path / readme).write_bytes((ROOT / readme).read_bytes())
        files.append(readme.as_posix())
    target = tmp_path / name
    with target.open("wb") as report:
        report.write(b"%PDF-1.5\n")
        report.truncate(limit_mib * 2**20)
    assert check_layout(files).items == []
    with target.open("ab") as report:
        report.write(b"x")
    findings = check_layout(files).items
    assert len(findings) == 1
    assert findings[0][0] == name
    assert f"over the {limit_mib} MiB limit" in findings[0][2]


@pytest.mark.parametrize("actions", ["false", "true"])
def test_sensitive_matches_never_reach_diagnostics(monkeypatch, capsys, actions):
    check = runpy.run_path(str(ROOT / "tools/repo_checks.py"))["check_hygiene"]
    samples = ["ghp_" + "X" * 36, "hf_" + "Y" * 34, "internal." + "feishu.cn"]
    monkeypatch.setenv("GITHUB_ACTIONS", actions)
    monkeypatch.setitem(check.__globals__, "check_reference_assets", lambda *_: None)
    monkeypatch.setitem(check.__globals__, "read_text", lambda _: "\n".join(samples))
    findings = check(["example.md"])
    assert len(findings.items) == 3
    findings.add("example.md", f"broken link: {samples[0]}", 4)
    assert findings.report() == 4
    output = capsys.readouterr().out
    assert all(value not in output for value in samples)
    assert "example.md:1: GitHub token" in output
    assert ("::error file=example.md,line=1::GitHub token" in output) == (actions == "true")


def test_source_archive_checks_the_contents(tmp_path, monkeypatch):
    checks = runpy.run_path(str(ROOT / "tools/repo_checks.py"))
    check = checks["check_archive"]
    monkeypatch.setitem(check.__globals__, "ROOT", tmp_path)
    report = checks["TECHNICAL_REPORT"]
    files = {
        report: b"%PDF-1.5",
        "CITATION.cff": report.encode(),
        "CHANGELOG.md": b"## V1.0",
        "NOTICE": b"notice",
        "LICENSE": b"license",
    }
    for name, data in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(data)

    def problems(contents):
        archive = tmp_path / "release.zip"
        with zipfile.ZipFile(archive, "w") as source:
            for name, data in contents.items():
                source.writestr(f"release/{name}", data)
        return check(archive, list(files)).items

    assert not problems(files)
    assert problems({**files, "NOTICE": b"change"})
    assert problems({**files, "extra": b"untracked"})
    for name in (report, "CITATION.cff"):
        assert problems({k: v for k, v in files.items() if k != name})
    files[report] = b"version https://git-lfs.github.com/spec/v1\n"
    (tmp_path / report).write_bytes(files[report])
    assert any("LFS" in msg for _, _, msg in problems(files))


@pytest.mark.parametrize(
    ("path", "content"),
    [
        ("examples/object.USDC", b"model"),
        ("other/episodes.jsonl", b"{}"),
        ("assets/items_catalog.json", b"{}"),
        ("assets/cases_220_dev.json", b"{}"),
        ("data/asset_manifest.json", b"{}"),
        ("tests/fixtures/episode.parquet", b"episode"),
        ("docs/assets/bundle.zip", b"packed"),
        ("tests/fixtures/private.stl", b"mesh"),
        ("examples/texture.png", b"image"),
        ("model.safetensors", b"weights"),
        ("examples/renamed.txt", b"PK\x03\x04"),
        ("notes.md", b"version https://git-lfs.github.com/spec/v1\n"),
        ("src/r2s2r/serve/private.py", b"# new policy"),
        ("src/r2s2r/train/experimental/model.py", b"# new model"),
        ("src/r2s2r/eval/configs/other.json", b"{}"),
        ("src/r2s2r/cli/train.py", b"p.add_argument('policy', choices=('starvla','other'))"),
        ("src/r2s2r/cli/serve.py", b"p.add_argument('policy', choices=providers)"),
    ],
)
def test_scope_rejects_even_matching_small_files(tmp_path, monkeypatch, path, content):
    checks = runpy.run_path(str(ROOT / "tools/repo_checks.py"))
    scope, archive = checks["check_scope"], checks["check_archive"]
    monkeypatch.setitem(scope.__globals__, "ROOT", tmp_path)
    files = {
        checks["TECHNICAL_REPORT"]: b"%PDF-1.5",
        "CITATION.cff": checks["TECHNICAL_REPORT"].encode(),
        "CHANGELOG.md": b"## V1.0",
        "NOTICE": b"notice",
        "LICENSE": b"license",
        path: content,
    }
    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as z:
        for name, data in files.items():
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            z.writestr(f"source/{name}", data)
    findings = scope(list(files)).items
    assert {name for name, _, _ in findings} == {path}
    assert archive(source, list(files)).items == findings


def test_scope_accepts_public_examples_docs_and_object_names(tmp_path, monkeypatch):
    checks = runpy.run_path(str(ROOT / "tools/repo_checks.py"))
    scope = checks["check_scope"]
    assert all((ROOT / p).is_file() for p in checks["PUBLIC_MODELS"])
    assert not scope(list(checks["PUBLIC_MODELS"])).items
    monkeypatch.setitem(scope.__globals__, "ROOT", tmp_path)
    files = {
        "docs/assets/policy_demo.webp": b"RIFF\0\0\0\0WEBP",
        "examples/demo.json": b'{"sku":"experimental","title":"private"}',
        "src/r2s2r/cli/train.py": b"parser.add_argument('policy', choices=('starvla',))",
        "src/r2s2r/serve/starvla.py": b"# placeholder",
    }
    for name, data in files.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    assert not scope(list(files)).items


def test_workcell_requires_the_reviewed_paths_and_digests(tmp_path, monkeypatch):
    import hashlib
    import json

    checks = runpy.run_path(str(ROOT / "tools/repo_checks.py"))
    check = checks["check_scope"]
    monkeypatch.setitem(check.__globals__, "ROOT", tmp_path)
    robot, manifest = checks["STATION_ROBOT"], checks["STATION_MANIFEST"]
    model = tmp_path / robot
    model.parent.mkdir(parents=True)
    data = b"PXR-USDC" + bytes(1 << 20) + b"reviewed"
    model.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    relative = robot.removeprefix("stations/piper_dual/")
    raw = json.dumps({"files": [{"path": relative, "sha256": digest}]}).encode()
    (tmp_path / manifest).write_bytes(raw)
    monkeypatch.setitem(check.__globals__, "STATION_SHA256", hashlib.sha256(raw).hexdigest())
    assert not check([robot, manifest]).items
    assert check([robot]).items
    assert check([manifest]).items
    extra = checks["STATION_ASSETS"] + "unlisted.json"
    (tmp_path / extra).write_text("{}")
    assert check([robot, manifest, extra]).items
    model.write_bytes(data[:-1] + b"X")
    assert check([robot, manifest]).items
    model.write_bytes(data)
    (tmp_path / manifest).write_bytes(raw + b" ")
    assert check([robot, manifest]).items
