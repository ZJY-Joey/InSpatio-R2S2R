"""Build the distributions offline without reading any locally installed assets."""

import runpy
import shutil
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RETAIL = Path("examples/02_piper_workcell/code_policy_piper_retail")
REFERENCE_ASSETS = Path("manifests/reference_assets.sha256")
REPLAY = Path("tests/fixtures/agilex_dataset")
TABLE = Path("src/r2s2r/real2sim/qc/reconstruction_table.usda")
NOTICES = ("LICENSE", "NOTICE", "THIRD_PARTY.md", "third_party.yaml")
PUBLIC = (
    *map(Path, NOTICES),
    Path("pyproject.toml"),
    Path("README.md"),
    Path("src/r2s2r/__init__.py"),
    TABLE,
    REFERENCE_ASSETS,
    RETAIL / "assets.sha256",
    RETAIL / "fetch_assets.py",
    RETAIL / "task_contract.yaml",
)
MARKER = b"private distribution test placeholder"
pytestmark = pytest.mark.fast


@pytest.fixture(params=[True, False], ids=["with-gitignore", "without-gitignore"])
def private_paths(tmp_path, monkeypatch, request):
    """Stage public inputs and stand-ins for a developer's local files in a fresh checkout."""
    project = tmp_path / "project"
    ignore_files = (Path(".gitignore"), RETAIL / ".gitignore") if request.param else ()
    for path in (*PUBLIC, *ignore_files):
        (project / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, project / path)

    assets = runpy.run_path(str(project / RETAIL / "fetch_assets.py"))["expected"]()
    private = {RETAIL / "assets" / path for path in assets}
    for line in (project / REFERENCE_ASSETS).read_text(encoding="utf-8").splitlines():
        private.add(Path(line.split("  ", 1)[1]))
    # A pull can leave untracked assets behind at the old path without its .gitignore.
    private.add(Path("examples/02_real_robot_deployment/code_policy_piper_retail/assets/robot.xml"))
    private.add(Path("examples/03_real_robot_deployment/code_policy_piper_retail/assets/robot.xml"))
    private.add(REPLAY / "data/chunk-000/episode_000000.parquet")
    for name in ("info.json", "tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl"):
        private.add(REPLAY / "meta" / name)
    videos = REPLAY / "videos/chunk-000"
    for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        private.add(videos / f"observation.images.{camera}" / "episode_000000.mp4")
    # Also exercise interrupted copies left next to the final asset paths.
    private |= {path.with_name(path.name + ".partial") for path in private}
    private.add(Path("MUJOCO_LOG.TXT"))
    for folder in ("evaluation_only", "runs", "trials", "deliverables"):
        private.add(RETAIL / folder / "case" / "result.json")
    for path in private:
        assert not path.is_absolute() and ".." not in path.parts
        (project / path).parent.mkdir(parents=True, exist_ok=True)
        (project / path).write_bytes(MARKER)

    monkeypatch.chdir(project)
    return private


def test_sdist_keeps_public_files_and_excludes_local_assets(tmp_path, private_paths):
    from hatchling.build import build_sdist

    with tarfile.open(tmp_path / build_sdist(str(tmp_path))) as archive:
        paths = {Path(entry.name.split("/", 1)[1]) for entry in archive if entry.isfile()}
    leaked = paths & private_paths
    assert not leaked
    assert set(PUBLIC) <= paths


@pytest.mark.usefixtures("private_paths")
def test_wheel_contains_notices_and_runtime_assets(tmp_path):
    from hatchling.build import build_wheel

    with zipfile.ZipFile(tmp_path / build_wheel(str(tmp_path))) as wheel:
        assert wheel.read(TABLE.relative_to("src").as_posix()) == (ROOT / TABLE).read_bytes()
        notices = {Path(p).name: p for p in wheel.namelist() if ".dist-info/licenses/" in p}
        assert set(NOTICES) <= notices.keys()
        for name in NOTICES:
            assert wheel.read(notices[name]) == (ROOT / name).read_bytes()
        assert all(wheel.read(p) != MARKER for p in wheel.namelist())
