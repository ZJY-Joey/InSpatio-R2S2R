"""`tools/upstreams.py`: an upstream is checked out at its pinned commit, patched and verified
before anything is installed, and requirements/upstreams.yaml with its patches stays usable."""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.fast

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/upstreams.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("r2s2r_tools_upstreams", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up while building the class
    spec.loader.exec_module(module)
    return module


upstreams = _load_tool()


def git(*args: str, cwd: Path) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return result.stdout


@pytest.fixture(autouse=True)
def isolated_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """No user or system Git settings (signing, hooks, URL rewrites) and a fixed identity."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.com")


@pytest.fixture
def upstream(tmp_path: Path):
    """A pinned commit that is no longer its branch tip, and our change to it as a patch."""
    repo = tmp_path / "upstream"
    repo.mkdir()
    git("init", "--quiet", "--initial-branch=main", cwd=repo)
    git("commit", "--allow-empty", "--quiet", "-m", "parent of pin", cwd=repo)
    original = "STEPS = 10\n\n\ndef run():\n    return STEPS\n"
    (repo / "model.py").write_text(original, encoding="utf-8")
    git("add", "-A", cwd=repo)
    git("commit", "--quiet", "-m", "base", cwd=repo)
    pinned = git("rev-parse", "HEAD", cwd=repo).strip()

    changed = "STEPS = 10\n\n\ndef run(graph=False):\n    return STEPS\n"
    (repo / "model.py").write_text(changed, encoding="utf-8")
    (repo / "server.py").write_text("PORT = 10093\n", encoding="utf-8")
    git("add", "-A", cwd=repo)
    tree = git("write-tree", cwd=repo).strip()
    diff = git("-c", "diff.suppressBlankEmpty=true", "diff", "--cached", "--no-color", cwd=repo)
    git("reset", "--quiet", "--hard", cwd=repo)
    (repo / "README.md").write_text("later upstream work\n", encoding="utf-8")
    git("add", "-A", cwd=repo)
    git("commit", "--quiet", "-m", "later", cwd=repo)

    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    patch = patch_dir / "demo-0001-graph-flag.patch"
    patch.write_text(f"Add a graph flag.\n\n{diff}", encoding="utf-8")
    entry = upstreams.Upstream(
        name="demo", repo=repo.as_uri(), branch="main", commit=pinned, tree=tree
    )
    return entry, patch_dir


def test_prepare_checks_out_patches_and_verifies(upstream, tmp_path: Path) -> None:
    entry, patch_dir = upstream
    dest = tmp_path / "cache" / "demo"
    assert upstreams.prepare(entry, dest, patch_dir) == "prepared"
    assert git("rev-parse", "HEAD", cwd=dest).strip() == entry.commit
    assert git("rev-parse", "HEAD^", cwd=dest) == git(
        "rev-parse", f"{entry.commit}^", cwd=tmp_path / "upstream"
    )
    assert git("write-tree", cwd=dest).strip() == entry.tree
    assert "def run(graph=False):" in (dest / "model.py").read_text(encoding="utf-8")
    assert (dest / "server.py").is_file()
    assert not (dest / "README.md").exists()  # later upstream work is not part of the pin
    assert [path.name for path in dest.parent.iterdir()] == ["demo"]  # no work directory left
    assert upstreams.prepare(entry, dest, patch_dir) == "reused"


def test_a_result_other_than_the_recorded_tree_leaves_nothing(upstream, tmp_path: Path) -> None:
    entry, patch_dir = upstream
    cache = tmp_path / "cache"
    with pytest.raises(upstreams.UpstreamError, match=f"hashes to tree {entry.tree}"):
        upstreams.prepare(dataclasses.replace(entry, tree="0" * 40), cache / "demo", patch_dir)
    assert list(cache.iterdir()) == []


def test_a_patch_that_does_not_apply_leaves_nothing(upstream, tmp_path: Path) -> None:
    entry, patch_dir = upstream
    patch = patch_dir / "demo-0001-graph-flag.patch"
    text = patch.read_text(encoding="utf-8")
    patch.write_text(text.replace("STEPS = 10", "STEPS = 11"), encoding="utf-8")
    cache = tmp_path / "cache"
    with pytest.raises(upstreams.UpstreamError, match="git apply"):
        upstreams.prepare(entry, cache / "demo", patch_dir)
    assert list(cache.iterdir()) == []


def test_a_checkout_with_other_edits_is_left_alone(upstream, tmp_path: Path) -> None:
    entry, patch_dir = upstream
    dest = tmp_path / "cache" / "demo"
    upstreams.prepare(entry, dest, patch_dir)
    (dest / "model.py").write_text("STEPS = 20\n", encoding="utf-8")
    with pytest.raises(upstreams.UpstreamError, match="has edits beyond the patches"):
        upstreams.prepare(entry, dest, patch_dir)
    assert (dest / "model.py").read_text(encoding="utf-8") == "STEPS = 20\n"


def test_a_checkout_with_added_files_is_left_alone(upstream, tmp_path: Path) -> None:
    """A module added to the source changes what an editable install runs, as an edit does."""
    entry, patch_dir = upstream
    dest = tmp_path / "cache" / "demo"
    upstreams.prepare(entry, dest, patch_dir)
    (dest / "plugins").mkdir()
    (dest / "plugins" / "extra.py").write_text("STEPS = 20\n", encoding="utf-8")
    with pytest.raises(upstreams.UpstreamError, match=r"not in the pinned tree: plugins/extra\.py"):
        upstreams.prepare(entry, dest, patch_dir)
    assert (dest / "plugins" / "extra.py").is_file()
    (dest / "plugins" / "extra.py").unlink()
    # What importing and installing the source leave behind is not an addition, nor is what the
    # checkout's own ignore rules name.
    for left_behind in ("__pycache__/model.cpython-312.pyc", "demo.egg-info/PKG-INFO", "runs/log"):
        (dest / left_behind).parent.mkdir()
        (dest / left_behind).write_bytes(b"\x00")
    with pytest.raises(upstreams.UpstreamError, match=r"not in the pinned tree: runs/log"):
        upstreams.prepare(entry, dest, patch_dir)
    (dest / ".git" / "info" / "exclude").write_text("runs/\n", encoding="utf-8")
    assert upstreams.prepare(entry, dest, patch_dir) == "reused"


def test_a_checkout_of_another_user_is_reported_as_such(
    upstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Git answers nothing about such a checkout, which used to read as "is at no commit"."""
    entry, patch_dir = upstream
    dest = tmp_path / "cache" / "demo"
    upstreams.prepare(entry, dest, patch_dir)
    refusal = subprocess.CompletedProcess(
        [], 128, "", f"fatal: detected dubious ownership in repository at '{dest}'"
    )
    run_git = upstreams.git

    def git_refusing_to_read(*args: str, **kwargs):
        return refusal if args[0] == "rev-parse" else run_git(*args, **kwargs)

    monkeypatch.setattr(upstreams, "git", git_refusing_to_read)
    with pytest.raises(upstreams.UpstreamError, match="belongs to another user"):
        upstreams.prepare(entry, dest, patch_dir)
    assert (dest / "model.py").is_file()  # left alone


def test_a_commit_the_repository_lacks_is_reported(upstream, tmp_path: Path) -> None:
    entry, patch_dir = upstream
    missing = dataclasses.replace(entry, commit="1" * 40)
    with pytest.raises(upstreams.UpstreamError, match="has no commit"):
        upstreams.prepare(missing, tmp_path / "cache" / "demo", patch_dir)


def test_patch_names_carry_their_order(tmp_path: Path) -> None:
    (tmp_path / "demo-graph-flag.patch").write_text("", encoding="utf-8")
    entry = upstreams.Upstream(
        name="demo", repo="unused", branch="main", commit="0" * 40, tree="0" * 40
    )
    with pytest.raises(upstreams.UpstreamError, match=re.escape("demo-<NNNN>-<topic>.patch")):
        entry.patches(tmp_path)


def test_the_recorded_patches_survive_the_pre_commit_hooks() -> None:
    """pre-commit strips trailing whitespace and rewrites line endings in text files; a patch it
    changed would no longer reproduce the recorded tree."""
    recorded = upstreams.load()
    assert recorded["starvla"].patches()
    for entry in recorded.values():
        for patch in entry.patches():
            text = patch.read_bytes().decode("utf-8")
            assert "\r" not in text, patch.name
            assert text.endswith("\n"), patch.name
            assert all(line == line.rstrip() for line in text.splitlines()), patch.name


def test_the_manifest_reads_the_same_without_pyyaml(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = upstreams.load()
    monkeypatch.setitem(sys.modules, "yaml", None)  # `import yaml` now raises ImportError
    assert upstreams.load() == recorded


def test_list_names_each_pinned_commit_and_its_patches() -> None:
    result = subprocess.run(
        [sys.executable, str(TOOL), "list"], capture_output=True, text=True, check=True
    )
    for entry in upstreams.load().values():
        assert entry.commit[:12] in result.stdout
        for patch in entry.patches():
            assert patch.name in result.stdout
