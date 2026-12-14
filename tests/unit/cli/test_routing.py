"""`r2s2r <command>` routes each stage command to its lazily imported module.

Most targets are replaced with fakes. The station help test also exercises both real parsers
without starting the station or probing hardware.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from r2s2r import __version__
from r2s2r.cli import collect
from r2s2r.cli.__main__ import PASSTHROUGH, build_parser, main

pytestmark = pytest.mark.fast

HEAVY = (
    "torch",
    "isaaclab",
    "mujoco",
    "rclpy",
    "r2s2r.train",
    "r2s2r.serve",
    "r2s2r.code_policy",
    "r2s2r.deploy.station",
)


def fake_module(monkeypatch, name: str, **attrs) -> types.ModuleType:
    """Install a fake module (and fake parents) under `name` in sys.modules."""
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def recorder(calls: list, result=0):
    def main(argv):
        calls.append(list(argv))
        return result

    return main


def test_version_reports_the_project_release(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out == f"r2s2r {__version__}\n"


def test_help_lists_the_five_stages_and_code_policy():
    text = build_parser().format_help()
    for entry in (
        "Real2Sim",
        "piper",
        "world",
        "Collect & Dataset",
        "dataset validate",
        "Train (GPU)",
        "train starvla",
        "Code-as-Policy",
        "code-policy",
        "Serve (GPU)",
        "serve starvla",
        "Deploy (station)",
        "deploy check",
        "deploy run",
    ):
        assert entry in text


@pytest.mark.parametrize("name", ["starvla", "policy"])
def test_removed_top_level_names_are_rejected(name, capsys):
    with pytest.raises(SystemExit) as exc:
        main([name, "--help"])
    assert exc.value.code == 2
    assert f"invalid choice: '{name}'" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["train", "serve"])
def test_policy_commands_only_accept_the_available_family(command, capsys):
    with pytest.raises(SystemExit) as exc:
        main([command, "unknown", "--help"])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "invalid choice" in error and "starvla" in error


def test_help_imports_no_heavy_module():
    code = (
        "import sys\n"
        "from r2s2r.cli.__main__ import build_parser\n"
        "build_parser().format_help()\n"
        f"heavy = [m for m in sys.modules if m.startswith({HEAVY!r})]\n"
        "print(','.join(heavy))\n"
    )
    src = str(Path(__file__).resolve().parents[3] / "src")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert out.stdout.strip() == ""


def test_dataset_validate_calls_validate_dataset(monkeypatch, capsys, tmp_path):
    seen = []

    def validate_dataset(path):
        seen.append(path)
        return {"ok": True, "episodes": 2}

    fake_module(monkeypatch, "r2s2r.datasets.inspect", validate_dataset=validate_dataset)
    assert main(["dataset", "validate", str(tmp_path)]) == 0
    assert seen == [tmp_path]
    assert json.loads(capsys.readouterr().out) == {"ok": True, "episodes": 2}


def test_dataset_validate_fails_on_a_failed_report(monkeypatch, capsys, tmp_path):
    fake_module(monkeypatch, "r2s2r.datasets.inspect", validate_dataset=lambda path: {"ok": False})
    assert main(["dataset", "validate", str(tmp_path)]) == 1
    capsys.readouterr()


@pytest.mark.parametrize(
    ("command", "module"),
    [("check", "r2s2r.deploy.station.station_check"), ("run", "r2s2r.deploy.station.run")],
)
def test_deploy_routes_to_the_station(monkeypatch, command, module):
    calls = []
    fake_module(monkeypatch, module, main=recorder(calls))
    assert main(["deploy", command, "--station", "s.json", "--dry-run"]) == 0
    assert calls == [["--station", "s.json", "--dry-run"]]


@pytest.mark.parametrize(("command", "option"), [("check", "--settings"), ("run", "--config")])
def test_deploy_help_reaches_real_station_parser(command, option):
    result = subprocess.run(
        [sys.executable, "-m", "r2s2r.cli", "deploy", command, "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert option in result.stdout


def test_deploy_returns_the_station_status(monkeypatch):
    fake_module(monkeypatch, "r2s2r.deploy.station.station_check", main=lambda argv: 3)
    assert main(["deploy", "check"]) == 3


@pytest.mark.parametrize(
    ("argv", "option"),
    [
        (["train"], "starvla"),
        (["train", "starvla"], "view"),
        (["train", "starvla", "train"], "--config-yaml"),
        (["serve"], "starvla"),
        (["serve", "starvla"], "--port"),
    ],
)
def test_gpu_command_help_without_station_or_frameworks(argv, option):
    code = (
        "import sys; sys.modules.update(dict.fromkeys(('r2s2r.cli.piper', 'torch', 'starVLA'))); "
        "from r2s2r.cli.__main__ import main; main(sys.argv[1:])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, *argv, "--help"], capture_output=True, text=True, check=True
    )
    assert "usage: r2s2r " + " ".join(argv) in result.stdout
    assert option in result.stdout


@pytest.mark.parametrize(
    ("argv", "module", "forwarded"),
    [
        (["train", "starvla"], "r2s2r.train.starvla.cli", ["export", "run", "package"]),
        (
            ["train", "starvla"],
            "r2s2r.train.starvla.cli",
            ["train", "--dataset", "two words", "--", "--trainer.max_train_steps", "7"],
        ),
        (["serve", "starvla"], "r2s2r.serve.starvla", ["package", "--port", "15000"]),
    ],
)
def test_policy_family_routes_and_preserves_status(monkeypatch, argv, module, forwarded):
    calls = []
    fake_module(monkeypatch, module, main=recorder(calls, 3))
    assert main([*argv, *forwarded]) == 3
    assert calls == [forwarded]


def test_code_policy_routes(monkeypatch):
    calls = []
    monkeypatch.setitem(PASSTHROUGH, "code-policy", recorder(calls))
    assert main(["code-policy", "doctor"]) == 0
    assert calls == [["doctor"]]


def test_collect_passes_through(monkeypatch):
    calls = []
    monkeypatch.setattr(collect, "main", recorder(calls))
    monkeypatch.setitem(PASSTHROUGH, "collect", collect.main)
    assert main(["collect", "status", "--run", "runs/demo"]) == 0
    assert calls == [["status", "--run", "runs/demo"]]


def test_collect_parses_its_own_argv(monkeypatch, tmp_path):
    seen = []
    fake_module(monkeypatch, "r2s2r.collect.pipeline.status", status=seen.append)
    assert collect.main(["status", "--run", str(tmp_path)]) == 0
    assert seen == [tmp_path]


@pytest.mark.parametrize("consent", [None, "", "NO", "0", "unknown"])
def test_collect_isaac_launcher_requires_explicit_runtime_consent(tmp_path, consent):
    repo = Path(__file__).resolve().parents[3]
    launcher = tmp_path / "isaaclab.sh"
    launcher.write_text("#!/usr/bin/env bash\necho unexpected-launch\n")
    launcher.chmod(0o700)
    env = {**os.environ, "ISAACLAB_SH": str(launcher), "ACCEPT_EULA": "Y"}
    env.pop("OMNI_KIT_ACCEPT_EULA", None)
    if consent is not None:
        env["OMNI_KIT_ACCEPT_EULA"] = consent
    result = subprocess.run(
        [str(repo / "tools/collect/isaac.sh"), "-c", "pass"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "OMNI_KIT_ACCEPT_EULA" in result.stderr
    assert "unexpected-launch" not in result.stdout


@pytest.mark.parametrize("consent", ["YES", "yEs", "y", "1"])
def test_collect_isaac_launcher_keeps_checkout_after_role_resets_pythonpath(
    tmp_path, monkeypatch, consent
):
    repo = Path(__file__).resolve().parents[3]
    launcher = tmp_path / "isaaclab.sh"
    launcher.write_text(
        '#!/usr/bin/env bash\n[[ "$1" == -p ]] || exit 2\nshift\n'
        'unset PYTHONPATH\nexec "$TEST_ISAAC_PYTHON" "$@"\n'
    )
    launcher.chmod(0o700)
    code = (
        "import json, os, sys, r2s2r; "
        "print(json.dumps([sys.executable, r2s2r.__file__, os.getcwd(), sys.argv[1:], "
        "os.environ['PYTHONPATH'], os.environ.get('OMNI_KIT_ACCEPT_EULA'), "
        "os.environ.get('ACCEPT_EULA')]))"
    )
    monkeypatch.delenv("ACCEPT_EULA", raising=False)
    result = subprocess.run(
        [str(repo / "tools/collect/isaac.sh"), "-c", code, "arg with spaces"],
        cwd=tmp_path,
        env={
            **os.environ,
            "ISAACLAB_SH": str(launcher),
            "OMNI_KIT_ACCEPT_EULA": consent,
            "TEST_ISAAC_PYTHON": sys.executable,
            "PYTHONPATH": str(tmp_path / "other-role"),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    python, module_file, cwd, argv, paths, runtime_eula, container_eula = json.loads(result.stdout)
    assert python == sys.executable
    assert Path(module_file).resolve() == repo / "src/r2s2r/__init__.py"
    assert Path(cwd).resolve() == repo
    assert argv == ["arg with spaces"]
    assert paths.split(os.pathsep) == [str(repo / "src"), str(repo), str(repo / ".local-deps")]
    assert runtime_eula == consent
    assert container_eula is None


def test_dataset_validate_fails_when_validation_raises(monkeypatch, capsys, tmp_path):
    def validate_dataset(path):
        raise ValueError("dataset is not self-consistent")

    fake_module(monkeypatch, "r2s2r.datasets.inspect", validate_dataset=validate_dataset)
    assert main(["dataset", "validate", str(tmp_path)]) == 1
    assert "not self-consistent" in capsys.readouterr().out
