"""Check the release role table and its editable project launchers."""

import runpy
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.fast


def test_roles_reference_available_extras_constraints_and_checks():
    tool = runpy.run_path(str(ROOT / "tools/image/roles.py"))
    table = tool["table"]()
    extras = tool["read_toml"](ROOT / "pyproject.toml")["project"]["optional-dependencies"]
    for role in table["roles"].values():
        assert set(role.get("extras", ())) <= extras.keys()
        for name in role.get("constraints", ()):
            assert (ROOT / name).is_file()
    for check in table["checks"]:
        assert check["role"] in check["needs"]
        assert set(check["needs"]) <= table["roles"].keys()


def test_isaac_install_does_not_persist_consent(tmp_path, monkeypatch):
    monkeypatch.setenv("R2S2R_VENVS", str(tmp_path))
    monkeypatch.delenv("ACCEPT_NVIDIA_OMNIVERSE_EULA", raising=False)
    roles = runpy.run_path(str(ROOT / "tools/image/roles.py"))
    calls = []
    monkeypatch.setitem(roles["install"].__globals__, "run", lambda cmd, **kw: calls.append(cmd))
    with pytest.raises(SystemExit, match="ACCEPT_NVIDIA_OMNIVERSE_EULA"):
        roles["install"]("isaacsim")
    assert not calls

    monkeypatch.setenv("ACCEPT_NVIDIA_OMNIVERSE_EULA", "yes")
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES")
    monkeypatch.setenv("ACCEPT_EULA", "Y")
    venv = tmp_path / "isaacsim"
    venv.mkdir()
    roles["install"]("isaacsim")
    assert "editables>=0.3" in calls[1]
    script = (venv / roles["ACTIVATE"]).read_text()
    assert "ISAACLAB_SH=" in script
    assert "EULA" not in script


def test_isaac_probes_use_the_callers_runtime_consent(tmp_path, monkeypatch):
    monkeypatch.setenv("R2S2R_VENVS", str(tmp_path / "venvs"))
    monkeypatch.setenv("R2S2R_IMAGE_DIR", str(tmp_path / "image"))
    roles = runpy.run_path(str(ROOT / "tools/image/roles.py"))
    venv = tmp_path / "venvs/isaacsim"
    venv.mkdir(parents=True)
    (venv / roles["ACTIVATE"]).touch()
    probes = []

    def fake_probe(argv, *, env, **kwargs):
        probes.append(env)
        return subprocess.CompletedProcess(argv, 0, stdout='{"problems": []}', stderr="")

    monkeypatch.setattr(subprocess, "run", fake_probe)
    monkeypatch.setenv("ACCEPT_NVIDIA_OMNIVERSE_EULA", "yes")
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    monkeypatch.delenv("ACCEPT_EULA", raising=False)
    assert "OMNI_KIT_ACCEPT_EULA" not in roles["environment"]("isaacsim")
    with pytest.raises(SystemExit, match="OMNI_KIT_ACCEPT_EULA"):
        roles["finish"]("test")
    assert not (tmp_path / "image").exists()
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "no")
    with pytest.raises(SystemExit, match="OMNI_KIT_ACCEPT_EULA"):
        roles["selftest"](tmp_path / "out", skip_tests=True, strict=True)
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit, match="OMNI_KIT_ACCEPT_EULA"):
        roles["probe"]("isaacsim")
    assert not probes
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "y")
    assert roles["probe"]("isaacsim") == {"problems": []}
    assert probes[0]["OMNI_KIT_ACCEPT_EULA"] == "y"
    assert "ACCEPT_EULA" not in probes[0]


def test_real2sim_role_installs_and_activates_project(tmp_path, monkeypatch):
    venvs = tmp_path / "venvs"
    image = tmp_path / "image"
    monkeypatch.setenv("R2S2R_VENVS", str(venvs))
    monkeypatch.setenv("R2S2R_IMAGE_DIR", str(image))
    roles = runpy.run_path(str(ROOT / "tools/image/roles.py"))
    role = roles["spec"]("real2sim")
    assert "real2sim" in role["extras"]
    assert "requirements/real2sim.txt" in role["constraints"]
    venv = venvs / "real2sim"
    (venv / "bin").mkdir(parents=True)
    (venv / roles["ACTIVATE"]).write_text(roles["activation"]("real2sim", role))
    calls = []
    namespace = roles["finish"].__globals__
    monkeypatch.setitem(namespace, "run", calls.append)
    monkeypatch.setitem(namespace, "freeze", lambda role: "")
    monkeypatch.setitem(namespace, "probe", lambda role: {"problems": []})
    roles["finish"]("test")
    assert calls == [
        [
            "uv",
            "pip",
            "install",
            "--python",
            venv / "bin/python",
            "--no-deps",
            "--no-build-isolation",
            "-e",
            ROOT,
        ]
    ]
    cli = venv / "bin/r2s2r"
    cli.write_text('#!/bin/sh\ntest -z "${PYTHONPATH:-}" && echo "$@"\n')
    cli.chmod(0o755)
    monkeypatch.setenv("PYTHONPATH", "/unwanted")
    result = subprocess.run(
        [image / "bin/r2s2r-real2sim", "world", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "world --help"
