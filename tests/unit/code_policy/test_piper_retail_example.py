"""The PiPER retail pick-into-basket example: what is in git is consistent without its assets."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from r2s2r.code_policy.contract import validate_contract
from r2s2r.code_policy.evaluate import audit_policy_source

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = REPO_ROOT / "examples" / "02_piper_workcell" / "code_policy_piper_retail"
POLICY = EXAMPLE / "policies" / "qwen_pickbin.py"
MODELS = ("workcell.xml", "robot.xml", "bin_shallow.xml")

pytestmark = pytest.mark.fast


def _fetch_module():
    spec = importlib.util.spec_from_file_location("piper_retail_fetch", EXAMPLE / "fetch_assets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_original_assets_and_partial_copies_stay_out_of_git(tmp_path):
    # Check the example's actual rules, even when running from an unpacked source archive.
    env = {"PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=env, check=True)
    shutil.copyfile(EXAMPLE / ".gitignore", tmp_path / ".gitignore")
    files = {f"assets/{name}" for name in _fetch_module().expected()}
    files.update(f"assets/{name}" for name in MODELS)
    files |= {f"{name}.partial" for name in files}
    files.add("assets/.fetch-temp/items_catalog.json")
    result = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        cwd=tmp_path,
        env=env,
        input="\n".join(sorted(files | {"assets.sha256", "fetch_assets.py"})) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert set(result.stdout.splitlines()) == files


def test_the_contract_is_valid_and_names_the_repository_transport(tmp_path):
    # Validate the checked-in contract without requiring the original experiment files on the test host.
    for name in ("task_contract.yaml", "backend.py"):
        shutil.copyfile(EXAMPLE / name, tmp_path / name)
    assets = tmp_path / "assets"
    assets.mkdir()
    _, missing_model = validate_contract(tmp_path)
    assert any("robot.model_path does not exist" in err for err in missing_model.errors)
    (assets / "workcell.xml").write_text('<mujoco model="test"/>')
    meshes = tmp_path / "assets/meshes"
    _, missing = validate_contract(tmp_path)
    assert missing.errors == [f"assets.mesh_dir does not exist: {meshes}"]
    meshes.mkdir()
    contract, report = validate_contract(tmp_path)
    assert report.errors == []
    hardware = contract["hardware"]
    assert hardware["transport"] == "r2s2r.code_policy.transports.piper:PiperHardwareTransport"
    assert hardware["auto_execute_on_real_hardware"] is False
    assert hardware["require_check_only_before_execute"] is True
    evaluation = contract["evaluation"]
    assert sum(len(seeds) for seeds in evaluation["dev_regimes"].values()) == 220
    assert sum(len(seeds) for seeds in evaluation["sealed_regimes"].values()) == 220


def test_the_policy_reads_no_privileged_state():
    assert audit_policy_source(POLICY) == []


def test_no_machine_path_and_no_camera_serial_is_committed():
    contract = yaml.safe_load((EXAMPLE / "task_contract.yaml").read_text(encoding="utf-8"))
    paths = [
        contract["robot"]["model_path"],
        contract["robot"]["kinematics_model_path"],
        contract["assets"]["source_archive"],
        contract["evaluation"]["dev_case_manifest"],
        contract["evaluation"]["sealed_case_manifest"],
    ]
    assert not [p for p in paths if Path(p).is_absolute()]
    rig = (EXAMPLE / "assets" / "camera_rig.json").read_text(encoding="utf-8")
    assert rig.count('"serial": "<CAMERA_SERIAL>"') == rig.count('"serial"') == 3


def test_no_hardware_serial_is_committed():
    actuators = json.loads((EXAMPLE / "assets" / "actuator_response.json").read_text("utf-8"))
    assert set(actuators["can_adapter_serials"].values()) == {"<CAN_ADAPTER_SERIAL>"}
    # A USB adapter serial is 24 hex digits, a camera serial 12 decimal digits. The checksum list
    # is the one committed file that legitimately holds long hex strings.
    # Digits after a decimal point are part of a number, not a serial.
    serial = re.compile(r"(?<![0-9A-Fa-f.])(?:[0-9A-Fa-f]{24}|[0-9]{12})(?![0-9A-Fa-f.])")
    found = {}
    for folder in (EXAMPLE, EXAMPLE / "assets", EXAMPLE / "policies"):
        for path in sorted(folder.iterdir()):
            if path.suffix in {".json", ".yaml", ".py", ".md", ".xml"}:
                hits = serial.findall(path.read_text(encoding="utf-8"))
                if hits:
                    found[path.name] = len(hits)
    assert found == {}


def test_every_mesh_the_models_name_is_in_the_checksum_list():
    fetch = _fetch_module()
    listed = set(fetch.expected())
    lock = REPO_ROOT / "manifests/reference_assets.sha256"
    descriptions = {line.split("  ")[1] for line in lock.read_text().splitlines()}
    meshes = {name for name in listed if name.startswith("meshes/")}
    assert len(meshes) == 68
    assert "photo-pipeline-v2-selected-mjcf.zip" in listed
    for model in MODELS:
        path = EXAMPLE / "assets" / model
        assert path.relative_to(REPO_ROOT).as_posix() in descriptions
        if path.is_file():
            named = {"meshes/" + elem.attrib["file"] for elem in ET.parse(path).iter("mesh")}
            assert named and named <= meshes


def test_retail_metadata_pins_match_the_development_contract():
    fetch = _fetch_module()
    pins = fetch.expected()
    contract = yaml.safe_load((EXAMPLE / "task_contract.yaml").read_text(encoding="utf-8"))
    evaluation = contract["evaluation"]
    catalog = Path(contract["assets"]["items_catalog"]).relative_to("assets").as_posix()
    cases = Path(evaluation["dev_case_manifest"]).relative_to("assets").as_posix()
    assert set(fetch.METADATA) == {catalog, cases} <= pins.keys()
    assert pins[cases] == evaluation["dev_case_sha256"]
    assert evaluation["sealed_case_sha256"] not in pins.values()
    assert len(pins) == 73


@pytest.fixture
def retail_inputs(tmp_path, monkeypatch):
    fetch = _fetch_module()
    source = tmp_path / "source"
    source.mkdir()
    lock = tmp_path / "assets.sha256"
    with lock.open("w") as manifest:
        for name in (*fetch.METADATA, "example.obj"):
            (source / name).write_text(name)
            manifest.write(f"{fetch.sha256(source / name)}  {name}\n")
    monkeypatch.setattr(fetch, "LOCK", lock)
    return fetch, source, tmp_path / "dest"


@pytest.mark.parametrize("hub", ["hf", "modelscope"])
def test_hub_only_requests_and_installs_pinned_metadata(retail_inputs, monkeypatch, hub):
    fetch, source, dest = retail_inputs
    files = [f"metadata/piper_retail/V1.0/{name}" for name in fetch.METADATA]

    def download(command, *, check):
        assert check
        cache = Path(command[-3])
        if hub == "hf":
            expected = [
                "hf",
                "download",
                "org/data",
                *files,
                "--repo-type",
                "dataset",
                "--local-dir",
            ]
        else:
            expected = ["modelscope", "download", "--dataset", "org/data", *files, "--local_dir"]
        assert command == [*expected, str(cache), "--revision", "pinned"]
        shutil.copytree(source, cache / "metadata/piper_retail/V1.0")

    monkeypatch.setattr(subprocess, "run", download)
    fetch.main(["--hub", hub, "org/data", "--revision", "pinned"], dest=dest)
    assert {p.name for p in dest.iterdir()} == set(fetch.METADATA)
    fetch.main(["--group", "metadata", "--check"], dest=dest)
    with pytest.raises(SystemExit, match="1 asset files missing"):
        fetch.main(["--check"], dest=dest)
    fetch.main(["--group", "models", str(source)], dest=dest)
    fetch.main(["--check"], dest=dest)


def test_invalid_metadata_does_not_replace_either_file(retail_inputs):
    fetch, source, dest = retail_inputs
    args = ["--group", "metadata", str(source)]
    fetch.main(args, dest=dest)
    first, second = fetch.METADATA
    (dest / first).write_text("existing")
    (source / second).write_text("invalid")
    with pytest.raises(SystemExit, match="not a complete asset folder"):
        fetch.main(args, dest=dest)
    assert (dest / first).read_text() == "existing"
    assert (dest / second).read_text() == second
    with pytest.raises(SystemExit, match="missing or different"):
        fetch.main(["--group", "metadata", "--check"], dest=dest)


def test_hub_requires_a_revision_and_never_downloads_models(retail_inputs, monkeypatch):
    fetch, _, dest = retail_inputs
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected download"))
    for extra in (
        [],
        ["--group", "models", "--revision", "pinned"],
        ["--check", "--revision", "pinned"],
    ):
        with pytest.raises(SystemExit) as error:
            fetch.main(["--hub", "hf", "org/data", *extra], dest=dest)
        assert error.value.code == 2
    assert not dest.exists()


def test_fetch_copies_only_listed_files_and_refuses_a_wrong_source(tmp_path, monkeypatch, capsys):
    fetch = _fetch_module()
    source, dest = tmp_path / "source", tmp_path / "dest"
    (source / "meshes").mkdir(parents=True)
    (source / "meshes" / "a.obj").write_bytes(b"mesh")
    (source / "not_listed.py").write_text("raise SystemExit")
    lock = tmp_path / "assets.sha256"
    lock.write_text(f"{fetch.sha256(source / 'meshes' / 'a.obj')}  meshes/a.obj\n")
    monkeypatch.setattr(fetch, "LOCK", lock)

    fetch.main([str(source)], dest=dest)
    assert sorted(p.name for p in dest.rglob("*") if p.is_file()) == ["a.obj"]
    fetch.main(["--check"], dest=dest)

    (source / "meshes" / "a.obj").write_bytes(b"another mesh")
    shutil.rmtree(dest)
    with pytest.raises(SystemExit, match="not a complete asset folder"):
        fetch.main([str(source)], dest=dest)
    assert not dest.exists()
    assert "content differs: meshes/a.obj" in capsys.readouterr().out


@pytest.mark.mujoco
def test_one_simulated_episode_runs_when_the_assets_are_in_place(tmp_path, monkeypatch):
    fetch = _fetch_module()
    if fetch.problems(fetch.DEST, fetch.expected()):
        pytest.skip("original experiment files missing (see the PiPER retail README)")
    from r2s2r.code_policy.contract import write_binding
    from r2s2r.code_policy.evaluate import evaluate_policy

    task = tmp_path / "task"
    shutil.copytree(EXAMPLE, task, ignore=shutil.ignore_patterns("runs", "trials", "__pycache__"))
    # In simulation the policy finds the kinematics model relative to the task directory, as the
    # example's README runs it.
    monkeypatch.chdir(task)
    contract, report = validate_contract(task)
    write_binding(report, contract)
    scorecard, _, _ = evaluate_policy(
        task,
        Path("policies/qwen_pickbin.py"),
        split="dev",
        seeds_filter=[127],
        episode_timeout_s=600,
    )
    # Whether the episode succeeds differs between machines (README, Status); it must run to a
    # graded end.
    assert scorecard["summary"]["episodes"] == 1
