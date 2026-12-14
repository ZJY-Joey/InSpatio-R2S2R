"""Public PiPER tasks use anonymous IDs and independent simulation layouts."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml

from r2s2r.real2sim.importers import object_packages

EXAMPLE = (
    Path(__file__).resolve().parents[3] / "examples/02_piper_workcell/code_policy_piper_retail"
)
IDS = ["obj_000022", "obj_000010"]


@pytest.fixture
def public(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    return importlib.import_module("prepare_public")


@pytest.fixture
def products(tmp_path):
    folder = tmp_path / "converted"
    records = []
    for name in IDS:
        target = folder / name
        target.mkdir(parents=True)
        package = target / "product.zip"
        xml = b"<mujoco/>"
        with ZipFile(package, "w") as archive:
            archive.writestr(f"{name}/sim/model.xml", xml)
        records.append(
            {
                "object_id": name,
                "mass_kg": 0.1,
                "bounds": {"3": {"size_mm": [60, 60, 90]}},
                "package_sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
                "xml_sha256": hashlib.sha256(xml).hexdigest(),
            }
        )
    (folder / "conversion.json").write_text(
        json.dumps(
            {
                "objects": records,
                "catalog_sha256": object_packages.resolve_pins(None)[0],
            }
        )
    )
    return folder


@pytest.mark.fast
def test_simulation_task_reuses_controls_and_keeps_the_judge(public, products, tmp_path):
    task = tmp_path / "public"
    assets = task / "assets"
    assets.mkdir(parents=True)
    (assets / "workcell.xml").write_bytes(b"<mujoco/>")
    result = public._task(task, products, IDS)
    assert result["dev_cases"] == 4
    original = yaml.safe_load((EXAMPLE / "task_contract.yaml").read_bytes())
    updated = yaml.safe_load((task / "task_contract.yaml").read_bytes())
    assert updated["hardware"]["mode"] == "sim_only" and "transport" not in updated["hardware"]
    assert updated["acceptance_criteria"] == original["acceptance_criteria"]
    for key in ("backend.py", "policies/qwen_pickbin.py"):
        assert (task / key).read_bytes() == (EXAMPLE / key).read_bytes()
    ev = updated["evaluation"]
    assert ev["sealed_case_sha256"] == original["evaluation"]["sealed_case_sha256"]
    assert not (task / ev["sealed_case_manifest"]).exists()
    dev = (task / ev["dev_case_manifest"]).read_bytes()
    assert hashlib.sha256(dev).hexdigest() == ev["dev_case_sha256"]
    cases = json.loads(dev)["cases"]
    assert [(c["product"], c["side"]) for c in cases] == [
        (name, side) for name in IDS for side in ("left", "right")
    ]
    assert [c["seed"] for c in cases] == [1, 2, 3, 4]
    assert [c["regime"] for c in cases] == ["public_left", "public_right"] * 2
    assert ev["dev_regimes"] == {"public_left": [1, 3], "public_right": [2, 4]}
    assert all(abs(c["item_xy_m"][0]) > 0.12 for c in cases)
    with ZipFile(task / updated["assets"]["source_archive"]) as archive:
        assert set(archive.namelist()) == {f"{name}/sim/model.xml" for name in IDS}


@pytest.mark.fast
@pytest.mark.parametrize(
    "fault", ["unknown", "duplicate", "package", "path", "catalog", "oversize"]
)
def test_invalid_public_input_does_not_publish(public, products, tmp_path, monkeypatch, fault):
    def fake_copy(_, assets):
        assets.mkdir()
        (assets / "workcell.xml").write_text("<mujoco/>")

    monkeypatch.setattr(public, "copy_workcell", fake_copy)
    ids = IDS.copy()
    manifest = products / "conversion.json"
    record = json.loads(manifest.read_text())
    package = products / ids[0] / "product.zip"
    if fault == "unknown":
        ids.append("obj_999999")
    elif fault == "duplicate":
        ids.append(ids[0])
    elif fault == "package":
        package.write_bytes(b"modified")
    elif fault == "path":
        with ZipFile(package, "a") as z:
            z.writestr(f"{ids[0]}/sim/../../other", b"bad")
        record["objects"][0]["package_sha256"] = hashlib.sha256(package.read_bytes()).hexdigest()
    elif fault == "catalog":
        record["catalog_sha256"] = "a" * 64
    else:
        record["objects"][0]["bounds"]["3"]["size_mm"][0] = 9999
    manifest.write_text(json.dumps(record))
    out = tmp_path / "new"
    with pytest.raises(ValueError):
        public.prepare(out, ids, objects=products, workcell=tmp_path / "cell")
    assert not out.exists()


@pytest.mark.mujoco
def test_policy_kinematics_path_is_relative_to_the_task(monkeypatch, tmp_path):
    import runpy
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "external-task"
    contract = yaml.safe_load((EXAMPLE / "task_contract.yaml").read_bytes())
    backend = runpy.run_path(str(EXAMPLE / "backend.py"))["PiperRetailPickBinBackend"]
    info = backend.task_info(SimpleNamespace(task_dir=folder, contract=contract))
    assert Path(info["robot"]["kinematics_model_abspath"]) == folder / "assets/robot.xml"
    assert (
        info["robot"]["kinematics_model_path_abspath"] == info["robot"]["kinematics_model_abspath"]
    )
    assert contract["robot"]["kinematics_model_path"] == "assets/robot.xml"
