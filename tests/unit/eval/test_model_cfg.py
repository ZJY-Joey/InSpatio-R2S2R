"""Model configs of `r2s2r eval`: the shipped templates and the checks of load_model."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

import r2s2r
from r2s2r.eval.model_cfg import ServerCfg, load_model
from r2s2r.eval.policies.r2s2r_client import load_station_config
from r2s2r.eval.rates import config_rates

pytestmark = pytest.mark.fast

PACKAGE = Path(r2s2r.__file__).resolve().parent
TEMPLATES = sorted((PACKAGE / "eval" / "configs").glob("*.json"))


def test_shipped_model_templates():
    assert [path.name for path in TEMPLATES] == ["starvla_pi05_20hz.json"]
    assert not load_model(TEMPLATES[0]).client["backend_options"]  # Use the station defaults.


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda path: path.name)
def test_templates_load_and_point_to_20hz_station_files(path):
    model = load_model(path)
    assert model.policy == "r2s2r" and model.name == path.stem
    station_file = PACKAGE / model.client["config"]
    assert station_file.is_file() and station_file.name.endswith("_20hz.py")
    rates = config_rates(
        load_station_config(model.client["config"], model.client["backend_options"])
    )
    assert rates and all(value == pytest.approx(20.0) for value in rates.values())
    argv = model.server.argv(18001)
    assert argv[:3] == ["r2s2r", "serve", path.stem.split("_")[0]] and "18001" in argv
    assert "{port}" not in " ".join(argv)


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda path: path.name)
def test_templates_are_portable(path):
    """Keep the templates free of machine paths and internal hosts."""
    text = path.read_text(encoding="utf-8")
    for forbidden in ("/mnt/", "/home/", "/Users/", "/data/", "PYTHONPATH"):
        assert forbidden not in text
    model = load_model(path)
    assert model.placeholders() == ["<DATASET_DIR>", "<PACKAGE_DIR>"]
    assert model.placeholders(server=False) == ["<DATASET_DIR>"]
    with pytest.raises(ValueError, match="<PACKAGE_DIR>"):
        model.check_resolved()


def _write(tmp_path: Path, **raw) -> Path:
    path = tmp_path / "model.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_a_resolved_config_and_its_record(tmp_path):
    path = _write(
        tmp_path,
        name="starvla_pi05_train6",
        note="six products",
        r2s2r_config="deploy/runtime/configs/piper/models/pi05_basket_20hz.py",
        backend_options={"expected_control_hz": 20.0},
        server={
            "command": ["r2s2r", "serve", "starvla", "/packages/pi05", "--port", "{port}"],
            "env": {"OMP_NUM_THREADS": "4"},
            "startup_timeout_s": 60,
        },
        data={"source": "simulation", "only": {"sku": ["Capture_RI_003"]}},
    )
    model = load_model(path)
    model.check_resolved()
    assert model.server == ServerCfg(
        command=("r2s2r", "serve", "starvla", "/packages/pi05", "--port", "{port}"),
        env={"OMP_NUM_THREADS": "4"},
        startup_timeout_s=60.0,
    )
    record = model.record()
    assert record["name"] == model.name and record["policy"] == model.policy
    assert record["data"] == model.data
    assert len(record["config_sha256"]) == 64
    assert "server" not in record and "client" not in record
    assert str(path) not in json.dumps(record) and "six products" not in json.dumps(record)


def test_private_settings_affect_resume_without_being_logged(tmp_path):
    path = _write(
        tmp_path,
        name="demo",
        note="private-note",
        r2s2r_config=str(tmp_path / "station.py"),
        backend_options={"nested": [{"value": "private-client"}]},
        server={
            "command": ["demo", "--secret=private-arg", "--key", "private-value", "{port}"],
            "cwd": str(tmp_path),
            "env": {"CUSTOM": "private-env"},
        },
        data={
            "source": "simulation",
            "dataset": str(tmp_path / "dataset"),
            "only": {"sku": ["example"], "other": ["private-subset"]},
            "extra": {"nested": ["private-data"]},
        },
    )
    model = load_model(path)
    record = model.record()
    raw = json.dumps(record)
    assert "private-" not in raw and str(tmp_path) not in raw
    assert record["data"] == {"source": "simulation", "only": {"sku": ["example"]}}
    assert model.server.argv(1234) == [
        "demo",
        "--secret=private-arg",
        "--key",
        "private-value",
        "1234",
    ]
    assert model.server.env == {"CUSTOM": "private-env"}
    assert replace(model, note="other", path="elsewhere").record() == record
    variants = (
        replace(model, server=replace(model.server, env={"CUSTOM": "new"})),
        replace(model, server=replace(model.server, command=("different", "{port}"))),
        replace(model, server=replace(model.server, cwd="elsewhere")),
        replace(model, client={"config": "another.py"}),
        replace(model, data={**model.data, "dataset": "other"}),
    )
    for other in variants:
        assert other.record()["config_sha256"] != record["config_sha256"]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"name": "m", "r2s2r_config": "x.py", "extra": 1}, "unknown keys"),
        ({"name": "bad/name", "r2s2r_config": "x.py"}, "folder name"),
        ({"name": "m", "policy": "code_policy"}, "unknown policy"),
        ({"name": "m"}, "needs r2s2r_config"),
        ({"name": "m", "r2s2r_config": "x.py", "server": {"command": ["serve"]}}, "{port}"),
        ({"name": "m", "r2s2r_config": "x.py", "server": {"command": []}}, "non-empty"),
        (
            {"name": "m", "r2s2r_config": "x.py", "server": {"command": ["{port}"], "gpu": 0}},
            "unknown server keys",
        ),
        ({"name": "m", "r2s2r_config": "x.py", "data": []}, "data must be an object"),
    ],
)
def test_invalid_configs_are_refused(tmp_path, raw, message):
    with pytest.raises(ValueError, match=message):
        load_model(_write(tmp_path, **raw))
