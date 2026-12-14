"""The control-rate check of `r2s2r eval`: task, station model file, server handshake and dataset."""

from __future__ import annotations

import json

import pytest

from r2s2r.eval import rates
from r2s2r.eval.launch import precheck_rates
from r2s2r.eval.model_cfg import load_model
from r2s2r.eval.policies.r2s2r_client import R2s2rPolicy
from r2s2r.eval.run import build_parser

pytestmark = pytest.mark.fast

MODELS = "deploy/runtime/configs/piper/models"


def test_rates_stated_by_the_station_model_files():
    assert R2s2rPolicy.static_rates(f"{MODELS}/pi05_basket_20hz.py") == {
        rates.PUBLISH_RATE: 20.0,
        rates.CONFIG_EXPECTED: 20.0,
    }
    assert R2s2rPolicy.static_rates(f"{MODELS}/pi05_basket_17hz.py") == {rates.PUBLISH_RATE: 17.0}
    overridden = R2s2rPolicy.static_rates(
        f"{MODELS}/pi05_basket_20hz.py", {"expected_control_hz": 17}
    )
    assert overridden == {rates.PUBLISH_RATE: 20.0, rates.CONFIG_EXPECTED: 17.0}
    with pytest.raises(rates.RateMismatchError, match=rates.CONFIG_EXPECTED):
        rates.check_rates(overridden)


def test_period_based_station_config():
    cfg = {"policy": {"backend_options": {"period_s": 0.05}}}
    assert rates.config_rates(cfg) == {rates.CONFIG_PERIOD: pytest.approx(20.0)}


def test_rates_stated_by_handshakes():
    assert rates.handshake_rates({"period_s": 0.05}) == {rates.SERVER_PERIOD: pytest.approx(20.0)}
    assert rates.handshake_rates({"control_hz": 20}) == {rates.SERVER_RATE: 20.0}
    assert rates.handshake_rates({"server_name": "starvla"}) == {}
    assert rates.handshake_rates(None) == {}


def test_agreeing_sources_pass():
    sources = rates.rate_sources(
        20.0,
        R2s2rPolicy.static_rates(f"{MODELS}/pi05_basket_20hz.py"),
        {"control_hz": 20},
        20,
    )
    assert set(sources) == {
        rates.TASK,
        rates.PUBLISH_RATE,
        rates.CONFIG_EXPECTED,
        rates.SERVER_RATE,
        rates.DATASET,
    }
    record = rates.check_rates(sources)
    assert record["ok"] and not record["allowed_mismatch"] and record["spread_hz"] < 1e-9


@pytest.mark.parametrize(
    ("task_hz", "model_file", "handshake", "fps", "odd_one"),
    [
        (20.0, "pi05_basket_17hz.py", {"control_hz": 20}, 20, rates.PUBLISH_RATE),
        (20.0, "pi05_basket_20hz.py", {"period_s": 0.06}, 20, rates.SERVER_PERIOD),  # 60 ms package
        (20.0, "pi05_basket_20hz.py", {"control_hz": 17}, 20, rates.SERVER_RATE),
        (20.0, "pi05_basket_20hz.py", {"control_hz": 20}, 30, rates.DATASET),
        (30.0, "pi05_basket_20hz.py", {"control_hz": 20}, 20, rates.TASK),
    ],
)
def test_any_disagreeing_source_stops_the_evaluation(task_hz, model_file, handshake, fps, odd_one):
    sources = rates.rate_sources(
        task_hz, R2s2rPolicy.static_rates(f"{MODELS}/{model_file}"), handshake, fps
    )
    with pytest.raises(rates.RateMismatchError, match="--allow-rate-mismatch") as error:
        rates.check_rates(sources)
    assert odd_one in str(error.value)
    for name, value in sources.items():  # every source is listed with its value
        assert f"{name}: {value:.4f} Hz" in str(error.value)


def test_an_allowed_mismatch_is_recorded():
    sources = rates.rate_sources(20.0, R2s2rPolicy.static_rates(f"{MODELS}/pi05_basket_17hz.py"))
    record = rates.check_rates(sources, allow_mismatch=True)
    assert not record["ok"] and record["allowed_mismatch"]
    assert record["spread_hz"] == pytest.approx(20.0 - 17.0)
    assert record["sources_hz"][rates.TASK] == 20.0
    assert "evaluating anyway" in rates.describe(record)


def test_the_tolerance_is_a_hundredth_of_a_hertz():
    assert rates.check_rates({"a": 20.0, "b": 20.0099})["ok"]
    with pytest.raises(rates.RateMismatchError):
        rates.check_rates({"a": 20.0, "b": 20.0101})
    assert rates.check_rates({})["ok"]


def test_the_cli_flag_reaches_policy_and_launch():
    parser = build_parser()
    common = ["--model", "m.json", "--layouts", "runs/x"]
    assert parser.parse_args(["policy", *common, "--allow-rate-mismatch"]).allow_rate_mismatch
    assert not parser.parse_args(["policy", *common]).allow_rate_mismatch
    launch = parser.parse_args(["launch", *common, "--gpus", "0", "--allow-rate-mismatch"])
    assert launch.allow_rate_mismatch


def _model(tmp_path, station_file: str, dataset=None):
    raw = {
        "name": "m",
        "r2s2r_config": f"{MODELS}/{station_file}",
        "server": {"command": ["r2s2r", "serve", "starvla", "/pkg", "--port", "{port}"]},
    }
    if dataset is not None:
        raw["data"] = {"dataset": str(dataset)}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return load_model(path)


def test_launch_checks_the_rates_before_starting_any_server(tmp_path):
    plan = {"task": "pick_place_basket_train", "control_hz": 20}
    assert precheck_rates(_model(tmp_path, "pi05_basket_20hz.py"), plan, False)["ok"]
    with pytest.raises(rates.RateMismatchError, match=rates.TASK):
        precheck_rates(_model(tmp_path, "pi05_basket_17hz.py"), plan, False)
    record = precheck_rates(_model(tmp_path, "pi05_basket_17hz.py"), plan, True)
    assert record["allowed_mismatch"]


def test_launch_reads_the_dataset_rate(tmp_path):
    meta = tmp_path / "dataset" / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"fps": 30}), encoding="utf-8")
    (meta / "episodes.jsonl").write_text("", encoding="utf-8")
    (meta / "inspatio_episodes.jsonl").write_text("", encoding="utf-8")
    model = _model(tmp_path, "pi05_basket_20hz.py", tmp_path / "dataset")
    with pytest.raises(rates.RateMismatchError, match=rf"{rates.DATASET}: 30\.0000 Hz"):
        precheck_rates(model, {"control_hz": 20}, False)
