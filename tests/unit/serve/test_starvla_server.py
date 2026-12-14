"""The StarVLA policy server with stand-ins for torch, StarVLA and the model (none is installed
here): the request check, the way of a request through the saved normalisation and the model, and
what stops the server before it serves."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from r2s2r.policies.starvla import data_config, package
from r2s2r.serve import starvla as server

pytestmark = pytest.mark.fast

STATE = np.linspace(-0.5, 0.5, 14, dtype=np.float32)
STATE_TRANSFORM = "examples.simBenchmarks.EvoDexBench.eval_files.starvla_policy.server"


def example(**changes) -> dict:
    views = [np.zeros((48, 64, 3), np.uint8) for _ in range(3)]
    return {"image": views, "lang": "put it in the basket", "state": STATE} | changes


def test_check_example_returns_the_state_as_one_row():
    state = server.check_example(example())
    assert state.shape == (1, 14) and state.dtype == np.float32
    np.testing.assert_array_equal(state[0], STATE)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"image": None}, "head, left wrist and right wrist"),
        ({"image": [np.zeros((48, 64, 3), np.uint8)] * 2}, "head, left wrist and right wrist"),
        ({"image": [np.zeros((48, 64), np.uint8)] * 3}, "RGB uint8"),
        ({"image": [np.zeros((48, 64, 3), np.float32)] * 3}, "RGB uint8"),
        ({"state": STATE[:13]}, "14 finite values"),
        ({"state": np.full(14, np.nan, np.float32)}, "14 finite values"),
        ({"state": np.zeros((2, 14), np.float32)}, "14 finite values"),
        ({"state": None}, "14 finite values"),
    ],
)
def test_check_example_refuses(changes, message):
    with pytest.raises(ValueError, match=message):
        server.check_example(example(**changes))


class Model:
    """Predicts chunks of ``action_horizon`` steps, 32 values wide as π0.5 pads them."""

    action_dim = 32
    cuda_graph_enabled = False  # the optional patch adds this to the PI0 base class
    num_inference_steps = 10

    def __init__(self, action_horizon: int) -> None:
        self.action_horizon = action_horizon
        self.placed: list = []
        self.requests: list = []

    def to(self, dtype):
        self.placed.append(dtype)
        return self

    def cuda(self):
        self.placed.append("cuda")
        return self

    def eval(self):
        self.placed.append("eval")
        return self

    def predict_action(self, examples, **kwargs):
        self.requests.append((examples, kwargs))
        chunk = np.arange(self.action_horizon * 32, dtype=np.float32)
        return {"normalized_actions": np.stack([chunk.reshape(-1, 32)] * len(examples))}


class PI05(Model):
    pass


class Processor:
    action_keys = list(data_config.ACTION_KEYS)
    state_keys = list(data_config.STATE_KEYS)
    action_key_dims = dict(data_config.ACTION_KEY_DIMS)
    state_key_dims = dict(data_config.STATE_KEY_DIMS)
    unnorm_key = "new_embodiment"
    available_unnorm_keys = ("new_embodiment",)

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.transform = types.SimpleNamespace(apply=self.transform_fields)

    def transform_fields(self, fields):
        result = {}
        for n, key in enumerate(self.state_keys):
            assert fields[key].dtype == np.float32
            assert fields[key].shape[-1] == self.state_key_dims[key]
            fields[key] += n + 1
            tensor = Mock()
            tensor.detach.return_value.cpu.return_value = fields[key]
            result[key] = tensor
        return dict(reversed(result.items()))

    def unapply_actions(self, chunk):
        return chunk * 2.0


def write_package(root, *, chunk_size: int = data_config.ACTION_HORIZON, **training):
    (root / "checkpoints").mkdir(parents=True)
    (root / package.WEIGHTS_FILE).write_bytes(b"weights")
    (root / package.CONFIG_FILE).write_text("framework: {name: PI05}\n")
    (root / package.STATISTICS_FILE).write_text(json.dumps({"new_embodiment": {}}))
    card = package.make_card(
        root, model_id="piper-pi05-test", framework="PI05", action_horizon=chunk_size, **training
    )
    (root / package.CARD_FILE).write_text(json.dumps(card))
    return root


@pytest.fixture
def starvla(monkeypatch, request):
    """Stand-ins for what ``PiperPolicy`` imports when it starts; returns the model it will load."""
    model = getattr(request, "param", PI05)(data_config.ACTION_HORIZON)
    loaded = []

    def from_pretrained(weights, config_overrides=None):
        loaded.append((weights, config_overrides))
        return model

    model.loaded = loaded
    stand_ins = {
        "torch": types.SimpleNamespace(bfloat16="bfloat16"),
        "deployment.model_server.policy_norm_processor": types.SimpleNamespace(
            PolicyNormProcessor=Processor
        ),
        STATE_TRANSFORM: None,  # the repository's examples/ may shadow the upstream namespace
        "starVLA.model.framework.VLM4A.PI05": types.SimpleNamespace(PI05=PI05),
        "starVLA.model.framework.base_framework": types.SimpleNamespace(
            baseframework=types.SimpleNamespace(from_pretrained=from_pretrained)
        ),
    }
    for name, module in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(data_config, "register", lambda: None)
    return model


def test_a_request_goes_through_the_saved_normalisation_and_back(starvla, tmp_path):
    root = write_package(tmp_path / "pkg")
    overrides = ["framework.tokenizer.model_path=t"]
    policy = server.PiperPolicy(root, overrides, use_bf16=True)
    assert starvla.loaded == [(str(root / package.WEIGHTS_FILE), overrides)]
    assert starvla.placed == ["bfloat16", "cuda", "eval"]

    physical = STATE.copy()
    reply = policy.predict_action(example(state=physical), unnorm_key="new_embodiment")

    ((sent,), kwargs) = starvla.requests[0]
    assert kwargs == {} and sent["lang"] == "put it in the basket" and len(sent["image"]) == 3
    offsets = np.repeat(np.arange(1, 5, dtype=np.float32), [6, 1, 6, 1])
    np.testing.assert_array_equal(sent["state"], (STATE + offsets)[None, :])
    np.testing.assert_array_equal(physical, STATE)
    normalised = np.arange(30 * 32, dtype=np.float32).reshape(30, 32)
    assert reply["actions"].shape == (1, 30, 14)  # 30 steps, the 14 values of the two arms
    np.testing.assert_array_equal(reply["actions"][0], normalised[:, :14] * 2.0)
    described = server.metadata(policy, seed=7)
    assert described["action_chunk_size"] == 30 and described["model_id"] == "piper-pi05-test"
    assert described["default_unnorm_key"] == "new_embodiment" and described["seed"] == 7
    with pytest.raises(ValueError, match="unknown dataset key 'bridge'"):
        policy.predict_action([example()], unnorm_key="bridge")
    with pytest.raises(ValueError, match="14 finite values"):
        policy.predict_action([example(state=STATE[:7])])
    assert len(starvla.requests) == 1  # a refused request never reaches the model


def test_images_of_another_size_than_the_training_images_are_refused(starvla, tmp_path):
    """π0.5 resizes whatever it gets; a policy trained on squashed 224 x 224 images would see a
    padded picture instead, without any error."""
    root = write_package(tmp_path / "pkg", image_size=(64, 48), include_state=True)
    policy = server.PiperPolicy(root, [], use_bf16=False)
    assert policy.predict_action(example())["actions"].shape == (1, 30, 14)  # 48 high, 64 wide
    squashed = [np.zeros((224, 224, 3), np.uint8) for _ in range(3)]
    with pytest.raises(ValueError, match="height 48 and width 64, got 224 x 224"):
        policy.predict_action(example(image=squashed))
    assert len(starvla.requests) == 1


def test_a_policy_trained_without_the_state_is_not_given_it(starvla, tmp_path):
    root = write_package(tmp_path / "pkg", image_size=(64, 48), include_state=False)
    policy = server.PiperPolicy(root, [], use_bf16=False)
    assert policy.predict_action(example())["actions"].shape == (1, 30, 14)
    ((sent,), _) = starvla.requests[0]
    assert "state" not in sent and sent["lang"] == "put it in the basket"
    with pytest.raises(ValueError, match="14 finite values"):  # the request is checked all the same
        policy.predict_action(example(state=STATE[:7]))


def test_the_tokenizer_of_the_package_replaces_the_training_machine_path(starvla, tmp_path):
    root = write_package(tmp_path / "pkg")
    (root / package.TOKENIZER_FILE).write_bytes(b"sentencepiece")
    server.PiperPolicy(root, ["framework.num_inference_steps=5"], use_bf16=False)
    ((_, overrides),) = starvla.loaded
    packaged = f"framework.tokenizer.model_path={(root / package.TOKENIZER_FILE).resolve()}"
    assert overrides == [packaged, "framework.num_inference_steps=5"]  # the caller's come last


def test_the_weights_are_checked_against_the_card_when_it_has_their_digest(
    starvla, tmp_path, caplog
):
    root = write_package(tmp_path / "pkg")
    with caplog.at_level("WARNING", logger=package.__name__):
        server.PiperPolicy(root, [], use_bf16=False)  # no digest: served, with a warning
    assert "no sha256" in caplog.text
    card = json.loads((root / package.CARD_FILE).read_text())
    card["weights"]["sha256"] = package.sha256(root / package.WEIGHTS_FILE)
    (root / package.CARD_FILE).write_text(json.dumps(card))
    server.PiperPolicy(root, [], use_bf16=False)
    (root / package.WEIGHTS_FILE).write_bytes(b"other weights")
    starvla.loaded.clear()
    with pytest.raises(ValueError, match="does not match the sha256"):
        server.PiperPolicy(root, [], use_bf16=False)
    assert starvla.loaded == []  # stopped before the model was built


def test_the_server_turns_its_loggers_back_on_after_starvla_silenced_them(starvla, tmp_path):
    """StarVLA's deployment code configures logging with disable_existing_loggers."""
    loggers = [logging.getLogger(package.__name__), server.log]
    for logger in loggers:
        logger.disabled = True
    server.PiperPolicy(write_package(tmp_path / "pkg"), [], use_bf16=False)
    assert not any(logger.disabled for logger in loggers)


def test_a_model_of_another_chunk_length_than_its_card_does_not_start(starvla, tmp_path):
    """π0.5 built with 50 steps on 30-step chunks returns 20 steps of padding as joint targets."""
    starvla.action_horizon = 50
    with pytest.raises(ValueError, match="predicts 50 steps per chunk, its card says 30"):
        server.PiperPolicy(write_package(tmp_path / "pkg"), [], use_bf16=True)
    assert starvla.placed == []  # stopped before the model went to the GPU


@pytest.mark.parametrize("chunk", [0, -1, 50])
def test_card_must_match_the_piper_training_horizon(starvla, tmp_path, chunk):
    starvla.action_horizon = chunk
    with pytest.raises(ValueError, match="expected a 30-step PiPER chunk"):
        server.PiperPolicy(write_package(tmp_path / "pkg", chunk_size=chunk), [], use_bf16=False)
    assert starvla.loaded == []


@pytest.mark.parametrize("shape", [(1, 29, 32), (1, 31, 32), (2, 30, 32), (1, 30, 13)])
def test_refuses_malformed_predictions_before_returning_actions(
    starvla, tmp_path, monkeypatch, shape
):
    policy = server.PiperPolicy(write_package(tmp_path / "pkg"), [], use_bf16=False)
    monkeypatch.setattr(
        starvla, "predict_action", lambda *a, **kw: {"normalized_actions": np.zeros(shape)}
    )
    with pytest.raises(ValueError, match="expected normalized actions"):
        policy.predict_action(example())


def test_a_missing_part_of_starvla_stops_the_start_not_the_first_request(
    starvla, tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, "deployment.model_server.policy_norm_processor", None)
    with pytest.raises(ImportError):
        server.PiperPolicy(write_package(tmp_path / "pkg"), [], use_bf16=True)
    assert starvla.loaded == []


@pytest.mark.parametrize("starvla", [Model], indirect=True)
def test_cuda_graph_refuses_pi0_even_if_it_has_the_patch(starvla, tmp_path):
    with pytest.raises(RuntimeError, match="PI05"):
        server.PiperPolicy(write_package(tmp_path / "pkg"), [], use_bf16=True, cuda_graph=True)
    assert not starvla.cuda_graph_enabled and starvla.placed == []


def test_eager_does_not_require_the_pi05_module_or_graph_patch(starvla, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "starVLA.model.framework.VLM4A.PI05", None)
    monkeypatch.delattr(Model, "cuda_graph_enabled")
    policy = server.PiperPolicy(write_package(tmp_path / "pkg"), [], use_bf16=False)
    policy.warmup()
    assert starvla.requests == []


def test_cuda_graph_requires_the_optional_patch(starvla, tmp_path, monkeypatch):
    monkeypatch.delattr(Model, "cuda_graph_enabled")
    with pytest.raises(RuntimeError, match="optional StarVLA patch"):
        server.PiperPolicy(write_package(tmp_path / "pkg"), [], use_bf16=True, cuda_graph=True)


@pytest.mark.parametrize(
    ("bf16", "steps", "error"),
    [(False, 10, "requires bf16"), (True, 0, "positive"), (True, -1, "positive")],
)
def test_invalid_cuda_graph_options_stop_startup(starvla, tmp_path, bf16, steps, error):
    starvla.num_inference_steps = steps
    with pytest.raises(ValueError, match=error):
        server.PiperPolicy(write_package(tmp_path / "pkg"), [], use_bf16=bf16, cuda_graph=True)
    assert not starvla.cuda_graph_enabled and starvla.placed == []


def test_cuda_graph_is_enabled_for_patched_pi05_with_bf16(starvla, tmp_path):
    server.PiperPolicy(write_package(tmp_path / "pkg"), [], use_bf16=True, cuda_graph=True)
    assert starvla.cuda_graph_enabled


def test_the_handshake_reports_the_package_control_rate(starvla, tmp_path):
    """The station client compares this with its model file's expected_control_hz."""
    policy = server.PiperPolicy(write_package(tmp_path / "pkg"), [], use_bf16=False)
    described = server.metadata(policy, seed=7)
    assert described["control_hz"] == policy.card.rate_hz == float(data_config.CONTROL_HZ)


@pytest.mark.parametrize("pinned", [True, False])
def test_handshake_identifies_actual_weights_once_per_start(starvla, tmp_path, monkeypatch, pinned):
    digest = hashlib.sha256(b"weights").hexdigest()
    root = write_package(tmp_path / "pkg", digest=digest if pinned else None)
    weights = root / package.WEIGHTS_FILE
    opened = []
    original_open = Path.open

    def observe_open(path, *args, **kwargs):
        if path == weights:
            opened.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe_open)
    policy = server.PiperPolicy(root, [], use_bf16=True)
    for seed in (7, 8):
        assert server.metadata(policy, seed)["weights_sha256"] == digest
    assert opened == [weights]
    if not pinned:
        weights.write_bytes(b"replaced")
        changed = server.PiperPolicy(root, [], use_bf16=True)
        assert (
            server.metadata(changed, 7)["weights_sha256"] == hashlib.sha256(b"replaced").hexdigest()
        )
        assert policy.card.weights.sha256 is None


def test_handshake_fingerprints_settings_without_exposing_them(starvla, tmp_path):
    def describe(root, overrides=(), bf16=True, graph=False):
        return server.metadata(server.PiperPolicy(root, list(overrides), bf16, graph), 42)

    root = write_package(tmp_path / "pkg")
    other = write_package(tmp_path / "other")
    for path in (root, other):
        (path / package.TOKENIZER_FILE).write_bytes(b"bundled")
    first = describe(root)["inference_sha256"]
    assert len(first) == 64 and int(first, 16) > 0
    assert describe(other)["inference_sha256"] == first
    resized = write_package(tmp_path / "resized", image_size=(64, 48))
    (resized / package.TOKENIZER_FILE).write_bytes(b"bundled")
    assert describe(resized)["inference_sha256"] != first
    assert describe(root, bf16=False)["inference_sha256"] != first
    assert describe(root, graph=True)["inference_sha256"] != first
    assert describe(root, ["framework.num_inference_steps=5"])["inference_sha256"] != first

    tokenizer = tmp_path / "independent.model"
    tokenizer.write_bytes(b"external")
    overrides = [f"{package.TOKENIZER_KEY}={tokenizer}", "example=private_marker"]
    handshake = describe(root, overrides)
    assert str(tmp_path) not in json.dumps(handshake) and "private_marker" not in json.dumps(
        handshake
    )
    tokenizer.write_bytes(b"changed")
    assert describe(root, overrides)["inference_sha256"] != handshake["inference_sha256"]


@pytest.mark.parametrize(
    "filename", [package.CONFIG_FILE, package.STATISTICS_FILE, package.TOKENIZER_FILE]
)
def test_handshake_tracks_changes_in_place(starvla, tmp_path, filename):
    root = write_package(tmp_path / "pkg")
    (root / package.TOKENIZER_FILE).write_bytes(b"tokenizer")
    first = server.PiperPolicy(root, [], use_bf16=True)
    (root / filename).write_bytes((root / filename).read_bytes() + b" ")
    second = server.PiperPolicy(root, [], use_bf16=True)
    assert first.weights_sha256 == second.weights_sha256
    assert first.inference_sha256 != second.inference_sha256


def test_tokenizer_from_training_config_when_the_package_has_no_copy(starvla, tmp_path):
    root = write_package(tmp_path / "pkg")
    tokenizer = tmp_path / "external.model"
    config = {"framework": {"tokenizer": {"model_path": str(tokenizer)}}}
    (root / package.CONFIG_FILE).write_text(json.dumps(config))
    tokenizer.write_bytes(b"original")
    first = server.PiperPolicy(root, [], use_bf16=True)
    tokenizer.write_bytes(b"changed")
    second = server.PiperPolicy(root, [], use_bf16=True)
    assert first.inference_sha256 != second.inference_sha256
