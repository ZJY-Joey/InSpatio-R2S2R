"""`r2s2r.policies.starvla`: the dual-PiPER data config and the policy package, without StarVLA."""

from __future__ import annotations

import itertools
import json
import types

import pytest

from r2s2r.datasets import schema
from r2s2r.policies.starvla import data_config, package

pytestmark = pytest.mark.fast


def test_keys_cover_the_fourteen_columns_in_order():
    spans = list(data_config.SPLITS.values())
    assert spans[0][0] == 0 and spans[-1][1] == data_config.STATE_DIM == len(schema.JOINTS) == 14
    assert all(a[1] == b[0] for a, b in itertools.pairwise(spans))
    assert sum(data_config.STATE_KEY_DIMS.values()) == sum(data_config.ACTION_KEY_DIMS.values())
    assert data_config.VIDEO_KEYS == [
        "video.cam_high",
        "video.cam_left_wrist",
        "video.cam_right_wrist",
    ]
    config = data_config.ROBOT_TYPE_CONFIG_MAP[data_config.ROBOT_TYPE]
    assert config.action_indices == list(range(data_config.ACTION_HORIZON))
    assert data_config.DATASET_NAMED_MIXTURES[data_config.ROBOT_TYPE] == [
        (data_config.DATASET_NAME, 1.0, data_config.ROBOT_TYPE)
    ]
    with pytest.raises(ValueError):
        data_config.PiperAbsoluteQposConfig(0)


def test_register_updates_the_registries_in_place(monkeypatch):
    monkeypatch.setattr(data_config.PiperAbsoluteQposConfig, "embodiment_tag", "new_embodiment")
    configs, mixtures, tags = {"other": 1}, {}, {}
    registry = types.SimpleNamespace(
        ROBOT_TYPE_CONFIG_MAP=configs,
        DATASET_NAMED_MIXTURES=mixtures,
        ROBOT_TYPE_TO_EMBODIMENT_TAG=tags,
    )
    data_config.register(registry)
    data_config.register(registry)
    assert set(configs) == {"other", data_config.ROBOT_TYPE} and data_config.ROBOT_TYPE in mixtures
    assert tags == {data_config.ROBOT_TYPE: "new_embodiment"}


def write_package(root, **changes):
    (root / "checkpoints").mkdir(parents=True)
    (root / package.WEIGHTS_FILE).write_bytes(b"weights")
    (root / package.CONFIG_FILE).write_text("framework: {name: PI05}\n")
    (root / package.STATISTICS_FILE).write_text(json.dumps({"new_embodiment": {}}))
    card = package.make_card(root, model_id="piper-pi05-test", framework="PI05") | changes
    (root / package.CARD_FILE).write_text(json.dumps(card))
    return root


def test_a_complete_package_loads(tmp_path):
    card, weights = package.load_package(write_package(tmp_path / "pkg"))
    assert card.policy_type == "starvla" and card.action_size == 14 and card.rate_hz == 20
    assert card.action["chunk_size"] == 30 and weights.name == "model.safetensors"


def test_the_card_tells_how_the_policy_was_trained_to_be_asked(tmp_path):
    root = tmp_path / "pkg"
    (root / "checkpoints").mkdir(parents=True)
    (root / package.WEIGHTS_FILE).write_bytes(b"weights")
    card = package.make_card(
        root, model_id="m", framework="PI05", image_size=(640, 480), include_state=False
    )
    assert card["starvla"]["image_size"] == {"width": 640, "height": 480}
    assert card["starvla"]["include_state"] is False
    # (height, width), as the shape of a request image starts
    assert package.request_layout(package.validate_card(card)) == ((480, 640), False)
    older = package.make_card(root, model_id="m", framework="PI05")
    assert "image_size" not in older["starvla"] and "include_state" not in older["starvla"]
    assert package.request_layout(package.validate_card(older)) == (None, None)


@pytest.mark.parametrize(
    "section",
    [
        {"image_size": [640, 480]},
        {"image_size": {"width": 640}},
        {"image_size": {"width": 0, "height": 480}},
        {"include_state": "false"},
    ],
)
def test_a_malformed_training_record_is_refused(tmp_path, section):
    card = package.make_card(write_package(tmp_path / "pkg"), model_id="m", framework="PI05")
    card["starvla"] |= section
    (tmp_path / "pkg" / package.CARD_FILE).write_text(json.dumps(card))
    with pytest.raises(ValueError, match=r"starvla\.(image_size|include_state) must"):
        package.load_package(tmp_path / "pkg")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"policy_type": "unsupported"}, "policy_type"),
        ({"control_hz": None}, "control_hz"),
        ({"action_dim": 7}, "action_dim"),
        ({"weights": {"file": "checkpoints/model.pt", "sha256": "0" * 64}}, "safetensors"),
        ({"weights": {"file": package.WEIGHTS_FILE, "sha256": "0" * 64}}, "sha256"),
    ],
)
def test_bad_cards_are_refused(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        package.load_package(write_package(tmp_path / "pkg", **changes))


def test_a_card_without_a_digest_loads_with_a_warning(tmp_path, caplog):
    root = write_package(tmp_path / "pkg", weights={"file": package.WEIGHTS_FILE})
    with caplog.at_level("WARNING", logger=package.__name__):
        card, weights = package.load_package(root)
    assert card.weights.sha256 is None and weights == root / package.WEIGHTS_FILE
    assert "no sha256" in caplog.text


def test_pickles_and_missing_run_files_are_refused(tmp_path):
    root = write_package(tmp_path / "pkg")
    (root / "steps.pkl").write_bytes(b"\x80\x04.")
    with pytest.raises(ValueError, match="pickle"):
        package.load_package(root)
    (root / "steps.pkl").unlink()
    (root / package.STATISTICS_FILE).unlink()
    with pytest.raises(ValueError, match=r"dataset_statistics\.json"):
        package.load_package(root)
