"""Check PiPER client, publication and rollout rates for the supported station recipes."""

from __future__ import annotations

from pathlib import Path

import pytest

import r2s2r
from r2s2r.deploy.core.cfg import Config

MODELS = Path(r2s2r.__file__).parent / "deploy/runtime/configs/piper/models"


def load(name: str):
    return Config.fromfile(str(MODELS / f"{name}.py"))


def strategies(cfg) -> dict:
    return {name: (spec.type, dict(spec.args)) for name, spec in cfg.inference_strategies.items()}


def test_pi05_basket_20hz_is_the_20hz_30_step_recipe():
    cfg = load("pi05_basket_20hz")
    assert cfg.policy.type == "starvla"
    options = cfg.policy.backend_options
    assert list(options.camera_keys) == ["cam_high", "cam_left_wrist", "cam_right_wrist"]
    assert options.expected_control_hz == 20.0
    assert cfg.inference_cfg.publish_rate == 20
    assert cfg.rollout.storage.fps == 20
    assert strategies(cfg) == {
        "async": ("AsyncLinearOverlapInferStrategy", {}),
        "sync": ("BaseInferStrategy", {"execute_horizon": 15, "sync_wait_ignore_gripper": True}),
    }


@pytest.mark.parametrize(
    ("name", "publish_rate"),
    [("pi05_basket_17hz", 17), ("pi05_qpos", 30)],
)
def test_historical_files_keep_their_rates(name, publish_rate):
    """Legacy checkpoints keep their original rate without requiring handshake metadata."""
    cfg = load(name)
    assert cfg.policy.type == "starvla"
    assert cfg.inference_cfg.publish_rate == pytest.approx(publish_rate)
    assert cfg.rollout.storage.fps == pytest.approx(publish_rate)
    assert "expected_control_hz" not in cfg.policy.backend_options
