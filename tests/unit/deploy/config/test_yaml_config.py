"""YAML configurations hold data only: loading one never runs code."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from r2s2r.deploy.core.cfg.config import Config

pytestmark = pytest.mark.fast


def test_a_yaml_config_loads(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("robot:\n  type: piper\n  rates: [20, 30.5]\nrecord: true\n", encoding="utf-8")
    config = Config.fromfile(str(path))
    assert config.robot.type == "piper"
    assert list(config.robot.rates) == [20, 30.5]
    assert config.record is True


def test_a_yaml_config_cannot_run_code(tmp_path: Path) -> None:
    created = tmp_path / "created"
    path = tmp_path / "config.yaml"
    path.write_text(f"x: !!python/object/apply:os.mkdir ['{created}']\n", encoding="utf-8")
    with pytest.raises(yaml.constructor.ConstructorError):
        Config.fromfile(str(path))
    assert not created.exists()
