"""The tracked station files hold no station's identity; the station's *.local.yaml wins."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from r2s2r.hardware.piper.ros2 import cameras
from r2s2r.hardware.piper.ros2.config import (
    PLACEHOLDER_PREFIX,
    load_settings,
    prefer_local,
    resolve_adapters,
)

pytestmark = pytest.mark.fast

DRIVER = Path(__file__).resolve().parents[5] / "src/r2s2r/hardware/piper/ros2"
# USB-CAN adapter serials are 24 hex digits, D435 serials 12 digits.
SERIAL_LIKE = re.compile(r"\b(?:[0-9A-Fa-f]{24}|\d{12})\b")


@pytest.mark.parametrize("name", ["four_arm.yaml", "camera_bindings.yaml"])
def test_tracked_station_files_hold_placeholders_only(name: str) -> None:
    text = (DRIVER / name).read_text()
    assert not SERIAL_LIKE.search(text)
    assert PLACEHOLDER_PREFIX in text


def test_no_serial_like_value_in_the_driver_directory() -> None:
    for path in DRIVER.rglob("*"):
        if path.is_file() and path.suffix in (".yaml", ".py", ".md", ".json"):
            if path.name.endswith(".local.yaml"):
                continue  # station files; git ignores them
            assert not SERIAL_LIKE.search(path.read_text()), path


def test_template_loads_but_cannot_resolve_hardware() -> None:
    settings = load_settings(DRIVER / "four_arm.yaml")
    assert all(s.startswith(PLACEHOLDER_PREFIX) for s in settings.adapters.values())
    with pytest.raises(ValueError, match=r"placeholder.*four_arm\.local\.yaml"):
        resolve_adapters(settings, {"can0": "0123"})


def test_template_camera_serials_are_placeholders() -> None:
    bindings = yaml.safe_load((DRIVER / "camera_bindings.yaml").read_text())
    serials = [camera["serial"] for camera in bindings["cameras"].values()]
    assert len(set(serials)) == 3
    assert all(s.startswith(cameras.PLACEHOLDER_PREFIX) for s in serials)


def test_prefer_local_uses_the_station_file_when_present(tmp_path: Path) -> None:
    base = tmp_path / "four_arm.yaml"
    base.write_text((DRIVER / "four_arm.yaml").read_text())
    assert prefer_local(base) == base
    local = tmp_path / "four_arm.local.yaml"
    local.write_text(
        "extends: four_arm.yaml\nadapters:\n"
        '  left_leader: "A"\n  left_follower: "B"\n  right_leader: "C"\n  right_follower: "D"\n'
    )
    assert prefer_local(base) == local
    settings = load_settings(prefer_local(base))
    assert resolve_adapters(settings, {"can0": "A", "can1": "B", "can2": "C", "can3": "D"}) == {
        "left_leader": "can0",
        "left_follower": "can1",
        "right_leader": "can2",
        "right_follower": "can3",
    }


def test_camera_bindings_prefer_the_station_file(tmp_path: Path, monkeypatch) -> None:
    template = tmp_path / "camera_bindings.yaml"
    template.write_text("schema_version: 1\n")
    monkeypatch.setattr(cameras, "DEFAULT_BINDINGS", template)
    assert cameras.default_bindings() == template
    local = tmp_path / "camera_bindings.local.yaml"
    local.write_text("schema_version: 1\n")
    assert cameras.default_bindings() == local
