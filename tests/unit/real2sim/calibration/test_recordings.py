"""Calibration recordings are read as the capture runtime wrote them; intrinsics untouched."""

from __future__ import annotations

import json
import re

import pytest

from r2s2r.real2sim.calibration import recordings

pytestmark = pytest.mark.fast

K = [[604.5, 0.0, 321.75], [0.0, 604.25, 247.5], [0.0, 0.0, 1.0]]


def write(folder, rows, fx=604.5):
    folder.mkdir()
    camera = {
        "serial": "not-copied",
        "width": 640,
        "height": 480,
        "K": [[fx, 0.0, 321.75], K[1], K[2]],
        "D": [0.0] * 5,
        "distortion": "distortion.inverse_brown_conrady",
        "depth_unit_m": 0.001,
    }
    session = {"cameras": dict.fromkeys(("front", "left", "right"), camera), "meta": {"x": 1}}
    (folder / "session.json").write_text(json.dumps(session))
    (folder / "captures.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    return folder


def row(label="left-003-L-S01", kind="skeleton", q=(0.1,) * 6):
    frames = [
        {"camera": "left", "sample": 1, "rgb": f"{label}/left-01-rgb.png"},
        {"camera": "front", "sample": 0, "rgb": f"{label}/front-00-rgb.png"},
        {"camera": "left", "sample": 0, "rgb": f"{label}/left-00-rgb.png"},
    ]
    return {
        "arm": "left",
        "id": "L-S01",
        "kind": kind,
        "label": label,
        "q_rad": list(q),
        "frames": frames,
    }


def test_a_recording_is_read_as_recorded(tmp_path):
    cameras, captures, provenance = recordings.load_recording(write(tmp_path / "rec", [row()]))
    assert cameras["front"].record()["K"] == K and cameras["left"].record()["D"] == [0.0] * 5
    assert cameras["right"].distortion == "distortion.inverse_brown_conrady"
    assert "not-copied" not in json.dumps(cameras["front"].record())
    (capture,) = captures
    assert capture.session == "rec" and capture.kind == "skeleton" and capture.direction is None
    assert capture.frames == {
        "front": ("left-003-L-S01/front-00-rgb.png",),
        "left": ("left-003-L-S01/left-00-rgb.png", "left-003-L-S01/left-01-rgb.png"),
    }
    assert provenance["captures"] == 1 and len(provenance["session_sha256"]) == 64


def test_recordings_must_agree_on_intrinsics(tmp_path):
    a = write(tmp_path / "a", [row("left-003-L-S01")])
    b = write(tmp_path / "b", [row("left-005-L-S02")], fx=605.0)
    with pytest.raises(ValueError, match="intrinsics differ"):
        recordings.load_recordings([a, b])
    c = write(tmp_path / "c", [row("left-005-L-S02")])
    _, captures, provenance = recordings.load_recordings([a, c])
    assert [x.session for x in captures] == ["a", "c"] and len(provenance) == 2


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ([row(kind="calib")], "unknown arm or kind"),
        ([row(q=())], "invalid joint angles"),
        ([row(q=(0.1, float("nan")))], "invalid joint angles"),
        ([row(), row("left-005-L-S02", q=(0.1,) * 7)], "invalid joint angles"),  # one arm, one DOF
    ],
)
def test_unknown_kinds_and_bad_joint_angles_are_refused(tmp_path, bad, message):
    with pytest.raises(ValueError, match=message):
        recordings.load_recording(write(tmp_path / "rec", bad))


def test_any_joint_count_is_read_and_a_foreign_spec_is_refused(tmp_path):
    seven = [row(q=(0.1,) * 7), row("left-005-L-S02", q=(0.2,) * 7)]
    _, captures, _ = recordings.load_recording(write(tmp_path / "seven", seven))
    assert [len(c.q_rad) for c in captures] == [7, 7]
    folder = write(tmp_path / "tagged", [row()])
    session = json.loads((folder / "session.json").read_text())
    (folder / "session.json").write_text(json.dumps({**session, "spec": recordings.RECORDING_SPEC}))
    assert len(recordings.load_recording(folder)[1]) == 1
    (folder / "session.json").write_text(json.dumps({**session, "spec": "other/v9"}))
    with pytest.raises(ValueError, match=re.escape(f"not a {recordings.RECORDING_SPEC}")):
        recordings.load_recording(folder)
