"""`r2s2r piper observe` then `solve`, on a rendered synthetic recording (files only)."""

from __future__ import annotations

import json

import pytest

from r2s2r.cli.__main__ import main

pytestmark = pytest.mark.fast


def test_observe_then_solve_writes_calibrations_report_and_overlays(
    tmp_path, chain, synthetic, capsys
):
    station = synthetic.Station(chain, offsets_deg={"right": [0, 0, 1.2, 0, 0, 0]}, seed=10)
    rows = station.captures((("skeleton", 3), ("fit", 9), ("holdout", 2)))
    recording = station.write_recording(tmp_path / "recording", rows)
    observations = tmp_path / "observations.json"
    assert (
        main(["piper", "observe", "--recordings", str(recording), "--out", str(observations)]) == 0
    )
    observed = json.loads(capsys.readouterr().out)
    assert observed["by_camera"]["left"] == {"fit": 9, "holdout": 2, "skeleton": 3}
    out = tmp_path / "solved"
    args = [
        "piper",
        "solve",
        "--observations",
        str(observations),
        "--urdf",
        str(synthetic.ROOT / "tests/fixtures/piper_like_d435.urdf"),
        "--station",
        str(synthetic.STATION_JSON),
        "--compare-offsets",
        "--out",
        str(out),
    ]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["chosen_offsets"]["left"] == "rigid"
    assert result["chosen_offsets"]["right"] != "rigid"
    assert result["rms_px"]["rigid"]["left"]["holdout"] < 0.5
    assert result["rms_px"]["candidate"]["right"]["holdout"] < 0.5
    assert result["rms_px"]["rigid"]["right"]["holdout"] > 1.0
    rigid = json.loads((out / "calibration.json").read_text())
    candidate = json.loads((out / "calibration_candidate.json").read_text())
    assert rigid["spec"] == candidate["spec"] == "r2s2r.piper_station_calibration/v0"
    assert rigid["inputs"]["urdf"]["modified"] is False
    report = json.loads((out / "report.json").read_text())
    assert set(report["models"]) == {"rigid", "candidate"}
    assert "| left | holdout |" in (out / "report.md").read_text()
    assert (out / "overlays/rigid/holdout_left.png").is_file()
    assert (out / "overlays/candidate/holdout_right.png").is_file()
