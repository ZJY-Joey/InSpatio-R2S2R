"""The public PiPER workcell must build without the retail archive or a running simulator."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

EXAMPLE = (
    Path(__file__).resolve().parents[3] / "examples/02_piper_workcell/code_policy_piper_retail"
)


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    return importlib.import_module("build_workcell")


@pytest.mark.fast
def test_public_workcell_inputs_and_protected_output(builder, tmp_path):
    inputs = builder._inputs()
    assert "camera_calibration.json" in inputs and len(inputs["station"]) == 64
    with pytest.raises(FileExistsError):
        builder.build(tmp_path)


@pytest.mark.mujoco
def test_public_workcell_from_usd(builder, tmp_path):
    pytest.importorskip("pxr.Usd")
    import mujoco

    cache = tmp_path / "workcell"
    builder.build(cache)
    assets = cache / "assets"
    station = mujoco.MjModel.from_xml_path(str(assets / "workcell.xml"))
    assert station.nq == 16 and station.nu == 14 and station.neq == 2
    assert station.nexclude == 86
    assert {station.camera(i).name for i in range(station.ncam)} == {
        "front",
        "left_wrist",
        "right_wrist",
    }
    for side in ("left", "right"):
        assert [station.joint(f"{side}_joint{i}").type[0] for i in range(1, 7)] == [
            mujoco.mjtJoint.mjJNT_HINGE
        ] * 6
    table = station.geom("table_collision")
    assert table.pos[2] + table.size[2] == pytest.approx(-0.00015, abs=1e-7)
    assert table.contype[0] != 0
    assert station.geom("LeftWall").contype[0] == 0
    basket = mujoco.MjSpec.from_file(str(assets / "bin_shallow.xml"))
    basket.body("bin_shallow").add_freejoint()
    model = basket.compile()
    assert model.body("bin_shallow").mass[0] == pytest.approx(0.25)
    assert (model.geom_group == 3).sum() == 5
    assert model.geom("bin_shallow_Floor").size[2] * 2 == pytest.approx(0.0025)
    assert not (assets / "items_catalog.json").exists()
    with (assets / "robot.xml").open("a") as stream:
        stream.write("<!-- modified -->")
    with pytest.raises(ValueError, match="SHA-256"):
        builder.copy_workcell(cache, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()
