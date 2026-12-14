"""The fixture identity and compiled neighbor poses are part of a reproducible sweep."""

import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

from r2s2r.real2sim.qc.product_motion import _fixture, _fixture_scene, _product, _sites


@pytest.mark.fast
def test_unknown_fixture_is_rejected_before_import(tmp_path):
    path = tmp_path / "fixture.py"
    path.write_text("raise RuntimeError('executed')", encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        _fixture(path, tmp_path)


@pytest.mark.fast
def test_fixed_probe_sites_cover_body_and_ends():
    assert len(list(_sites((0.05, 0.05, 0.2)))) == 6
    assert sorted({offset for _, _, offset in _sites((0.16, 0.03, 0.02))}) == [
        -0.45,
        -0.35,
        0,
        0.35,
        0.45,
    ]


@pytest.mark.mujoco
def test_neighbor_is_free_and_preserves_its_inertia(tmp_path):
    import mujoco

    path = tmp_path / "item.xml"
    path.write_text(
        '<mujoco><worldbody><body><freejoint/><geom type="box" size=".021234567891 .03 .04" mass=".2"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    models = {name: _product(path) for name in ("target", "other")}
    poses = {"target": np.array([0, 0, np.pi / 2]), "other": np.array([0.2, 0, 0])}
    fixture = SimpleNamespace(
        entry=lambda file: ET.parse(file).getroot(),
        vec=lambda values: " ".join(str(x) for x in values),
        native=lambda root: mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")),
    )
    root, mapping = _fixture_scene("target", models, poses, fixture, tmp_path)
    compiled = fixture.native(root)
    assert compiled.nbody == 3 and compiled.njnt == 2
    neighbor = compiled.body(mapping["other"])
    np.testing.assert_allclose(neighbor.pos, [0, -0.2, 0.001], atol=1e-7)
    assert neighbor.mass[0] == pytest.approx(0.2)
