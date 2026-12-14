"""Closed volume is a separate claim; coincident optical surfaces cannot pass it."""

import pytest

from r2s2r.real2sim.qc.product_formats import _liquid


@pytest.mark.fast
def test_liquid_volume_and_coincident_interfaces():
    import trimesh

    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box(extents=[0.02] * 3), node_name="liquid")
    scene.add_geometry(trimesh.creation.box(extents=[0.03] * 3), node_name="shell")
    config = {"liquid_node": "liquid", "shell_node": "shell", "target_ml": 8}
    good = _liquid(scene, config)
    assert good["status"] == "PASS" and good["mesh_volume_ml"] == pytest.approx(8)
    assert _liquid(scene, {**config, "target_ml": 10})["status"] == "FAIL"
    assert _liquid(scene, {**config, "liquid_node": "unknown"})["status"] == "UNVERIFIED"
    scene.add_geometry(trimesh.creation.box(extents=[0.02] * 3), node_name="coincident")
    overlap = _liquid(scene, {**config, "shell_node": "coincident"})
    assert overlap["status"] == "FAIL" and overlap["coincident_area_mm2"] > 0
