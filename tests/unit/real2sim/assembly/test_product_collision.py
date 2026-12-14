"""Axial repair respects empty cavities and preserves the exact union in a cooking-only split."""

import numpy as np
import pytest

from r2s2r.real2sim.assembly.product_collision import fit_sections, hull, split_cooked_parts
from r2s2r.real2sim.assembly.product_profile import surface

pytestmark = pytest.mark.fast


def test_budgeted_waist_and_closed_hole():
    import trimesh

    shape = {
        "sections_m": [[0, 0.02, 0.02], [0.02, 0.01, 0.01], [0.04, 0.02, 0.02]],
        "axis": "z",
        "sides": 12,
    }
    p, f, _ = surface(shape)
    one, a = fit_sections(p, f, 2, 1)
    two, b = fit_sections(p, f, 2, 2)
    assert len(one) == 1 and len(two) == 2
    assert b["hull_volume_m3"] < a["hull_volume_m3"]
    assert b["visual_volume_m3"] == pytest.approx(b["hull_volume_m3"], rel=1e-7)
    ring = trimesh.creation.annulus(r_min=0.012, r_max=0.02, height=0.03)
    with pytest.raises(ValueError, match="loops"):
        fit_sections(ring.vertices, ring.faces, 2, 20)


def test_cooking_split_keeps_the_authored_volume():
    p, _, _ = surface(
        {"sections_m": [[0, 0.02, 0.015], [0.05, 0.02, 0.015]], "axis": "x", "sides": 12}
    )
    v, f, volume = hull(p)
    measured = {"p": {"inward_plane_error_mm": 0.2, "outward_plane_error_mm": 0}}
    pieces, diagnostic = split_cooked_parts({"p": (v, f)}, measured, 0, 2)
    assert len(pieces) == 2 and diagnostic["splits"][0]["part"] == "p"
    assert sum(hull(points)[2] for points, _ in pieces) == pytest.approx(volume, rel=1e-7)
    assert all(np.all(np.max(points, axis=0) <= np.max(v, axis=0) + 1e-12) for points, _ in pieces)
