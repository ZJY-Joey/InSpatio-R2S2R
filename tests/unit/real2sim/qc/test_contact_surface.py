"""First-hit comparisons preserve the individual sampling phases and degenerate cases."""

import numpy as np
import pytest

from r2s2r.real2sim.qc.contact_surface import _reference, compare_hits

pytestmark = pytest.mark.fast


def _grids():
    return {
        f"{source}_{axis}_{size}_{side}": np.zeros((size, size))
        for source in ("visual", "physx")
        for axis in range(3)
        for size in (48, 96)
        for side in ("low", "high")
    }


def test_cross_phase_peak_cannot_hide_in_the_center_grid():
    grids = _grids()
    grids["physx_2_96_high"][0, 1] = 0.006
    phases = compare_hits(grids, np.zeros(3), np.ones(3))
    assert {k for k, v in phases.items() if not v["passed"]} == {"+-"}
    failed = phases["+-"]
    assert failed["p95_mm"] == 0
    assert failed["max_mm"] == 6
    np.testing.assert_allclose(failed["worst"]["visual_hit_m"], [1.5 / 96, 0.5 / 96, 0])
    assert failed["worst"]["outward_mm"] == 6


def test_one_sided_hits_use_the_union_and_no_hits_cannot_pass():
    grids = _grids()
    for key, value in grids.items():
        if key.startswith("visual"):
            value[:] = np.inf
    phases = compare_hits(grids, np.zeros(3), np.ones(3))
    for phase in phases.values():
        assert not phase["passed"] and phase["common_hits"] == 0
        assert phase["one_sided_pct"] == 100 and phase["p95_mm"] is None
    for value in grids.values():
        value[:] = np.nan
    for phase in compare_hits(grids, np.zeros(3), np.ones(3)).values():
        assert phase["union_hits"] == 0 and not phase["passed"]


def test_visual_hits_on_a_sloped_triangle():
    points = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 0.0]])
    low, high = _reference([(points, np.array([[0, 1, 2]]))], 2, np.zeros(3), np.ones(3), 4)
    assert low[0, 1] == pytest.approx(0.375)
    assert high[1, 0] == pytest.approx(0.125)
    assert not np.isfinite(low[-1, -1])
