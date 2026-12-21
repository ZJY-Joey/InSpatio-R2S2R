"""Check the local row and column convention for an illustrative static layout."""

import numpy as np
import pytest

from r2s2r.real2sim.assembly.static_station import props

pytestmark = pytest.mark.fast


def test_goal_uses_tray_yaw_cell_and_floor():
    layout = {
        "tray": {
            "near_corner_xy_m": [1, 0],
            "yaw_deg": 90,
            "size_m": [0.21, 0.31, 0.10],
            "wall_m": 0.01,
            "bottom_m": 0.01,
            "rows": 2,
            "columns": 3,
            "rgb": [0] * 3,
        },
        "block": {
            "center_xy_m": [0.5, 0.6],
            "size_m": [0.05, 0.04, 0.06],
            "yaw_deg": 0,
            "rgb": [1] * 3,
        },
        "goal_cell_zero_based": [0, 2],
    }
    start = list(props(layout, False))[-1][1]
    goal = list(props(layout, True))[-1][1]
    np.testing.assert_allclose(start[:3, 3], [0.5, 0.6, 0.03])
    np.testing.assert_allclose(goal[:3, 3], [0.745, 0.055, 0.04])
    layout["block"]["size_m"][0] = 0.1
    with pytest.raises(ValueError, match="does not fit"):
        list(props(layout, True))
    layout["goal_cell_zero_based"] = [2, 0]
    with pytest.raises(ValueError, match="outside"):
        list(props(layout, True))
