"""Check the camera sampling gate and its independent pose-cache diagnostic."""

from types import SimpleNamespace

import numpy as np
import pytest

from r2s2r.collect.acceptance.probe import (
    MAX_CONTACT_LAYOUTS,
    _approach_path_is_clear,
    _cached_optical_pose,
    _camera_motion,
    _pose_change,
    _select_layout,
    angle_deg,
    wrist_link,
)
from r2s2r.collect.experts.context import EpisodeSpec, LayoutInfeasible
from r2s2r.collect.experts.planning.gripper_geometry import ee_clears_item

pytestmark = pytest.mark.fast


def pose(x=0.0, degrees=0.0):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0, x], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def frame(live, expected, cached):
    live_m, live_deg = _pose_change(expected, live)
    cache_m, cache_deg = _pose_change(expected, cached) if cached is not None else (None, None)
    return {
        "live_frame_pose": live,
        "live_position_error_m": live_m,
        "live_angle_error_deg": live_deg,
        "pose": cached,
        "position_error_m": cache_m,
        "angle_error_deg": cache_deg,
    }


def motion(before, after, *, fixed=False, rgb_delta=10):
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    return _camera_motion(before, after, rgb, rgb + rgb_delta, fixed=fixed)


@pytest.mark.parametrize(
    ("cached", "diagnostic"),
    [
        (pose(), "stale"),
        (pose(0.017, 9), "aligned"),
        (pose(0.030, 9), "mismatch"),
        (None, "unavailable"),
    ],
)
def test_moving_wrist_accepts_live_mount_and_records_cache(cached, diagnostic):
    target = pose(0.017, 9)
    result = motion(frame(pose(), pose(), pose()), frame(target, target, cached))
    assert result["sampling_pass"] and result["cache_diagnostic"] == diagnostic
    assert result["live_translation_m"] == pytest.approx(0.017)
    assert result["live_angle_deg"] == pytest.approx(9)
    if diagnostic == "stale":
        assert result["translation_m"] == result["angle_deg"] == 0.0


@pytest.mark.parametrize(
    ("fixed", "initial", "live", "expected", "rgb_delta", "accepted"),
    [
        (False, pose(), pose(), pose(), 10, False),  # frozen wrist
        (False, pose(0.005), pose(0.017, 9), pose(0.017, 9), 10, False),  # bad rest mount
        (False, pose(), pose(0.022, 9), pose(0.017, 9), 10, False),  # shifted mount
        (False, pose(), pose(0.017, 11), pose(0.017, 9), 10, False),  # rotated mount
        (False, pose(), pose(0.017, 9), pose(0.017, 9), 0, False),  # frozen wrist RGB
        (True, pose(), pose(0.0001), pose(), 10, False),  # drifting top mount
        (True, pose(), pose(degrees=0.02), pose(), 10, False),
        (True, pose(), pose(), pose(), 0, False),  # frozen top RGB
        (True, pose(), pose(), pose(), 10, True),
    ],
)
def test_live_pose_and_rgb_gate_even_if_cache_matches(
    fixed, initial, live, expected, rgb_delta, accepted
):
    before = frame(initial, pose(), pose())
    result = motion(before, frame(live, expected, expected), fixed=fixed, rgb_delta=rgb_delta)
    assert result["sampling_pass"] is accepted


def test_cache_read_error_is_preserved():
    class Sensor:
        @property
        def data(self):
            raise RuntimeError("pose cache unavailable")

    assert _cached_optical_pose(Sensor()) == (None, "RuntimeError: pose cache unavailable")


def test_angle_deg_and_optical_frame():
    from r2s2r.collect.acceptance.probe import OPTICAL_TO_USD

    assert angle_deg(pose(degrees=30)[:3, :3]) == pytest.approx(30)
    assert angle_deg(np.eye(3)) == pytest.approx(0)
    assert np.array_equal(OPTICAL_TO_USD, np.diag([1.0, -1.0, -1.0, 1.0]))


def test_wrist_link_is_read_from_the_calibration():
    model = {"T_world_optical": np.eye(4), "T_link6_optical": np.eye(4), "intrinsics": {}}
    assert wrist_link(model) == ("link6", "T_link6_optical")


def test_layout_selection_only_retries_unreachable_candidates():
    spec = EpisodeSpec("probe", "sample", 41, {"sku": "sample-box"}, attempt=2)
    rejected = []

    def prepare(current, side):
        assert side == current.variant["arm"] == "left"
        assert current.seed == spec.seed
        if current.attempt < 4:
            raise LayoutInfeasible("no approach")
        return "prepared"

    selected, result = _select_layout(spec, "left", prepare, rejected)
    assert (selected.attempt, result) == (4, "prepared")
    assert rejected == [
        {"attempt": 2, "reason": "no approach"},
        {"attempt": 3, "reason": "no approach"},
    ]
    assert spec.variant == {"sku": "sample-box"}


def test_layout_selection_is_bounded_and_does_not_retry_other_errors():
    spec = EpisodeSpec("probe", "sample", 41, {"sku": "sample-box"})
    rejected = []

    def unreachable(current, side):
        raise LayoutInfeasible("no approach")

    with pytest.raises(LayoutInfeasible, match="right: no reachable contact layout"):
        _select_layout(spec, "right", unreachable, rejected)
    assert [row["attempt"] for row in rejected] == list(range(MAX_CONTACT_LAYOUTS))

    def broken(current, side):
        raise RuntimeError("bad mount")

    with pytest.raises(RuntimeError, match="bad mount"):
        _select_layout(spec, "right", broken, rejected)
    assert len(rejected) == MAX_CONTACT_LAYOUTS


def test_grasp_approach_rejects_a_camera_collision_between_clear_endpoints():
    pre, grasp = pose(), pose(0.075)
    item_pose = np.eye(4)
    # A point on the camera envelope reaches this obstacle 30 mm into the approach.
    item_pose[:3, 3] = [-0.061, -0.075, -0.091]
    bounds = np.array([[-0.001] * 3, [0.001] * 3])
    item = SimpleNamespace(pose=item_pose, bounds_m=bounds)
    assert all(ee_clears_item(endpoint, 0.095, item_pose, bounds) for endpoint in (pre, grasp))
    assert not _approach_path_is_clear(pre, grasp, item, 0.095)


def test_the_probe_imports_neither_real2sim_nor_tasks():
    import subprocess
    import sys

    code = (
        "import sys, r2s2r.collect.acceptance.probe, r2s2r.collect.acceptance.runtime, "
        "r2s2r.collect.acceptance.binding; "
        "print(sorted(m for m in sys.modules if m.startswith(('r2s2r.real2sim', 'r2s2r.tasks'))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_approach_path_without_pinocchio_or_assets(monkeypatch, tmp_path):
    import subprocess
    import sys
    from textwrap import dedent

    monkeypatch.setenv("R2S2R_ASSET_ROOT", str(tmp_path))
    code = dedent("""
        import sys
        from types import SimpleNamespace

        import numpy as np
        from r2s2r.collect.acceptance.probe import _approach_path_is_clear

        sys.modules["pinocchio"] = None
        item = SimpleNamespace(pose=np.eye(4), bounds_m=np.array([[2, 2, 2], [3, 3, 3]]))
        assert _approach_path_is_clear(np.eye(4), np.eye(4), item, 0.09)
    """)
    subprocess.run([sys.executable, "-c", code], check=True)
