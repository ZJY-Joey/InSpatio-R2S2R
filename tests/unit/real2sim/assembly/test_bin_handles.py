"""Registered views constrain only the bin end visible in the labelled through-hole."""

from copy import deepcopy

import pytest

from r2s2r.real2sim.assembly.bin_handles import checked_apertures, refine_handles

pytestmark = pytest.mark.fast


@pytest.fixture
def observation():
    # Look straight at +X, with optical +X along world +Y. The opposite wall has its own prior.
    view = {
        "sha256": "photo",
        "size": [400, 300],
        "K": [[800, 0, 200], [0, 800, 150], [0, 0, 1]],
        "optical_from_bases": [[0, 1, 0, 0], [0, 0, -1, 0], [-1, 0, 0, 1.1], [0, 0, 0, 1]],
    }
    asset = {
        "kind": "open_bin",
        "size_m": [0.2, 0.15, 0.1],
        "pose_xy_yaw_rad": [0, 0, 0],
        "shape_prior": {
            "bottom_scale": 1.0,
            "wall_m": 0.005,
            "base_m": 0.003,
            "corner_radius_fraction": 0.1,
        },
    }
    geometry = {"views": {"camera": view}, "assets": {"bin": asset}}
    label = {
        "sha256": "photo",
        "apertures_px": {"bin": {"grip": [[184, 102], [224, 102], [224, 118], [184, 118]]}},
        "aperture_checks": {"bin": {"grip": {"end": "positive_x", "tolerance_px": 1.0}}},
    }
    return geometry, {"views": {"camera": label}}


def test_two_wall_backprojection_preserves_station_and_unobserved_end(observation):
    geometry, annotation = observation
    original = deepcopy(geometry)
    refine_handles(geometry, annotation)
    handles = geometry["assets"]["bin"].pop("handle_refinement")
    assert geometry == original and set(handles) == {"positive_x"}
    handle = handles["positive_x"]
    assert handle["width_fraction"] == pytest.approx(0.05 * 1.005 / 0.15)
    assert handle["center_y_fraction"] == pytest.approx(0.005 * 1.005 / 0.15)
    assert handle["top_fraction"] == pytest.approx(0.60 * 1.005)
    assert handle["bottom_fraction"] == pytest.approx(0.40)


def test_reject_invalid_or_missing_aperture_evidence(observation):
    geometry, annotation = observation
    row = annotation["views"]["camera"]
    row["sha256"] = "other"
    with pytest.raises(ValueError, match="registered photograph"):
        refine_handles(geometry, annotation)
    row["sha256"] = "photo"
    row["apertures_px"]["bin"]["grip"][0][0] = -1
    with pytest.raises(ValueError, match="contour"):
        refine_handles(geometry, annotation)
    row.pop("aperture_checks")
    with pytest.raises(ValueError, match="at least one"):
        refine_handles(geometry, annotation)


def test_review_can_use_new_trace_but_keeps_fitted_end_and_tolerance(observation):
    geometry, annotation = observation
    refine_handles(geometry, annotation)
    row = annotation["views"]["camera"]
    row["apertures_px"]["bin"]["grip"][0][0] += 1
    assert checked_apertures(geometry, annotation)
    row["aperture_checks"]["bin"]["grip"]["tolerance_px"] = 2
    with pytest.raises(ValueError, match="widened"):
        checked_apertures(geometry, annotation)
    row.pop("aperture_checks")
    with pytest.raises(ValueError, match="lost"):
        checked_apertures(geometry, annotation)


def test_negative_end_reverses_lateral_offset(observation):
    geometry, annotations = observation
    geometry["views"]["camera"]["optical_from_bases"] = [
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [1, 0, 0, 1.1],
        [0, 0, 0, 1],
    ]
    annotations["views"]["camera"]["aperture_checks"]["bin"]["grip"]["end"] = "negative_x"
    refine_handles(geometry, annotations)
    handles = geometry["assets"]["bin"]["handle_refinement"]
    assert set(handles) == {"negative_x"}
    assert handles["negative_x"]["center_y_fraction"] == pytest.approx(-0.005 * 1.005 / 0.15)
