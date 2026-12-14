"""Protect mask visibility, UV provenance and coherent printed panels."""

import numpy as np
import pytest

from r2s2r.real2sim.assembly.photo_atlas import _area_fractions, _observe, _select, _texels
from r2s2r.real2sim.importers.surface_mesh import pinhole_camera

pytestmark = pytest.mark.fast


def test_overlapping_uv_islands_at_different_depths_are_rejected():
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], float)
    uv = np.tile(p[None, :3, :2], (2, 1, 1))
    with pytest.raises(ValueError, match="overlapping UV"):
        _texels(p, np.array([[0, 1, 2], [3, 4, 5]]), uv, 16)


def test_an_occluded_surface_never_owns_a_photo_texel(tmp_path):
    import cv2

    color = np.zeros((40, 40, 3), np.uint8)
    color[:, :, 2] = 213
    assert cv2.imwrite(str(tmp_path / "phone.jpg"), color)
    mask = np.zeros((40, 40), np.uint8)
    mask[3:-3, 3:-3] = 255
    assert cv2.imwrite(str(tmp_path / "mask.png"), mask)
    xy = np.array([[-0.7, -0.7], [0, 0.7], [0.7, -0.7]])
    p = np.vstack([np.c_[xy, np.ones(3)], np.c_[xy, np.ones(3) * 2]])
    xyz = np.array([[[0.0, 0, 1], [0, 0, 2], [3, 0, 1]]])
    n = np.zeros_like(xyz)
    n[:, :, 2] = -1
    v = {
        "K": [[20, 0, 20], [0, 20, 20], [0, 0, 1]],
        "T_optical_asset": np.eye(4),
        "photo": "phone.jpg",
        "mask": "mask.png",
    }
    _, quality, info = _observe(
        tmp_path, v, p, np.array([[0, 1, 2], [3, 4, 5]]), xyz, n, np.ones((1, 3), bool)
    )
    assert quality[0, 0] > 0 and not quality[0, 1:].any()
    assert len(info["photo_sha256"]) == 64


def test_print_panel_prefers_its_source_only_where_visible():
    samples = [np.full((6, 8, 3), 100, np.uint8)] * 2
    scores = np.ones((2, 6, 8), np.float32)
    scores[1] *= 4
    scores[0, 0, 0] = 0
    scores[:, :, 7] = 0
    n = np.zeros((6, 8, 3))
    n[:3, :, 2] = 1
    ids = _select(samples, scores, n, [{"normal": [0, 0, 1], "min_cos": 0.5, "view": 1}])
    assert ids[1, 1] == 1 and ids[-1, 1] == 2 and ids[0, 0] == 2 and np.all(ids[:, -1] == 0)


def test_camera_transform_must_be_rigid():
    with pytest.raises(ValueError, match="right-handed rigid"):
        pinhole_camera({"K": np.eye(3), "T_optical_asset": np.diag([-1, 1, 1, 1])})


def test_optional_texture_alignment_translates_the_sampling_point():
    from r2s2r.real2sim.assembly.photo_atlas import _texture_registration

    first = np.zeros((50, 60), bool)
    first[7:30, 8:40] = True
    second = np.zeros_like(first)
    second[13:36, 12:44] = True
    actual = _texture_registration(
        np.array([[18.0, 16.0]]), first, second, np.array([1.0, 0.0]) * 22
    )
    np.testing.assert_allclose(actual, [[22, 22]])


def test_uv_density_does_not_decide_photographed_area():
    points = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [5, 0, 0], [6, 0, 0], [5, 1, 0]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    uv = np.array([[[0, 0], [0.3, 0], [0, 0.3]], [[0.6, 0.1], [1, 0.1], [1, 0.9]]])
    owners = np.zeros((50, 50), np.uint8)
    owners[:, :20] = 1
    np.testing.assert_allclose(_area_fractions(points, faces, uv, owners, 1), [0.1, 0.9])
