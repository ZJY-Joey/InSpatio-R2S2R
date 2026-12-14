"""Tests for ICC-aware, evidence-limited material estimation from a single JPEG."""

import numpy as np
import pytest

from r2s2r.real2sim.assembly.jpeg_material import (
    correct_ink_cast,
    correct_relative_shading,
    read_srgb_jpeg,
)

pytestmark = pytest.mark.fast


def test_embedded_colour_primaries_are_transformed(tmp_path):
    import cv2
    from PIL import Image, ImageCms

    # Swap two colourants in a generated matrix profile, without using a photographic fixture.
    icc = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    count = int.from_bytes(icc[128:132], "big")
    tags = {bytes(icc[i : i + 4]): i for i in range(132, 132 + 12 * count, 12)}
    red, blue = tags[b"rXYZ"] + 4, tags[b"bXYZ"] + 4
    icc[red : red + 8], icc[blue : blue + 8] = icc[blue : blue + 8], icc[red : red + 8]
    path = tmp_path / "profile.jpg"
    Image.new("RGB", (32, 32), (170, 100, 55)).save(path, icc_profile=bytes(icc))
    original = cv2.imread(str(path))
    result, evidence = read_srgb_jpeg(path, original)
    np.testing.assert_allclose(result[12, 12], original[12, 12, ::-1], atol=3)
    assert evidence["icc_sha256"] and evidence["output_profile"] == "sRGB"


def test_relative_gradient_needs_two_consistent_sides_and_holdouts():
    x = (np.arange(240) - 120) / 100
    lin = np.broadcast_to(0.36 * 2 ** (0.25 * x[None, :]), (171, 240))
    encoded = np.rint(255 * (1.055 * lin ** (1 / 2.4) - 0.055)).astype(np.uint8)
    image = np.repeat(encoded[:, :, None], 3, axis=2)
    quad = [[70, 65], [170, 65], [170, 105], [70, 105]]
    panel = image[65:106, 70:171].copy()
    corrected, meta = correct_relative_shading(image, quad, panel)
    assert meta["decision"] == "applied"
    assert meta["applied_end_to_end_ev"] == pytest.approx(0.25, abs=0.025)
    assert np.ptp(corrected[20, :, 0]) <= 2
    assert np.ptp(panel[20, :, 0]) > 8
    image[:65] = image[:65, ::-1].copy()
    corrected, meta = correct_relative_shading(image, quad, panel)
    assert meta["decision"] == "opposite_sides_disagree"
    np.testing.assert_array_equal(corrected, panel)


def test_white_ink_needs_disjoint_independent_regions():
    panel = np.full((30, 120, 3), (222, 213, 204), np.uint8)
    rects = [[0, 0, 0.25, 1], [0.35, 0, 0.6, 1], [0.75, 0, 1, 1]]
    corrected, receipt = correct_ink_cast(panel, rects)
    assert receipt["applied"] and np.ptp(corrected[15, 15]) <= 1
    with pytest.raises(ValueError, match="disjoint"):
        correct_ink_cast(panel, [rects[0], rects[0], rects[2]])
    panel[:, 90:] = [180, 180, 180]
    corrected, receipt = correct_ink_cast(panel, rects)
    assert receipt["decision"] == "heldout_inks_disagree"
    np.testing.assert_array_equal(corrected, panel)
    panel[:, 90:] = 255
    _, receipt = correct_ink_cast(panel, rects)
    assert receipt["decision"] == "insufficient_unclipped_ink"
