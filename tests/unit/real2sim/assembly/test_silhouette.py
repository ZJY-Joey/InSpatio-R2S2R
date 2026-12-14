"""Silhouette geometry, masks, and the two NumPy optimizers against SciPy's answers."""

from __future__ import annotations

import numpy as np
import pytest

from r2s2r.real2sim.assembly import silhouette as sil
from r2s2r.real2sim.assembly.primitives import box_hull

pytestmark = pytest.mark.fast

HULL = box_hull([0.05, 0.05, 0.05])


def test_an_object_stands_on_its_support_and_turns_about_its_own_axis():
    world = sil.place(HULL, 0.3, -0.1, np.pi / 2, 0.02)
    assert world[:, 2].min() == pytest.approx(0.02) and world[:, 2].max() == pytest.approx(0.07)
    assert world[:, :2].mean(axis=0) == pytest.approx([0.3, -0.1])
    corner = sil.place([[0.02, 0.0, 0.0], [0.0, 0.0, 0.05]], 0.0, 0.0, np.pi / 2, 0.0)[0]
    assert corner == pytest.approx([0.0, 0.02, 0.0])  # +x turns to +y: a counter-clockwise yaw
    grown = sil.place(HULL, 0.3, -0.1, 0.0, 0.02, scale=2.0)
    assert grown[:, 2].min() == pytest.approx(0.02) and np.ptp(grown, axis=0) == pytest.approx(
        [0.1] * 3
    )
    assert sil.origin_height(HULL) == pytest.approx(0.025) and sil.height(HULL) == pytest.approx(
        0.05
    )


def test_rays_through_projected_points_meet_the_plane_where_the_points_are(world_parts):
    points = np.array([[0.1, 0.3, 0.04], [-0.2, 0.5, 0.04]])
    pixels, depth = sil.project(world_parts.KMAT, world_parts.FRONT, points)
    assert (depth > 0).all()
    assert sil.on_plane(world_parts.KMAT, world_parts.FRONT, pixels, 0.04) == pytest.approx(points)
    assert sil.extent(pixels, np.array([[1.0, 0.0]]))[0] == pytest.approx(pixels[:, 0].max())


def test_soft_l1_least_squares_agrees_with_scipy(world_parts):
    """Reference: SciPy 1.17.0 ``least_squares(loss="soft_l1", f_scale=1.0)`` with ftol, xtol and
    gtol at 1e-15, on this problem (a box's silhouette with noise and three outliers)."""
    seen = sil.project(world_parts.KMAT, world_parts.FRONT, sil.place(HULL, 0.08, 0.31, 0.5, 0.0))[
        0
    ]
    observed = sil.extent(seen) + 0.6 * np.sin(1.7 * np.arange(120))
    observed[[5, 40, 77]] += 6.0

    def residual(p):
        world = sil.place(HULL, p[0], p[1], p[2], 0.0)
        return sil.extent(sil.project(world_parts.KMAT, world_parts.FRONT, world)[0]) - observed

    start, half = np.array([0.06, 0.33, 0.3]), np.array([0.06, 0.06, np.pi / 4])
    x, cost, jac = sil.fit_soft_l1(residual, start, start - half, start + half, [0.01, 0.01, 0.1])
    assert x == pytest.approx(
        [0.07997373817916696, 0.30998302513585485, 0.49914278064693535], abs=1e-7
    )
    assert cost == pytest.approx(24.457302545139143, abs=1e-9)
    sigma = np.sqrt(np.diag(np.linalg.inv(jac.T @ jac)))  # SciPy's: from its loss-scaled Jacobian
    assert sigma == pytest.approx([0.00025019021653, 0.00031038681591, 0.013087211298], rel=1e-4)


def test_soft_l1_least_squares_stays_inside_its_box():
    x, _, _ = sil.fit_soft_l1(
        lambda p: p - [3.0, -2.0], [0.0, 0.0], [-1.0, -1.0], [1.0, 1.0], [1.0, 1.0]
    )
    assert x == pytest.approx([1.0, -1.0])


def test_nelder_mead_takes_the_same_steps_as_scipy():
    """Reference: SciPy 1.17.0 ``minimize(method="Nelder-Mead")`` with xatol = fatol = 1e-4 and
    this initial simplex, on a cost with plateaus and kinks: 90 evaluations."""
    calls = []

    def cost(p):
        calls.append(1)
        steps = np.floor(60 * abs(p[0] - 0.31)) / 60 + 0.2 * np.floor(8 * (p[2] - 0.1) ** 2)
        return float(steps + abs(p[1] + 0.2) ** 1.5 + 0.05 * abs(p[2] - 0.1))

    simplex = [[0.25, -0.1, 0.4], [0.26, -0.1, 0.4], [0.25, -0.09, 0.4], [0.25, -0.1, 0.7]]
    x, value = sil.nelder_mead(cost, simplex)
    assert x.tolist() == [0.30237645389656453, -0.20001816096695132, 0.1000193210358561]
    assert value == 1.043445999350361e-06 and len(calls) == 90


def test_a_colour_cue_finds_its_object_and_only_it(world_parts, world_task):
    placed = {
        name: sil.place(HULL, x, 0.35, 0.3, 0.0) for name, x in (("alpha", -0.15), ("beta", 0.15))
    }
    image = world_parts.draw(world_parts.KMAT, world_parts.FRONT, placed)
    alpha = world_task.objects["alpha"].cue.mask(image, "view_front", "front", 0)
    expected = sil.polygon_mask(
        sil.project(world_parts.KMAT, world_parts.FRONT, placed["alpha"])[0], image.shape[:2]
    )
    assert (alpha ^ expected).sum() <= 0.03 * expected.sum()  # the polygon's rim, nothing else
    assert world_task.objects["gamma"].cue.mask(image, "view_front", "front", 0).sum() == 0
    dim = (image * 0.2).astype(np.uint8)  # too dark for the brightness test, still the hue
    cue = world_task.objects["alpha"].cue
    assert cue.mask(dim, "view_front", "front", 0).sum() == 0
    assert cue.mask(dim, "view_front", "front", 0, value=False).sum() > 0.9 * expected.sum()


def test_a_mask_file_cue_reads_masks_made_elsewhere(tmp_path):
    import cv2

    mask = np.zeros((48, 64), np.uint8)
    mask[10:20, 30:40] = 255
    (tmp_path / "masks/view_front").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "masks/view_front/000003.png"), mask)
    cue = sil.Cue({"kind": "mask_files", "pattern": "masks/{camera}/{frame:06d}.png"}, tmp_path)
    assert cue.mask(None, "view_front", "front", 3).sum() == 100
    assert cue.mask(None, "view_front", "front", 4) is None  # no file: no mask for that frame
    with pytest.raises(ValueError, match="cue kind"):
        sil.Cue({"kind": "magic"})


def test_mask_helpers():
    mask = np.zeros((60, 80), bool)
    mask[10:30, 10:30] = True
    mask[18:22, 18:22] = False  # a highlight
    mask[40:44, 60:64] = True  # a speck
    assert sil.filled(mask)[18:22, 18:22].all()
    assert sil.largest(mask).sum() == 400 - 16 and not sil.largest(mask)[40:44, 60:64].any()
    assert not sil.largest(np.zeros((4, 4), bool)).any()
    thin = np.zeros((20, 20), bool)
    thin[5:15, 5:15], thin[10, 0:20] = True, True
    assert sil.opened(thin).sum() == 100  # the one-pixel bridge is gone
    assert sil.grown(mask, 2)[8:32, 8:32].all()
    points = sil.outline(mask)
    assert points[:, 0].min() == 10 and points[:, 0].max() == 63
