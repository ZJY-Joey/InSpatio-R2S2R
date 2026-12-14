"""Metric reconstruction primitives and physical shape tests with synthetic geometry."""

import numpy as np
import pytest

from r2s2r.real2sim.assembly.photo_assets import _jpeg_source_label, _ring
from r2s2r.real2sim.assembly.photo_station import (
    _observed_face,
    _photo_inputs,
    _project,
    _single_view_predictions,
    vertices,
)
from r2s2r.real2sim.importers.station_rig import sha256_file

pytestmark = pytest.mark.fast


def test_body_dimensions_and_metric_yaw():
    pts = vertices(
        [0.2, -0.3, np.pi / 2, 0.18, 0.045, 0.06], [[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 1]]
    )
    np.testing.assert_allclose(pts[1] - pts[0], [0, 0.18, 0], atol=1e-12)
    np.testing.assert_allclose(pts[2] - pts[1], [-0.045, 0, 0.06], atol=1e-12)


def test_cross_view_score_holds_out_the_other_product_clicks():
    shape = [0.1, 0.2, 0.3, 0.2, 0.05, 0.04]
    corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (0, 1)])
    k = np.array([[700, 0, 320], [0, 700, 240], [0, 0, 1]])
    pose = np.eye(4)
    pose[2, 3] = 1
    cameras = {"a": (k, pose), "b": (k, pose)}
    pixels = _project(k, pose, vertices(shape, corners))
    rows = {"a": np.c_[corners, pixels], "b": np.c_[corners, pixels + np.array([12, 0])]}
    sizes, rms = _single_view_predictions(shape, rows, cameras)
    np.testing.assert_allclose(sizes["a"], shape[3:])
    assert rms["a"]["b"] == pytest.approx(12)


def test_rounded_rim_has_two_short_straight_walls_for_handles():
    pts = _ring(0.25, 0.18, 0.02)
    edges = np.roll(pts, -1, axis=0) - pts
    np.testing.assert_allclose(np.ptp(pts, axis=0), [0.25, 0.18])
    ends = edges[(np.abs(edges[:, 0]) < 1e-8) & (np.abs(edges[:, 1]) > 0.07)]
    assert len(ends) == 2
    np.testing.assert_allclose(sorted(ends[:, 1]), [-0.14, 0.14])


def test_rectified_face_uses_visible_pixels_and_records_their_source(tmp_path):
    import cv2

    side = np.full((17, 17, 3), 80, np.uint8)
    side[:, 12:] = 255  # an occluding foreground object in the side photograph
    rear = np.full_like(side, 30)
    rear[:, 7:] = 0  # occluder in the reverse view
    corners = [[0, 0], [16, 0], [16, 16], [0, 16]]
    sources = [
        {"view": "side", "quad_px": corners, "visible_px": [[0, 0], [11, 0], [11, 16], [0, 16]]},
        {
            "view": "rear",
            "quad_px": corners[2:] + corners[:2],
            "visible_px": [[0, 0], [6, 0], [6, 16], [0, 16]],
        },
    ]
    path = tmp_path / "panel.png"
    report = _observed_face(
        {"side": side, "rear": rear},
        {"side": {"sha256": "a"}, "rear": {"sha256": "b"}},
        sources,
        path,
        [1, 0, 0],
    )
    image = cv2.imread(str(path))
    owner = cv2.imread(str(tmp_path / report["source_map"]), cv2.IMREAD_UNCHANGED)
    assert report["pixels"] == [16, 16] and report["unobserved_texels"] == 0
    assert np.all(image[owner == 1] == 80) and np.all(image[owner == 2] == 30)
    assert np.all(owner[:, 0] == 1) and np.all(owner[:, -1] == 2)
    assert [s["assigned_texels"] for s in report["sources"]] == [
        np.sum(owner == 1),
        np.sum(owner == 2),
    ]


def test_partially_observed_face_marks_the_solid_colour_fallback(tmp_path):
    import cv2

    path = tmp_path / "part.png"
    source = {
        "view": "a",
        "quad_px": [[0, 0], [8, 0], [8, 8], [0, 8]],
        "visible_px": [[0, 0], [3, 0], [3, 8], [0, 8]],
    }
    report = _observed_face(
        {"a": np.full((9, 9, 3), 20, np.uint8)}, {"a": {"sha256": "a"}}, [source], path, [1, 0, 0]
    )
    owner = cv2.imread(str(tmp_path / report["source_map"]), cv2.IMREAD_UNCHANGED)
    assert report["unobserved_texels"] == np.sum(owner == 0) > 0
    assert np.all(cv2.imread(str(path))[owner == 0] == [0, 0, 255])


def test_closeup_supplies_native_print_pixels_without_an_extra_station_camera(tmp_path):
    import cv2

    def save(name, shape):
        path = tmp_path / f"{name}.png"
        assert cv2.imwrite(str(path), np.full((*shape, 3), 100, np.uint8))
        return {"file": path.name, "sha256": sha256_file(path)}

    station = {"room": save("room", (16, 32))}
    closeups = {"panel": save("panel", (41, 161))}
    fit, textures = _photo_inputs(tmp_path, station, closeups)
    assert set(fit) == {"room"} and set(textures) == {"room", "panel"}
    source = {"view": "panel", "quad_px": [[0, 0], [160, 0], [160, 40], [0, 40]]}
    report = _observed_face(textures, closeups, [source], tmp_path / "ink.png", [0, 0, 0])
    assert report["pixels"] == [160, 40] and report["unobserved_texels"] == 0
    assert report["sources"][0]["photo_sha256"] == closeups["panel"]["sha256"]
    with pytest.raises(ValueError, match="distinct view names"):
        _photo_inputs(tmp_path, station, station)
    with pytest.raises(ValueError, match="photo digest mismatch"):
        _photo_inputs(tmp_path, station, {"bad": {**closeups["panel"], "sha256": "wrong"}})


def test_jpeg_material_label_follows_final_texel_ownership(tmp_path):
    import cv2

    path = tmp_path / "capture.jpg"
    image = np.full((20, 20, 3), 180, np.uint8)
    assert cv2.imwrite(str(path), image)
    views = {"a": {"file": path.name, "sha256": sha256_file(path)}, "b": {"sha256": "other"}}
    images = {"a": cv2.imread(str(path)), "b": image}
    q = [[1, 1], [17, 1], [17, 17], [1, 17]]
    half = [[1, 1], [8, 1], [8, 17], [1, 17]]
    estimate = {"view": "a", "quad_px": q, "jpeg_material": {}}
    raw = {"view": "b", "quad_px": q, "material_estimate": {"source": "estimated"}}

    def label(sources):
        result = _observed_face(images, views, sources, tmp_path / "face.png", [0, 0, 0], tmp_path)
        return _jpeg_source_label(result)

    assert label([estimate]) == "single_jpeg_estimate"
    assert label([estimate, raw]) is None
    assert label([estimate, {**raw, "visible_px": half}]) == "mixed_photo_estimate"
    assert label([{**estimate, "visible_px": half}]) == "mixed_photo_estimate"
    assert _jpeg_source_label({"file": "legacy.png", "view": "station"}) is None
