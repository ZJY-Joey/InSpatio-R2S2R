"""The group gate compares all instances on the original, independently registered image grid."""

import cv2
import numpy as np
import pytest

from r2s2r.real2sim.assembly import product_order, product_scene
from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.qc import tabletop_holdout

pytestmark = pytest.mark.fast


def example(tmp_path):
    out = tmp_path / "work"
    renders = out / "renders"
    (out / "inputs/images").mkdir(parents=True)
    renders.mkdir()
    size = (48, 64)
    assert cv2.imwrite(str(tmp_path / "held.png"), np.full((*size, 3), 100, np.uint8))
    assert cv2.imwrite(str(renders / "rgb.png"), np.full((*size, 3), 100, np.uint8))
    support = np.zeros(size, np.uint8)
    support[5:41, 6:58] = 255
    products = {}
    for i, name in enumerate(("a", "b")):
        mask = np.zeros(size, np.uint8)
        mask[17:22, 15 + i * 20 : 21 + i * 20] = 255
        support[mask > 0] = 0
        for folder in (tmp_path, renders):
            assert cv2.imwrite(str(folder / (name + ".png")), mask)
        products[name] = {"mask": name + ".png"}
    for folder in (tmp_path, renders):
        assert cv2.imwrite(str(folder / "table.png"), support)
    z = np.ones(size, np.float32)
    np.save(renders / "z.npy", z)
    assert cv2.imwrite(str(tmp_path / "depth.png"), (z * 1000).astype(np.uint16))
    cam = {
        "K": [[60, 0, 32], [0, 60, 24], [0, 0, 1]],
        "T_optical_world": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1]],
        "basis": "independent fixture",
    }
    held = {
        "camera": "side",
        "photo": "held.png",
        "masks": {n: n + ".png" for n in products},
        "table_edges_px": [[[6, 5], [57, 5]]],
        "table_depth_mask": "table.png",
        "depth_mm": "depth.png",
        "limits": {
            "max_table_edge_p95_px": 1,
            "min_object_iou": 0.9,
            "max_pair_error_px": 1,
            "max_median_depth_error_mm": 1,
        },
    }
    table = {"cameras": {"side": cam}, "holdout": held}
    inputs = {n: {"appearance": {"views": []}} for n in products}
    product_order._freeze_holdout(table, inputs, tmp_path, out)
    view = {
        "size_px": [64, 48],
        "products": products,
        "axial_depth_m": "z.npy",
        "table_mask": "table.png",
        "reference": "rgb.png",
    }
    return out, renders, table, {"views": {held["photo_sha256"]: view}}


def test_all_objects_share_one_grid_and_missing_depth_stays_unknown(tmp_path):
    args = example(tmp_path)
    result = tabletop_holdout.compare(*args)
    assert result["status"] == result["layout_status"] == result["depth_status"] == "PASS"
    assert result["pairs"][0]["reference_px"] == result["pairs"][0]["rendered_px"] == 20
    assert (args[1] / result["overlay"]).is_file()
    held = args[2]["holdout"]
    # This object has a perfect RGB silhouette and no valid depth returns.
    path = args[0] / held["depth_mm"]
    depth = cv2.imread(str(path), -1)
    depth[17:22, 35:41] = 0
    assert cv2.imwrite(str(path), depth)
    with pytest.raises(ValueError, match="changed after intake"):
        tabletop_holdout.compare(*args)
    held["depth_mm_sha256"] = sha256_file(path)
    result = tabletop_holdout.compare(*args)
    assert result["layout_status"] == "PASS" and result["status"] == "UNVERIFIED"
    assert result["products"]["b"]["depth"] == {
        "status": "UNVERIFIED",
        "sensor_valid_pixels": 0,
        "valid_pixels": 0,
        "median_abs_mm": None,
    }
    del held["depth_mm"]
    assert tabletop_holdout.compare(*args)["status"] == "UNVERIFIED"
    del held["limits"]["max_median_depth_error_mm"]
    result = tabletop_holdout.compare(*args)
    assert result["status"] == "PASS" and result["depth_status"] == "UNVERIFIED"
    p = args[1] / "b.png"
    m = cv2.imread(str(p), 0)
    assert cv2.imwrite(str(p), np.roll(m, 4, axis=1))
    result = tabletop_holdout.compare(*args)
    assert result["status"] == "REWORK" and result["pairs"][0]["abs_error_px"] == 4
    assert result["products"]["a"]["status"] == "PASS"


def test_holdout_freeze_rejects_a_fit_photo_from_any_product(tmp_path):
    out, _, table, _ = example(tmp_path)
    held = table["holdout"]
    items = {
        n: {"appearance": {"views": [{"photo_sha256": held["photo_sha256"]}] if n == "b" else []}}
        for n in held["masks"]
    }
    with pytest.raises(ValueError, match="repeats"):
        product_order._freeze_holdout(table, items, out, out)
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    tag = PngInfo()
    tag.add_text("note", "same capture, other file")
    with Image.open(out / held["photo"]) as im:
        im.save(out / "renamed.png", pnginfo=tag)
    items["b"]["appearance"]["views"] = [
        {"photo": "renamed.png", "photo_sha256": sha256_file(out / "renamed.png")}
    ]
    with pytest.raises(ValueError, match="repeats the pixels"):
        product_order._freeze_holdout(table, items, out, out)


def test_one_world_camera_resolves_distinct_asset_frames_and_rejects_conflicts():
    cam = {"K": np.eye(3).tolist(), "T_optical_world": np.eye(4).tolist()}
    pose = [0.3, -0.2, np.pi / 3]
    v = {"camera": "top"}
    product_order._registered_view(v, {"top": cam}, pose)
    assert np.allclose(v["T_optical_asset"], product_scene.world_from_asset(pose))
    # Previously frozen orders can carry a descriptive camera name with inline calibration.
    product_order._registered_view(v, None, pose)
    product_order._image_size(v, None, (64, 48))
    with pytest.raises(ValueError, match="conflicts"):
        product_order._registered_view(v, {"top": cam}, [0.31, -0.2, np.pi / 3])
    with pytest.raises(ValueError, match="rectangle"):
        product_scene.table_rectangle([[0, 0], [1, 0], [2, 1], [1, 1]])
