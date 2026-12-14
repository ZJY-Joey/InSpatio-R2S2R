"""Run the public workflow on a synthetic spool with an intentionally overfilled waist."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from r2s2r.cli.__main__ import main
from r2s2r.real2sim.assembly.product_profile import surface


def spool_order(folder):
    import cv2

    template = (
        Path(__file__).resolve().parents[2]
        / "skills/r2s2r-world-building/product_order.example.json"
    )
    order = json.loads(template.read_text(encoding="utf-8"))
    item = order["products"]["spool"]
    points, faces, _ = surface(item["profile"])
    for i, view in enumerate(item["appearance"]["views"]):
        pose = np.asarray(view["T_optical_asset"])
        k = np.asarray(view["K"])
        project = (points @ pose[:3, :3].T + pose[:3, 3]) @ k.T
        xy = np.rint(project[:, :2] / project[:, 2, None]).astype(np.int32)
        mask = np.zeros((256, 256), np.uint8)
        for tri in faces:
            cv2.fillConvexPoly(mask, xy[tri], 255)
        img = np.full((256, 256, 3), 205 - i * 10, np.uint8)
        img[mask > 0] = [74, 102, 166]
        assert cv2.imwrite(str(folder / view["photo"]), img)
        assert cv2.imwrite(str(folder / view["mask"]), mask)
    path = folder / "spool.json"
    path.write_text(json.dumps(order))
    return path


@pytest.mark.isaac
def test_only_the_native_verified_repair_is_promoted(tmp_path):
    from pxr import Usd, UsdUtils

    from r2s2r.real2sim.importers import object_asset

    path = spool_order(tmp_path)
    out = tmp_path / "run"
    assert (
        main(
            [
                "world",
                "product-harness",
                "--order",
                str(path),
                "--out",
                str(out),
                "--isaac-python",
                os.environ["R2S2R_ISAAC_PYTHON"],
            ]
        )
        == 0
    )
    receipt = json.loads((out / "result.json").read_text())
    assert receipt["status"] == "PASS" and receipt["selected"] == "repair"
    assert receipt["variants"]["baseline"]["status"] == "REWORK"
    assert receipt["paired"]["spool"]["preserves_baseline"]
    assert receipt["paired"]["spool"]["passed_candidate_gates"]
    motion = json.loads((out / "repair" / "review" / "motion.json").read_text())
    traces = motion["traces"]
    chosen = next(g for g in motion["objects"]["spool"]["grips"] if g["required"])
    with np.load(out / "repair" / "review" / traces["path"], allow_pickle=False) as raw:
        grip = raw[chosen["trace_key"]]
        assert grip.shape == (920, len(traces["grip_columns"]))
        assert (grip[-120:, 3:5] > 1e-6).all() and (grip[-120:, 5] <= 1e-6).all()
        assert (grip[-1, 1] - grip[315, 1]) * 1000 == pytest.approx(chosen["lift_mm"])
        drop = raw[motion["objects"]["spool"]["drops"][0]["trace_key"]]
        assert drop.shape == (1920, len(traces["drop_columns"])) and drop[:, 5].min() > 0
    assert (out / "repair" / "review" / "spool" / "contact-rays.npz").is_file()
    moved = tmp_path / "relocated"
    shutil.copytree(out / "approved", moved)
    product = object_asset.load(moved / "assets" / "spool")
    assert product["physics"]["source"]["mass_kg"] == "prior"
    stage = Usd.Stage.Open(str(moved / "scene.usda"))
    assert stage.GetPrimAtPath("/World/Items/spool/Appearance")
    layers, files, missing = UsdUtils.ComputeAllDependencies(str(moved / "scene.usda"))
    assert not missing
    assert all(
        str(p).startswith(str(moved) + "/") for p in [*(layer.realPath for layer in layers), *files]
    )


@pytest.mark.isaac
@pytest.mark.parametrize("shift_m,expected", [(0.0, "PASS"), (0.03, "REWORK")])
def test_registered_tabletop_controls_promotion(tmp_path, shift_m, expected):
    import cv2

    path = spool_order(tmp_path)
    order = json.loads(path.read_text())
    item = order["products"]["spool"]
    training = item["appearance"]["views"][0]
    fit = {
        "K": training.pop("K"),
        "T_optical_world": training.pop("T_optical_asset"),
        "basis": "Fixed fixture camera, with the spool at the world origin",
    }
    training["camera"] = "fit"
    item["geometry_views"] = [1, 2]
    item["geometry_holdout"] = "tabletop"
    k = np.array([[500, 0, 128], [0, 500, 128], [0, 0, 1]])
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 0.7

    def pixels(xyz):
        p = (xyz @ pose[:3, :3].T + pose[:3, 3]) @ k.T
        return p[:, :2] / p[:, 2, None]

    # An independent top view and rotated rectangular table with known synthetic geometry.
    xy = np.array([[-0.135, -0.09], [0.135, -0.09], [0.135, 0.09], [-0.135, 0.09]])
    c, s = np.cos(0.21), np.sin(0.21)
    xy = xy @ np.array([[c, s], [-s, c]])
    corners = pixels(np.c_[xy, np.zeros(4)])
    points, faces, _ = surface(item["profile"])
    mask = np.zeros((256, 256), np.uint8)
    pix = np.rint(pixels(points)).astype(np.int32)
    for f in faces:
        cv2.fillConvexPoly(mask, pix[f], 255)
    support = np.zeros_like(mask)
    cv2.fillConvexPoly(support, np.rint(corners).astype(np.int32), 255)
    support[mask > 0] = 0
    depth = np.zeros(mask.shape, np.uint16)
    depth[support > 0] = 700
    depth[mask > 0] = 620
    rgb = np.zeros((*mask.shape, 3), np.uint8)
    rgb[support > 0] = 174
    rgb[mask > 0] = [74, 102, 166]
    for name, img in [("held", rgb), ("spool", mask), ("table", support), ("depth", depth)]:
        assert cv2.imwrite(str(tmp_path / (name + ".png")), img)
    order["tabletop"] = {
        "corners_m": (xy + np.array([shift_m, 0])).tolist(),
        "source": "prior",
        "basis": "Analytic fixture",
        "cameras": {
            "fit": fit,
            "top": {
                "K": k.tolist(),
                "T_optical_world": pose.tolist(),
                "basis": "Independent analytic pose",
            },
        },
        "holdout": {
            "photo": "held.png",
            "camera": "top",
            "masks": {"spool": "spool.png"},
            "depth_mm": "depth.png",
            "table_depth_mask": "table.png",
            "table_edges_px": [
                [a.tolist(), b.tolist()]
                for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True)
            ],
            "limits": {
                "max_table_edge_p95_px": 2,
                "min_object_iou": 0.9,
                "max_median_depth_error_mm": 2,
            },
        },
    }
    path.write_text(json.dumps(order))
    out = tmp_path / "checked"
    args = [
        "world",
        "product-harness",
        "--order",
        str(path),
        "--out",
        str(out),
        "--isaac-python",
        os.environ["R2S2R_ISAAC_PYTHON"],
    ]
    if expected == "PASS":
        assert main(args) == 0
    else:
        with pytest.raises(SystemExit):
            main(args)
    receipt = json.loads((out / "result.json").read_text())
    assert receipt["status"] == expected
    assert (out / "approved").exists() == (expected == "PASS")
    for variant in receipt["variants"]:
        check = json.loads((out / variant / "review/renders/tabletop.json").read_text())
        assert check["table_edge"]["status"] == expected and check["depth_status"] == "PASS"
        assert check["products"]["spool"]["iou"] > 0.9
