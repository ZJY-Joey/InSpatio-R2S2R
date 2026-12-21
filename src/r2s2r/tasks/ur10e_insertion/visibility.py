"""Label first-frame geometric visibility without changing or decoding the image."""

from pathlib import Path

import numpy as np

from r2s2r.tasks.ur10e_insertion.audit import poses
from r2s2r.tasks.ur10e_insertion.expert import visible
from r2s2r.tasks.ur10e_insertion.io_utils import _log, load, save
from r2s2r.tasks.ur10e_insertion.task_cfg import Station


def measure(task: Station, root: Path, write: bool = True) -> dict:
    a = load(root / "audit.json")
    rows = []
    cal = task.readconfig("calibration")["cameras"]
    for ep in a["episodes"]:
        folder = root / ep["id"]
        info = load(folder / "scene.json")
        with np.load(folder / "physics.npz") as d:
            idx = int(d["warmup"]) - 1
            world = poses(d["block"][idx : idx + 1])[0]
            op = np.asarray(info["world_opst"])
            arm = (
                poses(d["wrist"][idx : idx + 1])[0] @ cal["arm"]["T_wrist_3_link_camera"]["matrix"]
            )
        item = {"id": ep["id"], "physics_passed": ep["passed"]}
        for name, view, pose in [("opst_cam", "front", op), ("wrist_cam", "arm", arm)]:
            box = visible(pose, cal[view]["intrinsics"]["K"], world, [0.0297, 0.0243, 0.064])
            u, v, w, h = box
            m = min(u, v, 640 - w, 480 - h)
            vis = (
                "full"
                if m >= 5
                else "edge"
                if m >= 0
                else "outside"
                if w <= 0 or h <= 0 or u >= 640 or v >= 480
                else "partial"
            )
            item[name] = {"box": box, "minimum_margin_px": m, "visibility": vis}
        rows.append(item)
    labels = {
        "frame_index": 0,
        "dimensions": [640, 480],
        "cropping_applied": False,
        "method": "Bounding box of all 8 projected block corners at the last warm-up step. Does not test occlusion.",
        "classes": {
            "full": "inside with at least 5px margin",
            "edge": "inside, margin below 5px",
            "partial": "box crosses the image boundary",
            "outside": "box entirely outside the image",
        },
        "episodes": rows,
    }
    if write:
        save(root / "fov.json", labels)
    _log(
        [
            (
                r["id"],
                r["opst_cam"]["visibility"],
                r["wrist_cam"]["visibility"],
                round(r["wrist_cam"]["minimum_margin_px"], 2),
            )
            for r in rows
        ]
    )
    return labels
