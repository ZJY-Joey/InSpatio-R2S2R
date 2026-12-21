"""Independent raw-view geometry, time alignment and H.264 dataset readback checks."""

from pathlib import Path

import numpy as np

from r2s2r.tasks.ur10e_insertion.audit import poses
from r2s2r.tasks.ur10e_insertion.expert import visible
from r2s2r.tasks.ur10e_insertion.io_utils import _log, load, save
from r2s2r.tasks.ur10e_insertion.task_cfg import Station


def yellow(frame):
    import cv2 as cv

    mask = cv.inRange(cv.cvtColor(frame, cv.COLOR_RGB2HSV), (8, 120, 45), (38, 255, 255))
    x, y, w, h = cv.boundingRect(mask)
    return np.array([x, y, x + w, y + h], float) if w else np.full(4, np.nan)


def geometry(task: Station, folder: Path) -> dict:
    init = load(folder / "scene.json")
    x = np.load(folder / "physics.npz")
    rgb = np.load(folder / "rgb.npy", mmap_mode="r")
    n = len(rgb)
    r = 119 + 8 * np.arange(n)
    np.testing.assert_array_equal(
        x["wrist"][r], x["links"][14:-1, list(x["keys"]).index("wrist_3_link")]
    )
    cal = task.readconfig("calibration")["cameras"]
    world = poses(x["block"][r])
    camera = np.repeat([init["world_opst"]], n, axis=0)
    hand = poses(x["wrist"][r]) @ cal["arm"]["T_wrist_3_link_camera"]["matrix"]
    out = {}
    for j, (key, cam) in enumerate([("front", camera), ("arm", hand)]):
        true = np.array(
            [
                visible(t, cal[key]["intrinsics"]["K"], block, [0.0297, 0.0243, 0.064])
                for t, block in zip(cam, world, strict=True)
            ]
        )
        obs = np.array([yellow(img) for img in rgb[:, j]])
        true = np.clip(true, 0, [640.0, 480.0, 640.0, 480.0])
        error = obs - true
        # Overlap with the projected 3D box. Finger and tray occlusion shrink visible boxes.
        spill = np.maximum(error * [-1, -1, 1, 1], 0)
        valid = np.isfinite(obs).all(axis=1)
        if j == 0 or not init.get("margin_5px_failed"):
            assert valid.sum() > 0.8 * n
            assert np.max(abs(error[0])) < 3.0, (key, "frame0", error[0])
        # Measure timing on moving frames via horizontal motion; no timestamp correction.
        idcs = np.flatnonzero(
            (np.abs(np.gradient(true[:, 0])) > 1.5)
            & valid
            & (np.arange(n) >= 3)
            & (np.arange(n) < n - 3)
        )
        lag = {}
        if len(idcs) > 8:
            for shift in range(-3, 4):
                lag[str(shift)] = float(
                    np.median(abs(obs[idcs][:, [0, 2]] - true[idcs + shift][:, [0, 2]]))
                )
        if j == 0:
            assert lag and min(lag, key=lag.get) == "0", (key, lag)
        out[key] = {
            "f0_max_px": float(np.max(abs(error[0]))) if valid[0] else None,
            "frames_with_yellow": int(valid.sum()),
            "max_spill_p95_px": float(np.percentile(spill[valid].max(1), 95))
            if valid.any()
            else None,
            "horizontal_lag_errors_px": lag,
            "moving_frames_horizontal": len(idcs),
            "projected_f0": true[0].tolist(),
            "observed_f0": obs[0].tolist() if valid[0] else None,
        }
    x.close()
    return out


def check_video(path, n, size):
    import cv2 as cv

    cap = cv.VideoCapture(str(path))
    assert cap.isOpened(), str(path)
    codec = int(cap.get(cv.CAP_PROP_FOURCC)).to_bytes(4, "little").decode()
    fps = cap.get(cv.CAP_PROP_FPS)
    assert codec in ("avc1", "h264", "H264") and abs(fps - 30.0) < 1.0e-5
    count = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        assert bgr.shape == (size[1], size[0], 3)
        count += 1
    cap.release()
    assert count == n, (path, count, n)
    return {"codec": codec, "fps": fps, "frames": count, "size": size}


def verify(task: Station, root: Path) -> None:
    audit = load(root / "audit.json")
    episodes = [x for x in audit["episodes"] if x["passed"]]
    a = load(root / "validation.json")
    assert a["episodes"] == audit["passed"] == len(episodes) > 0
    out = {}
    for i, ep in enumerate(episodes):
        key = ep["id"]
        folder = root / key
        g = geometry(task, folder)
        videos = {}
        for video in [
            *sorted((folder / "comparison_1210").glob("*.mp4")),
            *sorted((root / "dataset/videos").glob(f"chunk-{i // 1000:03d}/*/episode_{i:06d}.mp4")),
        ]:
            sz = [1280, 1024] if video.name == "compare.mp4" else [640, 480]
            videos[str(video.relative_to(root))] = check_video(video, ep["frames"], sz)
        assert len(videos) == 5
        out[key] = {"geometry": g, "videos": videos}
        _log(
            "VERIFIED",
            key,
            [
                (
                    k,
                    round(v["f0_max_px"], 2) if v["f0_max_px"] is not None else None,
                    v["frames_with_yellow"],
                    v["horizontal_lag_errors_px"],
                )
                for k, v in g.items()
            ],
        )
    save(
        root / "checks.json",
        {
            "note": "These are internal rendered bounding box checks against simulated transforms. They do not compare against real images.",
            "episodes": out,
        },
    )
