"""Generate new Cartesian motions from task geometry and solve continuous joint targets."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from r2s2r.tasks.ur10e_insertion.io_utils import _log, digest, load, save
from r2s2r.tasks.ur10e_insertion.kinematics import Kinematics, frame, rot
from r2s2r.tasks.ur10e_insertion.sampling import pick
from r2s2r.tasks.ur10e_insertion.task_cfg import Station


def visible(pose, intrinsics, obj, dims):
    w, h, z = dims
    points = np.array([[a, b, c, 1] for a in [0, w] for b in [0, h] for c in [0, z]])
    cam = points @ (np.linalg.inv(pose) @ obj).T
    px = cam[:, :3] @ np.array(intrinsics).T
    if not np.isfinite(px).all() or np.min(px[:, 2]) <= 0:
        raise ValueError("Invalid projection or object behind the camera")
    uv = px[:, :2] / px[:, 2:]
    return np.r_[uv.min(0), uv.max(0)].tolist()


def expert(task: Station, model: Kinematics, sample: dict, cfg: dict):
    q0 = np.array(cfg["q0"])
    step_count = 8
    xy = np.array([sample["x_mm"], sample["y_mm"]]) * 0.001
    a = np.deg2rad(sample["yaw_from_y_deg"] + 90.0)
    block = frame([*xy, cfg["start_z_m"]]) @ rot("Z", a) @ task.block_offset()
    x, y, angle = task.readconfig("layout")["objects"]["tray"]["center_xy_yaw"]
    tray = (
        frame([x, y, task.readconfig("task")["riser_m"]])
        @ rot("Z", angle)
        @ frame([-0.09, -0.075, 0])
    )
    goal = tray @ np.r_[task.cell(*cfg["goal"]), 1]
    zgrip = 0.046  # lowest tip at 29.7 mm closure, relative to the bottom of the block
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    _, ref = model.contact()

    def target(center, theta, z):
        return frame([*center, z]) @ rot("Z", theta - np.pi) @ flip

    start = model.fk(q0) @ ref
    targets = [q0]
    bits = [0]
    events = {"home": 0}
    tip = [start]

    def segment(phase, dest, n, bit):
        events[phase] = len(bits)
        init = tip[-1]
        rv = Rot.from_matrix(init[:3, :3].T @ dest[:3, :3]).as_rotvec()
        for t in np.arange(1, n + 1) / n:
            w = t * t * t * (10 + t * (-15 + 6 * t))
            p = init[:3, 3] * (1 - w) + dest[:3, 3] * w
            m = frame(p, init[:3, :3] @ Rot.from_rotvec(w * rv).as_matrix())
            tip.append(m)
            targets.append(model.ik(m @ np.linalg.inv(ref), targets[-1]))
            bits.append(bit)

    pick_pose = target(xy, a, zgrip)
    at_slot = target(goal[:2], angle, zgrip + goal[2] + 0.006)
    segment("approach", target(xy, a, 0.145), 52, 0)
    segment("lower", pick_pose, 30, 0)
    segment("pregrasp", pick_pose, 7, 0)
    segment("close", pick_pose, 31, 1)
    segment("lift", target(xy, a, 0.170), 32, 1)
    segment("carry", target(goal[:2], angle, 0.170), 61, 1)
    segment("align", target(goal[:2], angle, 0.117), 19, 1)
    segment("insert", at_slot, 26, 1)
    segment("pause", at_slot, 6, 1)
    segment("release", at_slot, 28, 0)
    segment("retreat", target(goal[:2], angle, 0.203), 35, 0)
    segment("return", start, 43, 0)
    segment("observe", start, 10, 0)
    q = np.array(targets)
    bits = np.array(bits, np.int8)
    assert np.max(abs(np.diff(q, axis=0))) < 0.08
    assert np.array_equal(np.where(np.diff(bits) != 0)[0] + 1, [events["close"], events["release"]])
    assert np.allclose(q[-1], q[0], atol=1e-7)
    for step, f in zip(q, bits, strict=True):
        task.drive_targets(step, int(f))
    reg = task.readconfig("registration")
    cam = task.readconfig("calibration")["cameras"]
    g = np.array(reg["T_table_opst"])
    t = model.fk(q0) @ cam["arm"]["T_wrist_3_link_camera"]["matrix"]
    boxes = {}
    cropped = []
    for key, pose in [("arm", t), ("front", g)]:
        boxes[key] = {}
        for name, obj, dims in [
            ("block", block, [0.0297, 0.0243, 0.064]),
            ("tray", tray, [0.18, 0.15, 0.042667]),
        ]:
            box = visible(pose, cam[key]["intrinsics"]["K"], obj, dims)
            if not (box[0] >= 5 and box[1] >= 5 and box[2] <= 635 and box[3] <= 475):
                if key == "arm" and name == "block" and cfg.get("visibility") == "global":
                    cropped.append([key, name])
                else:
                    raise ValueError(f"outside image: {key} {name} {box}")
            boxes[key][name] = box
    return (
        {
            "id": sample["id"],
            "proposal": sample,
            "block": block.tolist(),
            "tray": tray.tolist(),
            "variant": cfg["variant"],
            "row": cfg["goal"][0],
            "column": cfg["goal"][1],
            "events": events,
            "frames": len(q),
            "guide": "USD calibrated kinematics and minimum-jerk Cartesian waypoints; no copied expert actions",
            "world_opst": g.tolist(),
            "initial_pixel_bounds": boxes,
            "margin_5px_failed": cropped,
            "goal_floor_world": goal[:3].tolist(),
            "grip_plane_m": zgrip,
            "release_clearance_m": 0.006,
            "max_rad_s": (np.abs(np.diff(q, axis=0)).max(0) * 30).tolist(),
            "control_hz": 30,
            "physics_hz": 240,
            "substeps": step_count,
        },
        q,
        bits,
    )


def run(task: Station, root: Path, n: int, visibility: str, seed: int | None) -> None:
    if n < 1 or visibility not in {"strict", "global"}:
        raise ValueError("Invalid count or visibility mode")
    model = Kinematics(task)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    cfg = load(task.manifests / "pilot.json")
    priors = load(task.manifests / "train28.json")
    if cfg["goal"] != [3, 0] or cfg["variant"] != "29.7mm":
        raise ValueError("Expected 29.7mm variant and cell (3, 0)")
    cfg["visibility"] = visibility
    if seed is not None:
        cfg["seed"] = seed
    summary = []
    reject = []
    used = set()
    for i in range(n):
        for j in range(i % 3, 9 * n + 150, 3):
            if j in used:
                continue
            used.add(j)
            sample = pick(j, cfg, priors)
            try:
                info, q, bits = expert(task, model, sample, cfg)
            except ValueError as err:
                if not str(err).startswith("outside image"):
                    raise
                reject.append({"proposal": sample, "reason": str(err)})
                _log("EXCLUDED", j, str(err))
                continue
            break
        else:
            raise RuntimeError("Cannot find admissible pose")

        p = root / info["id"]
        p.mkdir(exist_ok=False)
        np.savez(p / "targets.npz", q=q, closure=bits)
        info["targets_sha256"] = digest(p / "targets.npz")
        save(p / "scene.json", info)
        _log(
            info["id"],
            info["frames"],
            np.round(info["max_rad_s"], 3),
            np.round(info["initial_pixel_bounds"]["arm"]["block"], 2),
        )
        summary.append({"id": info["id"], "scene_sha256": digest(p / "scene.json")})
    save(
        root / "plan.json",
        {
            "config": cfg,
            "episodes": summary,
            "excluded": reject,
            "version": 1,
            **task.fingerprints(),
        },
    )
