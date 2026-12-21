"""Verify contact, lift, release and seating independently of the simulation worker."""

from pathlib import Path

import numpy as np
from numpy.linalg import inv, norm
from scipy.spatial.transform import Rotation as Rot

from r2s2r.tasks.ur10e_insertion.io_utils import _log, digest, load, save
from r2s2r.tasks.ur10e_insertion.task_cfg import Station


def poses(x):
    t = np.repeat(np.eye(4)[None], len(x), axis=0)
    t[:, :3, :3] = Rot.from_quat(x[:, [4, 5, 6, 3]]).as_matrix()
    t[:, :3, 3] = x[:, :3]
    return t


def aperture(task: Station, d):
    nodes = load(task.manifests / "chain.json")
    a = task.readconfig("registration")
    mount = (
        inv(np.array(task.readconfig("drives")["bodies"]["wrist_3_link"]["pose"]))
        @ a["T_table_base"]
        @ a["checks"]["start"]["T_base_tool0"]
    )
    axis = (poses(d["wrist"]) @ mount)[:, :3, 0]
    ends = []
    for i, key in enumerate(["minus_tip", "plus_tip"]):
        tip = poses(d["tips"][:, i])
        points = np.array(nodes[key]["vertices"])
        p = np.einsum("nji,nj->ni", tip[:, :3, :3], axis) @ points.T
        ends.append((p.max(1) if i == 0 else p.min(1)) + (tip[:, :3, 3] * axis).sum(1))
    return 1000 * (ends[1] - ends[0])


def evaluate(task: Station, p: Path) -> dict:
    init = load(p / "scene.json")
    with np.load(p / "physics.npz", allow_pickle=False) as raw:
        d = {k: raw[k] for k in raw.files}
    with np.load(p / "targets.npz") as targets:
        np.testing.assert_array_equal(targets["q"], d["q_ref"])
        np.testing.assert_array_equal(targets["closure"], d["command"])
    assert str(d["input_sha"]) == digest(p / "targets.npz") == init["targets_sha256"]
    assert str(d["initial_sha"]) == digest(p / "scene.json")
    assert str(d["worker_sha"]) == digest(Path(__file__).with_name("worker.py"))
    assert str(d["scene_sha"]) == digest(task.assets / "scene/split.usda")
    assert d["self_collision"] and abs(d["mass"] - 0.0176) < 1e-8 and d["dt"] == 1 / 240
    u = d["command"]
    n = len(u)
    assert n == init["frames"] and set(u) == {0, 1} and not u[0] and not u[-1]
    on, off = 1 + np.flatnonzero(np.diff(u))
    assert on == init["events"]["close"] and off == init["events"]["release"]
    assert d["warmup"] == 120 and d["steps"] == 8 and len(d["dof"]) == n * 8 + 120
    assert list(d["dof_names"][d["order"]]) == task.readconfig("task")["action_joint_order"]
    assert d["links"].shape == (15 + n, 13, 7)
    c = task.readconfig("profile")
    np.testing.assert_allclose(
        d["limit_history"],
        np.repeat(
            [
                0.5,
                c["selected"]["startup_rad_s"],
                c["selected"]["travel_rad_s"],
                c["opening_rad_s"],
            ],
            [
                120 + 8 * on,
                c["selected"]["startup_steps"],
                8 * (off - on) - c["selected"]["startup_steps"],
                8 * (n - off),
            ],
        ),
    )
    b = poses(d["block"])
    t = poses(d["tray_dynamic"])
    np.testing.assert_allclose(t[0], init["tray"], atol=1.0e-4)
    half = np.array(task.block_spec()["size_m"]) * 0.5
    v0 = np.r_[half, 1.0]
    center = (b @ v0)[:, :3]
    rise = center[:, 2] - (init["block"] @ v0)[2]
    forces = norm(d["contact"], axis=-1)
    assert forces.shape == (len(b), 4)
    closed = np.repeat(np.r_[np.zeros(15), u], 8).astype(bool)
    held = (forces[:, :2] > 0).all(1)
    raised = held & closed & (rise > 0.020)
    lift = bool(np.convolve(raised.astype(int), np.ones(8), "valid").max() == 8)
    lost = bool((rise[raised.argmax() : 120 + off * 8] <= 0.020).any()) if lift else None
    gap = aperture(task, d)
    released = bool(not u[-1] and gap[-1] > 40 and not held[-1] and not forces[-1, :2].any())
    speed = norm(d["v"], axis=1)
    ang = norm(d["omega"], axis=1)
    rest = (speed < 0.005) & (ang < 0.05)
    settled = int(np.flatnonzero(~rest)[-1] + 1) if not rest.all() else 0
    dwell = len(rest) - settled
    row, col = init["row"], init["column"]
    seated = bool(
        task.seated(
            b[-1],
            t[-1],
            row,
            col,
            released=released,
            linear_speed=speed[-1],
            angular_speed=ang[-1],
            settled_steps=dwell,
        )
    )
    goal = task.cell(row, col)
    rel = inv(t) @ b
    corners = np.array([[a, c, e, 1] for a in [0, 0.0297] for c in [0, 0.0243] for e in [0, 0.064]])
    pts = (corners @ rel[-1].T)[:, :3] - goal
    clear = 1000 * (np.array([0.01975, 0.016]) - np.max(np.abs(pts[:, :2]), 0))
    tilt = float(np.degrees(np.arccos(np.clip(rel[-1, 2, 2], -1, 1))))
    assert seated == bool(
        released
        and clear.min() > 0
        and rest[-30:].all()
        and tilt < 3
        and abs(pts[:, 2].min()) < 0.0015
    )
    hit = np.flatnonzero(forces[:, 3] > 0)
    bottom = (rel @ np.r_[half[:2], 0, 1])[:, :3] - goal
    a = 119 + np.arange(n) * 8
    err = d["dof"][a + 8][:, d["order"]] - d["q_ref"]
    goal_pos = (t @ np.r_[goal, 1])[:, :3]
    obs = np.c_[d["dof"][a][:, d["order"]], gap[a] / 1000]
    np.savez(
        p / "observations.npz",
        qpos=obs,
        frame_steps=a,
        q_target=d["q_ref"],
        closure=u,
        opening_mm=gap[a],
        timestamp=np.arange(n) / 30,
    )
    report = {
        "id": p.name,
        "passed": bool(seated and lift and not lost),
        "stable_lift": lift,
        "lost": lost,
        "released": released,
        "seated": seated,
        "frames": n,
        "pose": init["proposal"],
        "mass_kg": float(d["mass"]),
        "warmup_xy_mm": norm(center[0, :2] - center[119, :2]) * 1000,
        "grasp_mm": gap[120 + 8 * (init["events"]["lift"] + 6)],
        "gap_open_mm": gap[119],
        "max_rise_mm": float(rise.max() * 1000),
        "slot_drift_mm": float(norm(goal_pos - goal_pos[0], axis=1).max() * 1000),
        "q_rmse_rad": np.sqrt(np.mean(err**2, 0)).tolist(),
        "first_contact_frame": (int(hit[0]) - 120) // 8 if len(hit) else None,
        "final_bottom_mm": (bottom[-1] * 1000).tolist(),
        "clearance_mm": clear.tolist(),
        "tilt_deg": tilt,
        "linear_mm_s": float(speed[-1] * 1000),
        "angular_rad_s": float(ang[-1]),
        "stable_steps": int(dwell),
        "sha256": digest(p / "physics.npz"),
        "task_sha256": digest(Path(__file__).with_name("task_cfg.py")),
        "worker_sha256": str(d["worker_sha"]),
        "observations_sha256": digest(p / "observations.npz"),
    }
    save(p / "audit.json", report)
    _log(
        p.name,
        lift,
        lost,
        seated,
        "rise/gap, tilt, bottom, drift",
        np.round(
            [
                report["max_rise_mm"],
                report["grasp_mm"],
                tilt,
                *report["final_bottom_mm"],
                report["slot_drift_mm"],
            ],
            3,
        ),
    )
    return report


def run(task: Station, root: Path) -> None:
    reports = []
    for a in load(root / "plan.json")["episodes"]:
        assert a["scene_sha256"] == digest(root / a["id"] / "scene.json")
        reports.append(evaluate(task, root / a["id"]))
    save(
        root / "audit.json",
        {"n": len(reports), "passed": sum(r["passed"] for r in reports), "episodes": reports},
    )
