"""Independent audit of one replay: does the simulated episode end like the real one?

It reads the recorded episode, the replay's trace, the station record, the registered start
poses and the RGB final-state reference, and shares no code with the replay.

Reference from the real recording (measured joints, not commands):

- holds: the jaw closes onto something: the measured opening stays inside the task's hold range
  while the command asks for less, for long enough (short gaps merged);
- which object: the one nearest the tool point at the hold's start;
- where it goes: the tool point at release; onto the object found there, else onto the table.

Checks of the simulation: every object keeps its start pose while the world settles; each hold
has both fingers on the object for half its duration and lifts it; the final stack has the real
order, each object at its level, and each stacked object's offset from the one below matches the
real offset (absolute positions are reported, not gated: a camera and an arm calibrated
separately can disagree by more than the gate, and that offset cancels within a stack); objects
never held stay put; nothing tilts, flies or sinks; the joints track the real feedback; the real
fingertips never go below the table plane. Thresholds are the task's (``AUDIT_DEFAULTS``).
"""

from __future__ import annotations

import numpy as np

from r2s2r.datasets.episode_log import EpisodeLog
from r2s2r.real2sim.assembly import silhouette as sil
from r2s2r.real2sim.assembly.station_layer import Station
from r2s2r.real2sim.assembly.world import Task

AUDIT_SPEC = "r2s2r.world_replay_audit/v0"


def real_holds(log: EpisodeLog, start: float, grasp: dict) -> list[dict]:
    """When each gripper held something, on the replay's clock (seconds after ``start``)."""
    low, high = grasp["hold_opening_m"]
    holds = []
    for arm, (stamps, rows) in log.feedback.items():
        times, opening = stamps - start, rows[:, -1]
        asked_at, asked = log.command[arm][0] - start, log.command[arm][1][:, -1]
        command = asked[np.maximum(np.searchsorted(asked_at, times, side="right") - 1, 0)]
        on = (opening > low) & (opening < high) & (command < opening - grasp["hold_command_gap_m"])
        edges = np.flatnonzero(np.diff(np.r_[False, on, False].astype(int)))
        merged: list[list[int]] = []
        for first, last in zip(edges[::2], edges[1::2] - 1, strict=True):
            if merged and times[first] - times[merged[-1][1]] < grasp["hold_merge_s"]:
                merged[-1][1] = int(last)
            else:
                merged.append([int(first), int(last)])
        for first, last in merged:
            if times[last] - times[first] >= grasp["hold_min_s"]:
                holds.append({"arm": arm, "t0": float(times[first]), "t1": float(times[last])})
    return sorted(holds, key=lambda h: h["t0"])


def audit(
    station: Station, task: Task, log: EpisodeLog, trace, start: dict, reference: dict
) -> dict:
    """The audit record of a replay trace (``trace``: the loaded ``trace.npz``)."""
    limits, z = task.audit, station.table_z
    names = [str(n) for n in trace["objects"]]
    keys = [str(k) for k in trace["contact_keys"]]
    arms = [str(a) for a in trace["arms"]]
    hull = {n: task.objects[n].hull for n in names}
    rest = {n: sil.origin_height(hull[n]) for n in names}  # origin above the support
    top = {n: float(hull[n][:, 2].max()) for n in names}  # top above the origin
    t_start = float(trace["t_start"])
    feedback = {a: (log.feedback[a][0] - t_start, log.feedback[a][1]) for a in arms}

    def row_at(arm: str, time: float) -> np.ndarray:
        stamps, rows = feedback[arm]
        return rows[min(int(np.searchsorted(stamps, time)), len(stamps) - 1)]

    # The real reference: holds, the object each one carries, and where it is released.
    where = {n: np.array([start["objects"][n]["final"][k] for k in ("x", "y", "z")]) for n in names}
    start_at = {n: p.copy() for n, p in where.items()}
    transfers = []
    for hold in real_holds(log, t_start, task.grasp):
        arm = station.arms[hold["arm"]]
        stamps, rows = feedback[hold["arm"]]
        first, last = (
            int(np.searchsorted(stamps, hold["t0"])),
            int(np.searchsorted(stamps, hold["t1"])),
        )
        grasp_point = arm.tool(row_at(hold["arm"], hold["t0"]))[0]
        release_point = arm.tool(row_at(hold["arm"], hold["t1"]))[0]
        distance = {n: float(np.linalg.norm(grasp_point[:2] - where[n][:2])) for n in names}
        carried = min(distance, key=distance.get)
        lifted = arm.tool(rows[first : last + 1 : 5])[:, 2].max() - grasp_point[2]
        others = {
            n: float(np.linalg.norm(release_point[:2] - where[n][:2]))
            for n in names
            if n != carried
        }
        onto = (
            min(others, key=others.get)
            if others and min(others.values()) < task.grasp["support_radius_m"]
            else None
        )
        target_z = (where[onto][2] + top[onto] if onto else z) + rest[carried]
        target = np.array([release_point[0], release_point[1], target_z])
        transfers.append(
            {
                **hold,
                "object": carried,
                "grasp_distance_mm": 1000 * distance[carried],
                "real_lift_mm": 1000 * float(lifted),
                "support": onto or "table",
                "target_m": target.tolist(),
            }
        )
        where[carried] = target

    times, position, speed = trace["t"], trace["pos"], trace["speed"]
    contact, joints = trace["contact"], trace["q"]
    checks = []

    def check(name: str, value, op: str, limit, unit: str = "") -> None:
        passed = {"<=": value <= limit, ">=": value >= limit, "==": value == limit}[op]
        checks.append(
            {
                "name": name,
                "value": value,
                "op": op,
                "limit": limit,
                "unit": unit,
                "passed": bool(passed),
            }
        )

    def index_at(time: float) -> int:
        return int(np.clip(np.searchsorted(times, time), 0, len(times) - 1))

    settled = position[times < 0]
    for i, name in enumerate(names):
        drift = np.linalg.norm(settled[-1, i, :2] - start_at[name][:2])
        check(f"{name}: settle drift", float(1000 * drift), "<=", limits["settle_drift_mm"], "mm")
        change = abs(settled[-1, i, 2] - start_at[name][2])
        check(
            f"{name}: settle height change",
            float(1000 * change),
            "<=",
            limits["settle_drift_mm"],
            "mm",
        )
    rows_out = []
    for k, transfer in enumerate(transfers):
        i, arm = names.index(transfer["object"]), transfer["arm"]
        window = (times >= transfer["t0"]) & (times <= transfer["t1"])
        fingers = [keys.index(f"{arm}:{link}") for link in station.arms[arm].finger_links]
        held = float(contact[window][:, i, fingers].all(axis=1).mean()) if window.any() else 0.0
        lift = (
            float(position[window, i, 2].max() - position[index_at(transfer["t0"]), i, 2])
            if window.any()
            else 0.0
        )
        after = index_at(transfer["t1"] + 1.0)
        tag = f"transfer {k + 1} ({arm} arm, {transfer['object']} onto {transfer['support']})"
        check(f"{tag}: both fingers hold the object", held, ">=", limits["hold_fraction"])
        if transfer["real_lift_mm"] >= limits["real_lift_gate_mm"]:
            check(f"{tag}: lifted", 1000 * lift, ">=", limits["lift_mm"], "mm")
        target = np.array(transfer["target_m"])
        rows_out.append(
            {
                **transfer,
                "sim_hold_fraction": held,
                "sim_lift_mm": 1000 * lift,
                "sim_place_xy_mm": float(
                    1000 * np.linalg.norm(position[after, i, :2] - target[:2])
                ),
                "sim_place_dz_mm": float(1000 * (position[after, i, 2] - target[2])),
            }
        )
    carried_ever = {transfer["object"] for transfer in transfers}
    order_real = reference["order_bottom_to_top"]
    order_sim = sorted(names, key=lambda n: position[-1, names.index(n), 2])
    check(
        "final stack order matches the real last frame (bottom to top)",
        "/".join(order_sim),
        "==",
        "/".join(order_real),
    )
    real_xy = {n: np.array(r["xyz_m"][:2]) for n, r in reference["objects"].items()}
    final_rows = {}
    for k, name in enumerate(order_real):
        i = names.index(name)
        level = z + sum(sil.height(hull[n]) for n in order_real[:k]) + rest[name]
        row = {
            "sim_xyz_m": position[-1, i].tolist(),
            "real_rgb_xyz_m": reference["objects"][name]["xyz_m"],
            "real_rgb_fit_iou": reference["objects"][name]["iou"],
            "abs_xy_vs_real_rgb_mm": float(
                1000 * np.linalg.norm(position[-1, i, :2] - real_xy[name])
            ),
        }
        placed = [r for r in rows_out if r["object"] == name]
        if placed:
            row["xy_vs_real_release_point_mm"] = placed[-1]["sim_place_xy_mm"]
        offset = float(1000 * abs(position[-1, i, 2] - level))
        check(
            f"{name}: at its stack level ({k + 1} of {len(order_real)})",
            offset,
            "<=",
            limits["stack_level_mm"],
            "mm",
        )
        if k > 0:
            below = order_real[k - 1]
            relative_sim = position[-1, i, :2] - position[-1, names.index(below), :2]
            relative_real = real_xy[name] - real_xy[below]
            row["offset_on_object_below_mm"] = {
                "sim": (1000 * relative_sim).tolist(),
                "real": (1000 * relative_real).tolist(),
            }
            error = float(1000 * np.linalg.norm(relative_sim - relative_real))
            check(
                f"{name}: offset on {below} matches the real stack",
                error,
                "<=",
                limits["stack_offset_mm"],
                "mm",
            )
        final_rows[name] = row
    for i, name in enumerate(names):
        w, x, y, q_z = (float(c) for c in trace["quat"][-1, i])
        up = np.array([2 * (x * q_z - w * y), 2 * (y * q_z + w * x), 1 - 2 * (x * x + y * y)])
        tilt = float(np.degrees(np.arccos(min(1.0, np.abs(up).max()))))
        check(f"{name}: final tilt from upright", tilt, "<=", limits["tilt_deg"], "deg")
        if name not in carried_ever:
            moved = float(1000 * np.linalg.norm(position[-1, i, :2] - start_at[name][:2]))
            check(
                f"{name}: never held, stays put in the simulation",
                moved,
                "<=",
                limits["never_held_mm"],
                "mm",
            )
    check(
        "no object faster than the speed limit",
        float(speed.max()),
        "<=",
        limits["max_speed_m_s"],
        "m/s",
    )
    sink = min(float((position[:, i, 2] - (z + rest[n])).min()) for i, n in enumerate(names))
    check("no object sinks into the table", 1000 * sink, ">=", -limits["sink_mm"], "mm")
    tracking = {}
    running = times >= 0
    for j, name in enumerate(arms):
        arm, count = station.arms[name], len(station.arms[name].joints)
        real = np.stack(
            [
                np.interp(times[running], feedback[name][0], feedback[name][1][:, c])
                for c in range(count + 1)
            ],
            1,
        )
        sim = joints[running, j]
        error = np.degrees(sim[:, :count] - real[:, :count])
        sim_opening = arm.opening(sim[:, count:])
        holding = np.zeros(int(running.sum()), bool)
        for transfer in transfers:
            if transfer["arm"] == name:
                holding |= (times[running] >= transfer["t0"]) & (times[running] <= transfer["t1"])
        real_low = (
            min(float(arm.finger_triangles(row)[:, :, 2].min()) for row in feedback[name][1][::10])
            - z
        )
        sim_rows = np.c_[joints[::25, j, :count], arm.opening(joints[::25, j, count:])]
        sim_low = min(float(arm.finger_triangles(row)[:, :, 2].min()) for row in sim_rows) - z
        tracking[name] = {
            "joint_rmse_deg": float(np.sqrt(np.mean(error**2))),
            "joint_max_err_deg": float(np.abs(error).max()),
            "opening_err_in_holds_mm": float(
                1000 * np.abs(sim_opening[holding] - real[holding, -1]).mean()
            )
            if holding.any()
            else None,
            "real_lowest_fingertip_above_table_mm": 1000 * real_low,
            "sim_lowest_fingertip_above_table_mm": 1000 * sim_low,
        }
        check(
            f"{name}: joint tracking RMSE against real feedback",
            tracking[name]["joint_rmse_deg"],
            "<=",
            limits["joint_rmse_deg"],
            "deg",
        )
        check(
            f"{name}: real fingertips never below the table plane",
            1000 * real_low,
            ">=",
            -limits["fingertip_below_table_mm"],
            "mm",
        )
    return {
        "spec": AUDIT_SPEC,
        "verdict": "PASS" if all(c["passed"] for c in checks) else "FAIL",
        "passed": sum(c["passed"] for c in checks),
        "checks_total": len(checks),
        "failed": [c["name"] for c in checks if not c["passed"]],
        "transfers": rows_out,
        "final_state": final_rows,
        "order_real": order_real,
        "order_sim": order_sim,
        "tracking": tracking,
        "thresholds": limits,
        "checks": checks,
    }


def summarize(nominal: dict, variants: dict[str, dict | None]) -> dict:
    """The robustness matrix: the nominal audit and each variant's (None: not run)."""
    rows = {}
    for name, record in variants.items():
        if record is None:
            rows[name] = {"verdict": "MISSING"}
            continue
        offsets = {
            c["name"].split(":")[0]: round(c["value"], 1)
            for c in record["checks"]
            if "offset on" in c["name"]
        }
        rows[name] = {
            "verdict": record["verdict"],
            "passed": f"{record['passed']}/{record['checks_total']}",
            "failed": record["failed"],
            "stack_offset_error_mm": offsets,
        }
    passed = sum(row["verdict"] == "PASS" for row in rows.values())
    return {
        "nominal": nominal["verdict"],
        "variants_passed": passed,
        "variants_total": len(rows),
        "variants": rows,
    }
