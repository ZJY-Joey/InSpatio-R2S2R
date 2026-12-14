"""Review physical support after a payload is released into a container on a horizontal table."""

from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.station_rig import sha256_file


def _post_release(trace, physics, capture):
    """Match each measured geometric sample to its original action and physics step."""
    if sha256_file(physics) != capture["source_trajectory_sha256"] or capture["callback_errors"]:
        raise ValueError(
            "contact capture does not match the physics trajectory or has callback errors"
        )
    with np.load(physics, allow_pickle=False) as raw:
        phases = raw["phase"].astype(str)
    releases = np.flatnonzero(phases == "release")
    dt = float(capture["physics_dt"])
    control_dt = float(capture["control_dt"])
    if not (0 < dt <= control_dt and math.isfinite(control_dt)) or not len(releases):
        raise ValueError("expected valid physics timing and a release phase")
    decimation = round(control_dt / dt)
    total = len(phases) * decimation
    if (
        not math.isclose(decimation * dt, control_dt)
        or capture["number_of_actions"] != len(phases)
        or capture["actual_physics_steps"] != total
        or capture["poststeps"] != total
    ):
        raise ValueError("incomplete physics capture")
    first = int(releases[0]) * decimation + 1
    with trace.open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    if len(samples) != total - first + 1:
        raise ValueError("incomplete post-release geometry")
    for step, sample in enumerate(samples, first):
        row = (step - 1) // decimation
        if (
            int(sample["physics_step"]) != step
            or int(sample["control_row"]) != row
            or sample["phase"] != phases[row]
        ):
            raise ValueError(f"misaligned geometry at physics step {step}")
    return samples, first, decimation


def review_container_support(evidence: Path, physics: Path, table_collider: str) -> dict:
    """Evaluate geometry and pair impulses in a native post-release capture, preserving missing force."""
    inputs = {
        "acquisition": evidence / "contact-acquisition.json",
        "runtime": evidence / "runtime.json",
        "geometry": evidence / "post-release.csv",
        "points": evidence / "native-contact-points.jsonl.gz",
    }
    capture = json.loads(inputs["acquisition"].read_bytes())
    runtime = json.loads(inputs["runtime"].read_bytes())
    payload, container = runtime["prim_paths"]
    floor = runtime["floor_path"]
    if (
        not floor.startswith(container + "/")
        or not table_collider.startswith("/")
        or (
            table_collider in (payload, container)
            or table_collider.startswith((container + "/", payload + "/"))
        )
    ):
        raise ValueError("expected distinct payload, container floor and external table collider")
    weight = float(runtime["native_masses_after_reset_kg"][0]) * 9.81
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("invalid runtime payload weight")
    samples, first, decimation = _post_release(inputs["geometry"], physics, capture)
    dt = capture["physics_dt"]
    gaps = np.array([[float(s["box_floor_gap_mm"]), float(s["box_table_gap_mm"])] for s in samples])
    if not np.isfinite(gaps).all():
        raise ValueError("geometry contains a missing or non-finite clearance")

    table_counts = np.zeros(len(samples), dtype=int)
    floor_counts = np.zeros_like(table_counts)
    floor_load = np.zeros(len(samples))
    table_magnitudes = np.zeros(len(samples))
    table_upward = np.zeros(len(samples))
    table_events = []
    point_count = 0
    with gzip.open(inputs["points"], "rt") as stream:
        for line in stream:
            point_count += 1
            row, step, a, b, c, d, separation, normal, impulse, _ = json.loads(line)
            if not (1 <= step <= capture["poststeps"] and row == (step - 1) // decimation):
                raise ValueError("contact point is outside the captured step or action")
            if step < first or payload not in (a, b):
                continue
            other_actor, collider, sign = (b, d, 1) if a == payload else (a, c, -1)
            if collider not in (floor, table_collider):
                continue
            if (
                len(impulse) != 3
                or len(normal) != 3
                or not all(math.isfinite(v) for v in (separation, *impulse, *normal))
            ):
                raise ValueError(f"invalid contact at physics step {step}")
            i = step - first
            vertical = sign * impulse[2]  # Native contact impulse is expressed on actor zero.
            if collider == floor:
                if other_actor == container and abs(normal[2]) > 0.9:
                    floor_counts[i] += 1
                    floor_load[i] += vertical / dt
                continue
            magnitude = math.hypot(*impulse)
            table_counts[i] += 1
            table_magnitudes[i] += magnitude
            table_upward[i] += max(0.0, vertical)
            if vertical > 0:
                kind = "wrong_support"
            elif separation > 0 and magnitude == 0:
                kind = "separated_zero_impulse"
            else:
                kind = "other_contact"
            table_events.append(
                {
                    "step": step,
                    "kind": kind,
                    "separation_mm": separation * 1000,
                    "impulse_Ns": impulse,
                    "upward_impulse_Ns": max(0.0, vertical),
                }
            )
    if point_count != capture["record_count"] or not (
        np.array_equal(table_counts, [int(s["table_point_count"]) for s in samples])
        and np.array_equal(floor_counts, [int(s["floor_point_count"]) for s in samples])
        and np.allclose(
            table_magnitudes,
            [float(s["table_abs_impulse_Ns"]) for s in samples],
            atol=0,
            rtol=1e-10,
        )
    ):
        raise ValueError("geometry trace and raw contact capture disagree on their contact pairs")

    floor_min, table_min = gaps.min(axis=0).tolist()
    failures = {}
    for column, name, minimum in (
        (0, "inner_floor_penetration", -2.0),
        (1, "table_penetration", 0.0),
    ):
        idx = int(np.argmin(gaps[:, column]))
        if gaps[idx, column] < minimum:
            failures[name] = {
                "step": first + idx,
                "gap_mm": float(gaps[idx, column]),
                "minimum_mm": minimum,
            }
    if table_upward.any():
        idx = int(np.argmax(table_upward))
        failures["wrong_table_support"] = {
            "step": first + idx,
            "upward_impulse_Ns": float(table_upward[idx]),
        }
    contact_failures = bool(failures)
    ambiguous = any(e["kind"] == "other_contact" for e in table_events)
    contact_status = "FAIL" if contact_failures else ("UNVERIFIED" if ambiguous else "PASS")

    tail_steps = max(1, round(0.5 / dt))
    observed = int(np.count_nonzero(floor_counts[-tail_steps:]))
    ratio = float(floor_load[-tail_steps:].mean() / weight) if observed == tail_steps else None
    if ratio is not None and not 0.9 <= ratio <= 1.1:
        failures["terminal_floor_load"] = {"observed_weight_ratio": ratio, "expected": [0.9, 1.1]}
    status = "FAIL" if failures else contact_status
    if status == "PASS" and ratio is None:
        status = "UNVERIFIED"
    return {
        "profile": "container_support/v1",
        "status": status,
        "asset_rework_required": bool(failures),
        "failures": failures,
        "contact_status": contact_status,
        "payload": payload,
        "intended_support": floor,
        "excluded_support": table_collider,
        "min_inner_floor_gap_mm": floor_min,
        "min_table_gap_mm": table_min,
        "first_release_step": first,
        "post_release_steps": len(samples),
        "floor_penetration_limit_mm": 2.0,
        "table_penetration_limit_mm": 0.0,
        "table_upward_impulse_Ns": float(table_upward.sum()),
        "diagnostic_point_count": sum(e["kind"] == "separated_zero_impulse" for e in table_events),
        "table_events": table_events,
        "terminal_support": {
            "status": "UNVERIFIED"
            if ratio is None
            else ("FAIL" if "terminal_floor_load" in failures else "PASS"),
            "window_s": 0.5,
            "steps": tail_steps,
            "observed_steps": observed,
            "mean_weight_ratio": ratio,
            "expected_weight_ratio": [0.9, 1.1],
        },
        "physics_sha256": capture["source_trajectory_sha256"],
        "input_sha256": {key: sha256_file(path) for key, path in inputs.items()},
    }
