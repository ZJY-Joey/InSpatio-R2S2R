"""Regression cases for deciding when a placed payload actually needs asset rework."""

import csv
import gzip
import hashlib
import json
import math

import numpy as np
import pytest

from r2s2r.cli.__main__ import main
from r2s2r.real2sim.qc.container_support import review_container_support
from r2s2r.real2sim.qc.reconstruction_motion import containment_probe_fit

pytestmark = pytest.mark.fast
PAYLOAD, BIN, TABLE = "/Payload", "/Bin", "/Table"


@pytest.mark.parametrize(
    ("span_mm", "insufficient"), [([84, 57, 26], ["z"]), ([27, 28, 34], ["x"]), ([28, 28, 34], [])]
)
def test_standard_sphere_fit_uses_enclosure_and_rim_tolerances(span_mm, insufficient):
    hull = np.array([[0, 0, 0], span_mm]) / 1000
    fit = containment_probe_fit(hull)
    assert fit["minimum_span_mm"] == pytest.approx([28, 28, 34])
    assert fit["insufficient_axes"] == insufficient


def capture(path, *, table=(), floor_gap=0, table_gap=3, floor_force=9.81, missing=()):
    physics = path / "physics.npz"
    np.savez(physics, phase=["approach", "release", "retreat", "settle"])
    runtime = {
        "prim_paths": [PAYLOAD, BIN],
        "floor_path": BIN + "/Base",
        "native_masses_after_reset_kg": [1, 2],
    }
    (path / "runtime.json").write_text(json.dumps(runtime))

    def point(step, first, second, collider0, collider1, gap, impulse):
        return [
            step - 1,
            step,
            first,
            second,
            collider0,
            collider1,
            gap,
            [0, 0, 1],
            impulse,
            [0, 0, 0],
        ]

    # The object starts on the table. The loaded bin also rests on the table at release.
    points = [
        point(1, PAYLOAD, TABLE, PAYLOAD + "/Hull", TABLE, 0, [0, 0, 2]),
        point(2, BIN, TABLE, BIN + "/Base", TABLE, 0, [0, 0, 5]),
    ]
    with (path / "post-release.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "physics_step",
                "control_row",
                "phase",
                "box_floor_gap_mm",
                "box_table_gap_mm",
                "floor_point_count",
                "table_point_count",
                "table_abs_impulse_Ns",
            ]
        )
        for step, phase in enumerate(["release", "retreat", "settle"], 2):
            if step not in missing:
                points.append(
                    point(
                        step,
                        PAYLOAD,
                        BIN,
                        PAYLOAD + "/Hull",
                        BIN + "/Base",
                        0,
                        [0, 0, floor_force * 0.25],
                    )
                )
            reports = table if step == 2 else ()
            for gap, impulse, reverse in reports:
                bodies = (
                    (TABLE, PAYLOAD, TABLE, PAYLOAD + "/Hull")
                    if reverse
                    else (PAYLOAD, TABLE, PAYLOAD + "/Hull", TABLE)
                )
                points.append(point(step, *bodies, gap, impulse))
            writer.writerow(
                [
                    step,
                    step - 1,
                    phase,
                    floor_gap,
                    table_gap,
                    int(step not in missing),
                    len(reports),
                    sum(math.hypot(*j) for _, j, _ in reports),
                ]
            )
    with gzip.open(path / "native-contact-points.jsonl.gz", "wt") as f:
        for p in points:
            f.write(json.dumps(p) + "\n")
    acquisition = {
        "source_trajectory_sha256": hashlib.sha256(physics.read_bytes()).hexdigest(),
        "callback_errors": [],
        "physics_dt": 0.25,
        "control_dt": 0.25,
        "number_of_actions": 4,
        "actual_physics_steps": 4,
        "poststeps": 4,
        "record_count": len(points),
    }
    (path / "contact-acquisition.json").write_text(json.dumps(acquisition))
    return physics


def test_diagnostic_and_missing_tail_go_through_cli(tmp_path):
    physics = capture(tmp_path, table=[(0.003, [0, -0.0, 0], False)], missing=[4])
    out = tmp_path / "review.json"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "world",
                "container-support",
                "--evidence",
                str(tmp_path),
                "--physics",
                str(physics),
                "--table-collider",
                TABLE,
                "--out",
                str(out),
            ]
        )
    assert exc.value.code != 0
    result = json.loads(out.read_bytes())
    assert result["contact_status"] == "PASS"
    assert result["diagnostic_point_count"] == 1 and result["table_events"][0]["separation_mm"] == 3
    assert result["status"] == "UNVERIFIED" and not result["asset_rework_required"]
    assert result["terminal_support"]["mean_weight_ratio"] is None


def test_observed_intended_load_and_pre_release_table_support_pass(tmp_path):
    p = capture(tmp_path, table=[(0.003, [0, 0, 0], True)], floor_gap=-2)
    r = review_container_support(tmp_path, p, TABLE)
    assert r["status"] == "PASS" and not r["asset_rework_required"]
    assert r["terminal_support"]["mean_weight_ratio"] == pytest.approx(1)


@pytest.mark.parametrize(
    ("floor_gap", "table_gap", "reason"),
    [(-2.01, 3, "inner_floor_penetration"), (0, -0.001, "table_penetration")],
)
def test_geometry_can_fail_even_with_predictive_zero_load(tmp_path, floor_gap, table_gap, reason):
    p = capture(
        tmp_path, table=[(0.003, [0, 0, 0], False)], floor_gap=floor_gap, table_gap=table_gap
    )
    r = review_container_support(tmp_path, p, TABLE)
    assert r["status"] == "FAIL" and r["asset_rework_required"] and reason in r["failures"]
    assert r["diagnostic_point_count"] == 1


@pytest.mark.parametrize(("reverse", "sign"), [(False, 1), (True, -1)])
def test_upward_impulse_on_payload_fails_in_both_pair_orders(tmp_path, reverse, sign):
    p = capture(
        tmp_path, table=[(0.003, [0, 0, 0], False), (0.003, [0, 0, sign * 0.00001], reverse)]
    )
    r = review_container_support(tmp_path, p, TABLE)
    assert r["diagnostic_point_count"] == 1 and r["contact_status"] == "FAIL"
    assert r["failures"]["wrong_table_support"]["upward_impulse_Ns"] == pytest.approx(0.00001)


def test_zero_reported_load_is_observed_and_incorrect(tmp_path):
    p = capture(tmp_path, floor_force=0)
    r = review_container_support(tmp_path, p, TABLE)
    assert r["terminal_support"]["mean_weight_ratio"] == 0
    assert r["asset_rework_required"] and "terminal_floor_load" in r["failures"]


@pytest.mark.parametrize(("gap", "impulse"), [(0, [0, 0, 0]), (0.003, [0.01, 0, 0])])
def test_other_contacts_hold_review_without_misclassifying_support(tmp_path, gap, impulse):
    p = capture(tmp_path, table=[(gap, impulse, False)])
    r = review_container_support(tmp_path, p, TABLE)
    assert r["contact_status"] == "UNVERIFIED" and not r["asset_rework_required"]
    assert r["diagnostic_point_count"] == 0


def test_wrong_collider_and_incomplete_capture_do_not_pass(tmp_path):
    p = capture(tmp_path, table=[(0.003, [0, 0, 0], False)])
    with pytest.raises(ValueError, match="disagree"):
        review_container_support(tmp_path, p, "/Other")
    trace = tmp_path / "post-release.csv"
    trace.write_text("\n".join(trace.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="incomplete post-release"):
        review_container_support(tmp_path, p, TABLE)
