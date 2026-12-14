"""The replay audit on a synthetic transfer: what passes, and what each kind of failure trips."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from r2s2r.real2sim.assembly.world import GRASP_DEFAULTS
from r2s2r.real2sim.qc import audit

pytestmark = pytest.mark.fast


@pytest.fixture(scope="module")
def transfer(world_parts, world_station, world_pair):
    return world_parts.transfer_episode(world_station, world_pair)


def run(world_station, world_pair, transfer, **changes) -> dict:
    log, poses, final, trace = transfer
    return audit.audit(world_station, world_pair, log, {**trace, **changes}, poses, final)


def test_the_real_hold_is_found_in_the_measured_opening(transfer):
    holds = audit.real_holds(transfer[0], 0.0, GRASP_DEFAULTS)
    assert len(holds) == 1 and holds[0]["arm"] == "right"
    assert holds[0]["t0"] == pytest.approx(1.7, abs=0.021) and holds[0]["t1"] == pytest.approx(
        4.58, abs=0.021
    )


def test_a_replay_that_ends_like_the_recording_passes(world_station, world_pair, transfer):
    result = run(world_station, world_pair, transfer)
    assert (
        result["verdict"] == "PASS"
        and result["failed"] == []
        and result["passed"] == result["checks_total"]
    )
    (row,) = result["transfers"]
    assert (row["arm"], row["object"], row["support"]) == ("right", "alpha", "beta")
    assert row["real_lift_mm"] == pytest.approx(100, abs=1) and row["sim_lift_mm"] == pytest.approx(
        100, abs=2
    )
    assert row["sim_hold_fraction"] == 1.0 and row["target_m"][2] == pytest.approx(0.075)
    assert result["order_sim"] == ["beta", "alpha"] == result["order_real"]
    final = result["final_state"]["alpha"]
    assert final["offset_on_object_below_mm"]["real"] == pytest.approx([4.0, -3.0])
    assert final["offset_on_object_below_mm"]["sim"] == pytest.approx([0.0, 0.0], abs=1e-6)
    assert result["tracking"]["right"]["joint_rmse_deg"] < 0.05
    assert result["tracking"]["right"]["opening_err_in_holds_mm"] == pytest.approx(0.0, abs=0.5)
    names = [check["name"] for check in result["checks"]]
    assert "beta: never held, stays put in the simulation" in names
    assert "alpha: offset on beta matches the real stack" in names and len(names) == 19


def failed(world_station, world_pair, transfer, **changes) -> list[str]:
    result = run(world_station, world_pair, transfer, **changes)
    assert result["verdict"] == "FAIL"
    return result["failed"]


def test_each_kind_of_failure_trips_its_own_check(world_station, world_pair, transfer):
    trace = transfer[3]
    assert failed(world_station, world_pair, transfer, contact=np.zeros_like(trace["contact"])) == [
        "transfer 1 (right arm, alpha onto beta): both fingers hold the object"
    ]
    dropped = trace["pos"].copy()  # the object slips out of the gripper and stays on the table
    dropped[:, 0] = dropped[0, 0]
    names = failed(world_station, world_pair, transfer, pos=dropped)
    assert "transfer 1 (right arm, alpha onto beta): lifted" in names
    assert "final stack order matches the real last frame (bottom to top)" in names
    assert "alpha: at its stack level (2 of 2)" in names
    off = trace["pos"].copy()  # stacked, but 21 mm from where the real one sits on the lower object
    off[trace["t"] >= 4.6, 0, 0] += 0.025
    assert failed(world_station, world_pair, transfer, pos=off) == [
        "alpha: offset on beta matches the real stack"
    ]
    pushed = trace["pos"].copy()  # the lower object, never held, is knocked 15 mm away
    pushed[trace["t"] >= 3.0, 1, 1] += 0.015
    names = failed(world_station, world_pair, transfer, pos=pushed)
    assert "beta: never held, stays put in the simulation" in names
    tipped = trace["quat"].copy()
    tipped[-1, 0] = [np.cos(np.radians(10)), np.sin(np.radians(10)), 0.0, 0.0]  # 20 deg about x
    assert failed(world_station, world_pair, transfer, quat=tipped) == [
        "alpha: final tilt from upright"
    ]
    lagging = trace["q"].copy()
    lagging[:, 1, 0] += np.radians(8)
    assert failed(world_station, world_pair, transfer, q=lagging) == [
        "right: joint tracking RMSE against real feedback"
    ]
    sunk = trace["pos"].copy()
    sunk[10:20, 1, 2] -= 0.004
    assert "no object sinks into the table" in failed(world_station, world_pair, transfer, pos=sunk)


def test_thresholds_come_from_the_task(world_station, world_pair, transfer):
    strict = copy.copy(world_pair)
    strict.audit = {**world_pair.audit, "stack_offset_mm": 4.0}
    log, poses, final, trace = transfer
    result = audit.audit(world_station, strict, log, trace, poses, final)
    assert (
        result["failed"] == ["alpha: offset on beta matches the real stack"]
        and result["thresholds"]["stack_offset_mm"] == 4.0
    )


def test_the_robustness_matrix_counts_what_passed(world_station, world_pair, transfer):
    good = run(world_station, world_pair, transfer)
    off = transfer[3]["pos"].copy()
    off[transfer[3]["t"] >= 4.6, 0, 0] += 0.025
    bad = run(world_station, world_pair, transfer, pos=off)
    matrix = audit.summarize(good, {"pose1": good, "mu-25": bad, "half_step": None})
    assert (matrix["nominal"], matrix["variants_passed"], matrix["variants_total"]) == (
        "PASS",
        1,
        3,
    )
    assert matrix["variants"]["half_step"] == {"verdict": "MISSING"}
    assert matrix["variants"]["mu-25"]["stack_offset_error_mm"] == {
        "alpha": pytest.approx(21.2, abs=0.2)
    }
