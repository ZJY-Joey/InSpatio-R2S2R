"""Regression and end-to-end tests for robot-agnostic primitives, stages, diagnose, generic bridge, and 6-DOF demo."""

from __future__ import annotations

import importlib.util
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from r2s2r.code_policy.contract import validate_contract, write_binding
from r2s2r.code_policy.evaluate import diagnose_episode, evaluate_policy
from r2s2r.code_policy.freeze import export_trial_deliverable, freeze_deliverable
from r2s2r.code_policy.real_worker import RealRobotWorker
from r2s2r.code_policy.sim_helpers import (
    ActuatorFidelitySimulator,
    HardwareFidelityConfig,
    check_container_safety,
    check_end_of_episode_park,
    inject_oblique_wall_bleed,
    is_cleanly_inside_container,
)
from r2s2r.policies.code_policy.classical import (
    BinWaitTracker,
    ContainerDetection,
    EmptyTableGuard,
    GripperGateConfig,
    JointArrivalMonitor,
    PhysicalGripperGate,
    TablePlane,
    payload_carry_speed,
    sample_diverse_bin_slots,
    verify_release_clears_container,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CODE_POLICY_DIR = REPO_ROOT / "src" / "r2s2r" / "code_policy"

pytestmark = pytest.mark.mujoco


def test_cli_help_doctor_and_14_cards():
    """Verify `r2s2r code-policy --help` (argparse %% fix), `doctor`, and all 14 know-how cards."""
    r_help = subprocess.run(
        [sys.executable, "-m", "r2s2r.cli", "code-policy", "--help"], capture_output=True, text=True
    )
    assert r_help.returncode == 0, r_help.stderr
    assert "diagnose" in r_help.stdout
    assert "export-trial" in r_help.stdout

    r_doc = subprocess.run(
        [sys.executable, "-m", "r2s2r.cli", "code-policy", "doctor"], capture_output=True, text=True
    )
    assert r_doc.returncode == 0, r_doc.stderr
    assert "14 know-how cards" in r_doc.stdout
    assert "piper" in r_doc.stdout

    r_cards = subprocess.run(
        [sys.executable, "-m", "r2s2r.cli", "code-policy", "cards", "unwind"],
        capture_output=True,
        text=True,
    )
    assert r_cards.returncode == 0, r_cards.stderr
    assert "physical_gripper_encoder_close_release_wait.md" in r_cards.stdout


def test_joint_arrival_monitor_droop_via_and_anti_deadlock():
    mon = JointArrivalMonitor()
    q_goal = np.zeros(7, dtype=np.float64)  # Arbitrary 7-DOF arm

    # 1. Via-point blending passes within ~3.5 deg without zero velocity
    ok, reason = mon.check(
        "arm0", np.full(7, math.radians(3.0)), q_goal, np.full(7, 0.5), 0.10, is_via_point=True
    )
    assert ok and reason == "via_blend"

    # 2. Loaded PD gravity droop (+2.4 deg, stopped) settles in 0.10 s instead of hanging forever
    q_droop = np.array([0.0, 0.0, 0.0, 0.0, math.radians(2.4), 0.0, 0.0])
    v_zero = np.zeros(7)
    ok0, _ = mon.check("arm0", q_droop, q_goal, v_zero, 1.00, loaded=True)
    assert not ok0
    ok1, reason1 = mon.check("arm0", q_droop, q_goal, v_zero, 1.12, loaded=True)
    assert ok1 and reason1 == "droop_settled"

    # 3. Hard anti-deadlock ceiling (0.35 s) even if encoder velocity stays noisy inside droop band
    mon.reset()
    v_noisy = np.full(7, 0.04)
    assert not mon.check("arm0", q_droop, q_goal, v_noisy, 2.00, loaded=True)[0]
    ok2, reason2 = mon.check("arm0", q_droop, q_goal, v_noisy, 2.40, loaded=True)
    assert ok2 and reason2 == "anti_deadlock"


def test_physical_gripper_gate_finite_rate_close_slow_unwind_and_gripless():
    # Gripless arm passes immediately
    gate_none = PhysicalGripperGate(GripperGateConfig.from_contract({}))
    assert not gate_none.enabled
    assert gate_none.step_close("arm", 0.0, 0.0, 0.02)[1] is True
    assert gate_none.step_release("arm", 0.0, 0.0, 0.02)[1] is True
    assert gate_none.is_physically_open(0.0) is True

    # Finite-rate gripper (Robotiq-like 85 mm stroke closing at 45 mm/s -> stalls on 40 mm object)
    cfg = GripperGateConfig.from_contract(
        {"gripper": {"min_opening_m": 0.0, "max_opening_m": 0.085}}
    )
    gate = PhysicalGripperGate(cfg)
    g_meas = 0.084
    gate.begin_close("right", g_meas, 0.0)
    clamped_at = None
    for step in range(1, 150):
        t = step * 0.02
        _cmd, done, _ = gate.step_close("right", g_meas, t, 0.02, item_height_m=0.06)
        # Simulate finite 45 mm/s jaw stopping on a 40 mm object
        g_meas = max(0.040, g_meas - 0.045 * 0.02)
        if done:
            clamped_at = (step, g_meas)
            break
    assert clamped_at is not None
    # Must NOT prematurely declare clamped while jaws are still wide open!
    assert clamped_at[1] <= 0.0415

    # Slow 2.3 s firmware unwind during release: must NOT retract while still at 42 mm!
    gate.begin_release("right", 0.040, 10.0)
    assert gate._cmd_m["right"] >= 0.0399  # Command snapped immediately to measured opening
    g_meas = 0.040
    released_at = None
    for step in range(1, 220):
        t = 10.0 + step * 0.02
        # Hold at 40 mm for 1.2 s (firmware internal preload unwind), then open at 40 mm/s up to 83 mm
        if step > 60:
            g_meas = min(0.083, g_meas + 0.040 * 0.02)
        _, done, _ = gate.step_release("right", g_meas, t, 0.02)
        if done:
            released_at = (t - 10.0, g_meas)
            break
    assert released_at is not None
    assert released_at[1] >= 0.080
    assert gate.is_physically_open(0.083) is True
    assert gate.is_physically_open(0.045) is False


def test_bin_wait_tracker_empty_table_guard_and_diverse_wall_clear_slots():
    # EmptyTableGuard ignores occluded empty frames while a retiring arm is active
    eg = EmptyTableGuard(confirm_frames=2)
    assert not eg.update(0, retiring_arms_active=True)
    assert not eg.update(0, retiring_arms_active=True)
    assert not eg.update(0, retiring_arms_active=False)
    assert eg.update(0, retiring_arms_active=False) is True

    # BinWaitTracker debounces 2 frames and exits cleanly on arm occlusion timeout
    bwt = BinWaitTracker(
        shift_trigger_m=0.028, confirm_frames=2, occlusion_timeout_s=1.0, total_timeout_s=1.8
    )
    planned = np.array([0.0, 0.0])
    shifted = np.array([0.05, 0.0])
    assert not bwt.should_trigger_wait(planned, shifted, full_walls_visible=True)
    assert bwt.should_trigger_wait(planned, shifted, full_walls_visible=True) is True
    assert not bwt.step_wait(None, 10.0)[0]
    done, _, reason = bwt.step_wait(None, 11.1)
    assert done and reason == "wait_bin_occlusion_fallback"

    # Diverse slot sampling ignores sparse oblique front+back wall bleed & verifies 3D clearance
    plane = TablePlane(a=0.0, b=0.0, c=0.0)
    container = ContainerDetection(
        center_xy=np.array([0.0, 0.0]),
        length_m=0.255,
        width_m=0.175,
        rim_z_m=0.095,
        yaw_rad=0.0,
        n_points=500,
    )
    bleed_pts = inject_oblique_wall_bleed(
        np.zeros((0, 3)),
        container_center_xy=container.center_xy,
        container_yaw_rad=0.0,
        container_length_m=container.length_m,
        container_width_m=container.width_m,
        container_height_m=container.rim_z_m,
        n_points_per_wall=14,
        rng=np.random.default_rng(7),
    )
    slots = sample_diverse_bin_slots(
        bleed_pts,
        plane,
        container,
        item_long_m=0.06,
        item_short_m=0.04,
        item_height_m=0.06,
        min_slot_sep_m=0.008,
        max_candidates=12,
    )
    assert len(slots) >= 6
    # Verify spatial spread across container (not clustered in one corner)
    xs = [float(s.local_xy[0]) for s in slots]
    assert (max(xs) - min(xs)) >= 0.04

    ok_center, _ = verify_release_clears_container(
        container,
        release_world_xyz=np.array([0.0, 0.0, 0.04]),
        grasp_yaw_rad=0.0,
        open_gap_m=0.088,
        item_long_m=0.06,
        item_short_m=0.04,
    )
    assert ok_center is True

    ok_wall, wall_reason = verify_release_clears_container(
        container,
        release_world_xyz=np.array([0.0, 0.072, 0.04]),
        grasp_yaw_rad=0.0,
        open_gap_m=0.088,
        item_long_m=0.06,
        item_short_m=0.04,
    )
    assert ok_wall is False
    assert "hits_wall" in wall_reason
    assert payload_carry_speed(1.2, carrying=True, item_height_m=0.18) < payload_carry_speed(
        1.2, carrying=True, item_height_m=0.08
    )


def test_sim_helpers_fidelity_and_dual_rim_straddle_rejection():
    fid = ActuatorFidelitySimulator(
        ["arm0"],
        HardwareFidelityConfig(
            grip_speed_m_s=0.05,
            physical_max_opening_m=0.0875,
            unloaded_droop_rad=0.02,
            loaded_droop_rad=0.05,
            droop_joint_indices=(3,),
        ),
    )
    fid.reset({"arm0": 0.0875})
    g1 = fid.step_gripper("arm0", 0.095, 0.02, max_cmd_m=0.090)
    assert math.isclose(g1, 0.0875, abs_tol=1e-6)
    g2 = fid.step_gripper("arm0", 0.0, 0.02, max_cmd_m=0.090)
    assert math.isclose(g2, 0.0865, abs_tol=1e-6)
    q_obs = fid.apply_droop_to_observed_q(np.zeros(6), carrying=True)
    assert math.isclose(q_obs[3], 0.05, abs_tol=1e-6)

    # Dual-rim straddle (bottom sitting at 0.090 m on a 0.095 m tall bin) MUST be rejected!
    ok_straddle, reason = is_cleanly_inside_container(
        item_pos_xyz=np.array([0.0, 0.0, 0.110]),
        item_bottom_z_m=0.090,
        container_center_xyz=np.array([0.0, 0.0, 0.0]),
        container_yaw_rad=0.0,
        container_length_m=0.255,
        container_width_m=0.175,
        container_height_m=0.095,
    )
    assert not ok_straddle and reason == "stack_or_rim_straddle"

    ok_floor, _ = is_cleanly_inside_container(
        item_pos_xyz=np.array([0.04, 0.01, 0.034]),
        item_bottom_z_m=0.005,
        container_center_xyz=np.array([0.0, 0.0, 0.0]),
        container_yaw_rad=0.0,
        container_length_m=0.255,
        container_width_m=0.175,
        container_height_m=0.095,
    )
    assert ok_floor is True

    viols = check_container_safety(
        current_pos_xyz=np.array([0.06, 0.0, 0.0]),
        expected_pos_xyz=np.array([0.0, 0.0, 0.0]),
        up_vector_world=np.array([0.0, 0.0, 1.0]),
        max_shift_m=0.04,
    )
    assert len(viols) == 1 and "excursion" in viols[0]

    park_ok, issues = check_end_of_episode_park(
        q_pos={"arm0": np.zeros(6)},
        gripper_pos={"arm0": 0.040},
        contract={
            "robot": {"park_rest_q_deg": [0, 0, 0, 0, 0, 0], "gripper": {"max_opening_m": 0.088}}
        },
    )
    assert not park_ok and any("gripper_not_open" in i for i in issues)


def test_generic_100hz_bridge_template_readonly_and_multiarm_chunks():
    bridge_path = CODE_POLICY_DIR / "transports" / "http_100hz.py"
    spec = importlib.util.spec_from_file_location("generic_100hz_bridge", str(bridge_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["generic_100hz_bridge"] = mod
    spec.loader.exec_module(mod)

    sent: list[tuple[str, list[float], float]] = []
    hooks = mod.RobotDriverHooks(
        read_state=lambda: {
            "q_pos": {"a": [0.0] * 7, "b": [0.0] * 7},
            "q_vel": {},
            "gripper_pos": {"a": 0.08, "b": 0.08},
        },
        send_joint_and_grip=lambda s, q, g: sent.append((s, q, g)),
        emergency_stop=lambda: None,
        park_all=lambda: None,
    )
    srv_ro = mod.Local100HzStreamServer(
        hooks, stream_hz=1000.0
    )  # Defaults to strict read-only (allow_command=False)
    assert srv_ro.allow_command is False
    res_ro = srv_ro.execute_chunk(
        {
            "side": "a",
            "q_traj": [[0.0] * 7, [0.1] * 7],
            "grip_target_m": [0.08, 0.04],
            "src_dt_s": 0.002,
        }
    )
    assert res_ro["ok"] is False and res_ro["error"] == "read_only_bridge"

    srv_rw = mod.Local100HzStreamServer(hooks, stream_hz=1000.0, allow_command=True)
    res_ma = srv_rw.execute_multiarm_chunk(
        {
            "src_dt_s": 0.002,
            "arms": {
                "a": {"q_traj": [[0.0] * 7, [0.1] * 7], "grip_target_m": [0.08, 0.04]},
                "b": {"q_traj": [[0.0] * 7, [-0.1] * 7], "grip_target_m": 0.08},
            },
        }
    )
    assert res_ma["ok"] is True and res_ma["steps_streamed"] == 3
    a_grips = [g for s, _, g in sent if s == "a"]
    assert math.isclose(a_grips[0], 0.08, abs_tol=1e-6)
    assert math.isclose(a_grips[-1], 0.04, abs_tol=1e-6)
    assert mod.Http100HzHardwareTransport.supports_trajectory_chunks is True


def test_articulated_6dof_demo_full_two_stage_pipeline(tmp_path: Path):
    """End-to-end verification of Stage-1 -> export-trial -> diagnose -> full dev -> sealed -> freeze -> --check-only & --home."""
    mujoco = pytest.importorskip("mujoco")
    src_demo = REPO_ROOT / "examples" / "01_desktop_quickstart" / "code_policy_6dof"
    # Verify all 6-DOF arm links preserve real physical collisions (no contype=0 shortcuts)
    robot_m = mujoco.MjModel.from_xml_path(str(src_demo / "assets" / "arm_6dof_robot.xml"))
    for gname in (
        "right_base_geom",
        "right_l1_geom",
        "right_l2_geom",
        "right_l3_geom",
        "right_l4_geom",
        "right_l5_geom",
        "right_palm",
        "right_pad_l",
        "right_pad_r",
    ):
        gid = mujoco.mj_name2id(robot_m, mujoco.mjtObj.mjOBJ_GEOM, gname)
        assert gid >= 0 and robot_m.geom_contype[gid] > 0 and robot_m.geom_conaffinity[gid] > 0
    task_dir = tmp_path / "articulated_6dof_pickbin_demo"
    shutil.copytree(
        src_demo,
        task_dir,
        ignore=shutil.ignore_patterns("runs", "deliverables", "trials", "__pycache__"),
    )

    contract, report = validate_contract(task_dir)
    assert report.valid, report.errors
    write_binding(report, contract)

    # 1. Stage-1 qualification WITHOUT editing task_contract.yaml
    sc_s1, _, gate_s1 = evaluate_policy(
        task_dir, "policies/articulated_classical.py", split="dev", stage="stage1", workers=1
    )
    assert gate_s1.passed, gate_s1.failures
    assert list(sc_s1["by_regime"].keys()) == ["nominal_pickbin"]

    # 2. Export Stage-1 trial bundle & verify Day-0 --check-only + --home
    trial_dir, trial_manifest = export_trial_deliverable(
        task_dir,
        Path("policies/articulated_classical.py"),
        stage="stage1",
        allow_unsealed_trial=True,
        vel_scale=0.75,
    )
    assert trial_manifest["stage"] == "stage1"
    worker_trial = RealRobotWorker(trial_dir)
    assert worker_trial.run_check_only() == 0
    assert worker_trial.run_home(vel_scale=0.25, open_gripper_first=True) == 0

    # 3. Single-episode forensic `diagnose` on sim2real_perturbed (finite jaw rate + droop + ceiling)
    diag = diagnose_episode(task_dir, "policies/articulated_classical.py", split="dev", seed=201)
    assert diag["result"]["success"] is True
    assert diag["final_park_ok"] is True
    assert diag["final_grip_open_ok"] is True
    assert len(diag["timeline"]) >= 5

    # 4. Stage-2 full dev + sealed gate + immutable production freeze
    _, _, gate_dev = evaluate_policy(
        task_dir, "policies/articulated_classical.py", split="dev", workers=2
    )
    assert gate_dev.passed, gate_dev.failures
    _, _, gate_sealed = evaluate_policy(
        task_dir, "policies/articulated_classical.py", split="sealed", workers=2
    )
    assert gate_sealed.passed, gate_sealed.failures

    out_dir, manifest = freeze_deliverable(task_dir, Path("policies/articulated_classical.py"))
    assert manifest["sealed_gate_passed"] is True
    worker_prod = RealRobotWorker(out_dir)
    assert worker_prod.run_check_only() == 0
