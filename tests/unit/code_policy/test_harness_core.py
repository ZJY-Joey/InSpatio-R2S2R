"""Unit and end-to-end tests of the code-policy harness on the procedural dual-arm fixture."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from r2s2r.code_policy.asset_audit import audit_stl_file
from r2s2r.code_policy.contract import validate_contract, verify_binding, write_binding
from r2s2r.code_policy.evaluate import (
    audit_policy_source,
    evaluate_policy,
    ledger_path,
    verify_ledger,
)
from r2s2r.code_policy.freeze import export_trial_deliverable, freeze_deliverable
from r2s2r.code_policy.real_worker import RealRobotWorker
from r2s2r.policies.code_policy.classical import (
    ContainerDetection,
    DualArmOverlapScheduler,
    ItemDetection,
    MuJoCoArmKinematics,
    Obb2D,
    TablePlane,
    build_topdown_grasp_rotation,
    compute_behind_bin_approach,
    find_emptiest_bin_slot_xy,
    fit_obb_2d,
    fit_tilted_table_plane,
    resample_from_measured,
    rgb_to_lab,
    select_collision_free_grasp_yaw,
    smooth_resample_trajectory,
)
from r2s2r.policies.code_policy.interfaces import (
    Action,
    CameraFrame,
    LazyCameraMap,
    Observation,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEMO_DIR = REPO_ROOT / "tests" / "fixtures" / "code_policy_dual_arm"

pytestmark = pytest.mark.mujoco


def test_stl_auditor_catches_inverted_normals(tmp_path: Path) -> None:
    good_stl = DEMO_DIR / "assets" / "meshes" / "bar_flat_vis.stl"
    assert good_stl.is_file()
    res_good = audit_stl_file(good_stl, is_hollow=False)
    assert res_good.passed
    assert res_good.signed_vol_cm3 > 0
    assert res_good.outward_frac >= 0.99

    # Invert triangle winding in a copy and verify the auditor fails loudly
    raw = bytearray(good_stl.read_bytes())
    import struct

    n_tris = struct.unpack("<I", raw[80:84])[0]
    for i in range(n_tris):
        off = 84 + i * 50
        v1 = bytes(raw[off + 24 : off + 36])
        v2 = bytes(raw[off + 36 : off + 48])
        raw[off + 24 : off + 36] = v2
        raw[off + 36 : off + 48] = v1
    bad_stl = tmp_path / "inverted_vis.stl"
    bad_stl.write_bytes(bytes(raw))
    res_bad = audit_stl_file(bad_stl, is_hollow=False)
    assert not res_bad.passed
    assert "negative_or_zero_signed_volume" in res_bad.reasons


def test_contract_validation_blocks_dev_sealed_overlap(tmp_path: Path) -> None:
    task_copy = tmp_path / "task"
    shutil.copytree(
        DEMO_DIR, task_copy, ignore=shutil.ignore_patterns("runs", "deliverables", "__pycache__")
    )
    contract_file = task_copy / "task_contract.yaml"
    txt = contract_file.read_text(encoding="utf-8").replace("9101", "101")
    contract_file.write_text(txt, encoding="utf-8")
    _, report = validate_contract(task_copy)
    assert not report.valid
    assert any("Anti-overfitting violation" in e for e in report.errors)
    # Also verify small-sample discrete gate advisory fires for 3-seed regimes at >=85%
    assert any("Small-sample discrete gate" in w for w in report.warnings)

    # Verify optional robot.startup_q_deg length validation
    txt_bad_start = (
        (DEMO_DIR / "task_contract.yaml")
        .read_text(encoding="utf-8")
        .replace("park_rest_q_deg:", "startup_q_deg: [0.0, 0.0]\n  park_rest_q_deg:")
    )
    contract_file.write_text(txt_bad_start, encoding="utf-8")
    _, report_bad = validate_contract(task_copy)
    assert not report_bad.valid
    assert any("startup_q_deg" in e for e in report_bad.errors)


def test_binding_detects_contract_tampering(tmp_path: Path) -> None:
    task_copy = tmp_path / "task"
    shutil.copytree(
        DEMO_DIR, task_copy, ignore=shutil.ignore_patterns("runs", "deliverables", "__pycache__")
    )
    contract, report = validate_contract(task_copy)
    assert report.valid
    write_binding(report, contract)
    verify_binding(task_copy)

    # Weakening acceptance threshold after binding MUST fail
    cf = task_copy / "task_contract.yaml"
    cf.write_text(
        cf.read_text(encoding="utf-8").replace(
            "min_episode_pass_rate: 0.90", "min_episode_pass_rate: 0.10"
        )
    )
    with pytest.raises(ValueError, match="binding integrity failure"):
        verify_binding(task_copy)


def test_ast_zero_privilege_auditor_catches_leak(tmp_path: Path) -> None:
    bad = tmp_path / "cheat_policy.py"
    bad.write_text(
        "from backend import DualArmPickBinDemoBackend\nx = obj.privileged_state\n",
        encoding="utf-8",
    )
    warns = audit_policy_source(bad)
    assert len(warns) >= 2


def test_classical_rgbd_building_blocks() -> None:
    # 1. CIELAB contrast separates colored flat bar from bare wood
    wood = np.full((10, 10, 3), [204, 184, 153], dtype=np.uint8)
    bar = np.full((10, 10, 3), [130, 55, 20], dtype=np.uint8)
    d_lab = np.linalg.norm(rgb_to_lab(bar).mean(axis=(0, 1)) - rgb_to_lab(wood).mean(axis=(0, 1)))
    assert d_lab > 25.0

    # 2. Tilted plane fit recovers exact tilt
    xs, ys = np.meshgrid(np.linspace(-0.3, 0.3, 20), np.linspace(-0.3, 0.3, 20))
    zs = 0.02 * xs - 0.015 * ys + 0.011
    pts = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])
    plane = fit_tilted_table_plane(pts, nominal_z=0.0)
    assert abs(plane.a - 0.02) < 1e-4
    assert abs(plane.c - 0.011) < 1e-4

    # 3. OBB fit & collision-free grasp yaw
    rect = np.array([[-0.06, -0.02], [0.06, -0.02], [0.06, 0.02], [-0.06, 0.02]])
    ctr, long_m, short_m, yaw = fit_obb_2d(rect)
    assert abs(long_m - 0.12) < 1e-3 and abs(short_m - 0.04) < 1e-3
    item = ItemDetection(ctr, long_m, short_m, 0.04, 0.04, yaw, "depth", 100)
    ob = Obb2D(np.array([0.0, 0.06]), np.array([0.05, 0.02]), 0.0)
    gyaw, _ = select_collision_free_grasp_yaw(item, [ob])
    assert np.isfinite(gyaw)

    # 4. Behind-container 45-degree approach trigger
    bin_det = ContainerDetection(np.array([0.0, 0.0]), 0.26, 0.18, 0.085, 0.0, 500)
    behind_item = ItemDetection(np.array([0.0, 0.18]), 0.12, 0.04, 0.04, 0.04, 0.0, "depth", 100)
    plan = compute_behind_bin_approach(np.array([0.0, -0.35]), behind_item, bin_det)
    assert plan.behind_container and plan.tilt_rad > 0.5

    # 5. Live 2D crowded-bin slot avoids standing obstacle
    occ_x, occ_y = np.meshgrid(np.linspace(-0.08, -0.03, 8), np.linspace(-0.03, 0.03, 8))
    occ_pts = np.column_stack([occ_x.ravel(), occ_y.ravel(), np.full(occ_x.size, 0.09)])
    slot = find_emptiest_bin_slot_xy(
        occ_pts,
        TablePlane(0.0, 0.0, 0.0),
        bin_det,
        item_long_m=0.06,
        item_short_m=0.05,
        item_height_m=0.09,
    )
    assert slot.local_xy[0] > 0.02  # pushed cleanly to empty +X half

    # 6. PCHIP+C2 S-curve respects v_max & resume ramp fixes gap
    traj = smooth_resample_trajectory(
        np.array([[0.0, 0.0], [0.5, -0.3], [0.8, 0.2]]), dt_s=0.02, v_max=0.28
    )
    max_vel = float(np.max(np.abs(np.diff(traj, axis=0)))) / 0.02
    assert max_vel <= 0.29
    ramped = resample_from_measured(np.array([-0.05, 0.0]), traj, dt_s=0.02, v_max=0.28)
    assert ramped.shape[0] > traj.shape[0]

    # 7. DualArmOverlapScheduler counts concurrent homing + active steps
    sched = DualArmOverlapScheduler(["left", "right"], {"left": np.zeros(2), "right": np.zeros(2)})
    sched.enqueue("left", np.zeros((5, 2)), 0.09, phase="homing")
    sched.enqueue("right", np.ones((5, 2)), 0.09, phase="active")
    for _ in range(5):
        sched.pop_step({"left": np.zeros(2), "right": np.zeros(2)}, {"left": 0.09, "right": 0.09})
    assert sched.overlap_steps == 5


def _import_roots(source: str) -> set[str]:
    """Collect absolute imports, including lazy imports and literal module lookups."""
    roots = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            roots.add(node.module.partition(".")[0])
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            arg = node.args[0]
            if (
                name in {"__import__", "import_module"}
                and isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and not arg.value.startswith(".")
            ):
                roots.add(arg.value.partition(".")[0])
    return roots


def test_import_roots_detects_optional_and_lazy_dependencies() -> None:
    source = """
import math, extra_package.api as client
from .local import helper
def load():
    from other_package import model
    return importlib.import_module("plugin.client"), __import__("service")
"""
    assert _import_roots(source) == {"math", "extra_package", "other_package", "plugin", "service"}


def test_init_points_to_the_repository_workflow(tmp_path: Path) -> None:
    target = tmp_path / "task"
    subprocess.run(
        [sys.executable, "-m", "r2s2r.cli", "code-policy", "init", str(target)],
        check=True,
    )
    guide = (target / "README.md").read_text(encoding="utf-8")
    for path in ("AGENTS.md", "skills/r2s2r-code-policy-forge/SKILL.md"):
        assert path in guide
        assert (REPO_ROOT / path).is_file()


def test_zero_llm_vendor_lockin_and_doctor_cli() -> None:
    # Keep the harness independent of provider SDKs. The camera transport supports two decoders.
    allowed = sys.stdlib_module_names | {"r2s2r", "numpy", "scipy", "yaml", "mujoco", "cv2", "PIL"}
    for package in ("code_policy", "policies/code_policy"):
        for py_file in (REPO_ROOT / "src" / "r2s2r" / package).rglob("*.py"):
            unexpected = _import_roots(py_file.read_text(encoding="utf-8")) - allowed
            assert not unexpected, f"Unexpected dependencies in {py_file}: {sorted(unexpected)}"

    res = subprocess.run(
        [sys.executable, "-m", "r2s2r.cli", "code-policy", "doctor"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[MISS]" not in res.stdout
    assert "14 know-how cards" in res.stdout
    assert "piper" in res.stdout


def test_100hz_bridge_upsampling_and_drop_stop() -> None:
    # Verify generic 100 Hz streaming bridge upsampling & drop-stop logic
    from r2s2r.code_policy.transports.http_100hz import (
        Local100HzStreamServer,
        RobotDriverHooks,
    )

    sent: list[list[float]] = []
    hooks = RobotDriverHooks(
        read_state=lambda: {"gripper_pos": {"right": 0.002}},  # simulates dropped item (< 0.006 m)
        send_joint_and_grip=lambda side, q, g: sent.append(q),
        emergency_stop=lambda: None,
        park_all=lambda: None,
    )
    srv = Local100HzStreamServer(hooks, stream_hz=2000.0, allow_command=True)
    res = srv.execute_chunk(
        {
            "side": "right",
            "q_traj": [[0.0, 0.0], [0.1, 0.1], [0.2, 0.2], [0.3, 0.3]],
            "grip_target_m": 0.012,
            "src_dt_s": 0.001,
            "stop_on_grip_drop_m": 0.006,
            "drop_confirm_steps": 3,
        }
    )
    assert res["ok"] and res["dropped"] is True and res["stopped_step"] == 2
    assert len(sent) == 3


def test_end_to_end_mujoco_demo_validate_eval_gate_freeze_deploy(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    task_copy = tmp_path / "demo_run"
    shutil.copytree(
        DEMO_DIR, task_copy, ignore=shutil.ignore_patterns("runs", "deliverables", "__pycache__")
    )

    # 1. Validate & bind
    contract, report = validate_contract(task_copy)
    assert report.valid, report.errors
    write_binding(report, contract)

    # 2. Dev eval
    dev_sc, _, dev_gate = evaluate_policy(
        task_copy, "policies/baseline_classical.py", split="dev", progress=False
    )
    assert dev_gate.passed, dev_gate.failures
    assert dev_sc["summary"]["safety_rate"] == 1.0
    # Verify LazyCameraMap on-demand rendering avoided per-step rendering across episodes
    for ep in dev_sc["records"]:
        renders_used = ep["metrics"]["renders_used"]
        assert 1 <= renders_used < max(40, ep["steps"] // 4), (
            f"Expected lazy rendering savings, got renders_used={renders_used} for steps={ep['steps']}"
        )

    # 3. Sealed gate
    sealed_sc, sealed_path, sealed_gate = evaluate_policy(
        task_copy, "policies/baseline_classical.py", split="sealed", progress=False
    )
    assert sealed_gate.passed, sealed_gate.failures

    # 4. Verify hash-linked campaign ledger
    ok, count, errs = verify_ledger(task_copy)
    assert ok and count == 2, errs

    # 5. Freeze immutable deliverable bundle
    bundle_dir, manifest = freeze_deliverable(
        task_copy, Path("policies/baseline_classical.py"), scorecard_path=sealed_path
    )
    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "deploy_real.py").is_file()
    assert (bundle_dir / "HANDOFF_REPORT.md").is_file()
    assert manifest["policy_sha256"] == sealed_sc["policy_sha256"]

    # 6. Run mandatory read-only `--check-only` commissioning check on the frozen bundle
    assert manifest["transport_sha256"] is not None
    worker = RealRobotWorker(bundle_dir)
    assert worker.run_check_only() == 0

    # 6b. Verify tampering with frozen hardware transport is blocked by SHA-256 check
    t_file = bundle_dir / manifest["hardware_transport"].split(":", 1)[0]
    orig_t = t_file.read_text(encoding="utf-8")
    t_file.write_text(orig_t + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="hardware transport SHA-256 mismatch"):
        RealRobotWorker(bundle_dir).run_check_only()
    t_file.write_text(orig_t, encoding="utf-8")

    # 7. Ledger tamper detection
    lp = ledger_path(task_copy)
    lines = lp.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["episode_pass_rate"] = 0.01
    lines[0] = json.dumps(tampered)
    lp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok_after, _, errs_after = verify_ledger(task_copy)
    assert not ok_after and len(errs_after) >= 1


def test_lazy_camera_map_on_demand_rendering() -> None:
    calls = {"front": 0, "wrist": 0}

    def _mk_frame(role: str) -> CameraFrame:
        calls[role] += 1
        return CameraFrame(
            name=role,
            rgb=np.zeros((8, 8, 3), dtype=np.uint8),
            depth_m=np.ones((8, 8), dtype=np.float32),
            K=np.eye(3, dtype=np.float64),
            T_world_optical=np.eye(4, dtype=np.float64),
        )

    cmap = LazyCameraMap({"front": lambda: _mk_frame("front"), "wrist": lambda: _mk_frame("wrist")})
    obs = Observation(
        step=0,
        sim_time_s=0.0,
        q_pos={"right": np.zeros(6)},
        q_vel={"right": np.zeros(6)},
        gripper_pos={"right": 0.05},
        cameras=cmap,
    )
    # Inspection & role listing must NOT trigger any camera render
    assert obs.camera_roles() == ("front", "wrist")
    assert "front" in obs.cameras and len(obs.cameras) == 2
    assert calls == {"front": 0, "wrist": 0}

    # Reading "front" renders once and caches; unread "wrist" stays at 0
    f1 = obs.cameras["front"]
    f2 = obs.get_camera("front")
    assert f1 is f2
    assert calls == {"front": 1, "wrist": 0}


def test_parallel_workers_seeds_filter_and_fail_fast(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    task_copy = tmp_path / "parallel_demo"
    shutil.copytree(
        DEMO_DIR, task_copy, ignore=shutil.ignore_patterns("runs", "deliverables", "__pycache__")
    )
    contract, report = validate_contract(task_copy)
    assert report.valid
    write_binding(report, contract)

    # 1. Targeted --seeds filter runs only requested seeds in deterministic order
    sc_sub, _, _ = evaluate_policy(
        task_copy,
        "policies/baseline_classical.py",
        split="dev",
        seeds_filter=[101, 201],
        progress=False,
    )
    assert [(e["regime"], e["seed"]) for e in sc_sub["records"]] == [
        ("nominal_bimanual", 101),
        ("flat_and_long_s2r", 201),
    ]

    # 2. Spawn-safe parallel workers=2 matches serial workers=1 identically in results & ordering
    sc_serial, _, gate_s = evaluate_policy(
        task_copy, "policies/baseline_classical.py", split="dev", workers=1, progress=False
    )
    sc_par, _, gate_p = evaluate_policy(
        task_copy, "policies/baseline_classical.py", split="dev", workers=2, progress=False
    )
    assert gate_s.passed and gate_p.passed
    assert sc_par["summary"]["episode_pass_rate"] == sc_serial["summary"]["episode_pass_rate"]
    assert sc_par["summary"]["safety_rate"] == sc_serial["summary"]["safety_rate"]
    assert [(e["regime"], e["seed"], e["success"]) for e in sc_par["records"]] == [
        (e["regime"], e["seed"], e["success"]) for e in sc_serial["records"]
    ]
    assert sc_par["summary"]["mean_episode_wall_s"] > 0.0
    assert sc_par["summary"]["total_wall_s"] > 0.0

    # 3. fail_fast stops immediately on first failing episode and reports top_failure_reasons
    noop_pol = task_copy / "policies" / "noop_fail.py"
    noop_pol.write_text(
        """
import numpy as np
from r2s2r.policies.code_policy.interfaces import Action, Observation, PolicyBase

class NoopPolicy(PolicyBase):
    def __init__(self, task_info):
        self.sides = list(task_info["robot"]["sides"])
    def reset(self, task_info):
        pass
    def act(self, obs: Observation) -> Action:
        return Action(
            joint_targets={s: obs.q_pos[s].copy() for s in self.sides},
            gripper_targets={s: 0.09 for s in self.sides},
            done=True,
        )

def build_policy(task_info):
    return NoopPolicy(task_info)
""".strip()
        + "\n",
        encoding="utf-8",
    )
    sc_ff, _, gate_ff = evaluate_policy(
        task_copy, noop_pol, split="dev", fail_fast=True, progress=False
    )
    assert not gate_ff.passed
    assert len(sc_ff["records"]) == 1
    assert len(sc_ff["summary"]["top_failure_reasons"]) >= 1

    # 4. episode_timeout_s watchdog aborts slow/hanging policy and records max_step_ms
    slow_pol = task_copy / "policies" / "slow_hang.py"
    slow_pol.write_text(
        """
import time
from r2s2r.policies.code_policy.interfaces import Action, Observation, PolicyBase

class SlowPolicy(PolicyBase):
    def __init__(self, task_info):
        self.sides = list(task_info["robot"]["sides"])
    def reset(self, task_info):
        pass
    def act(self, obs: Observation) -> Action:
        time.sleep(0.06)
        return Action(
            joint_targets={s: obs.q_pos[s].copy() for s in self.sides},
            gripper_targets={s: 0.09 for s in self.sides},
            hold=True,
        )

def build_policy(task_info):
    return SlowPolicy(task_info)
""".strip()
        + "\n",
        encoding="utf-8",
    )
    sc_to, _, gate_to = evaluate_policy(
        task_copy, slow_pol, split="dev", seeds_filter=[101], episode_timeout_s=0.14, progress=False
    )
    assert not gate_to.passed
    assert sc_to["summary"]["max_step_ms"] >= 50.0
    assert "episode_timeout" in sc_to["records"][0]["safety_violations"]
    assert sc_to["records"][0]["steps"] < 20


def test_mujoco_6dof_arm_kinematics_fk_ik_180_and_collision() -> None:
    mujoco = pytest.importorskip("mujoco")
    arm_xml = """
    <mujoco model="test_6dof_arm">
      <compiler angle="radian"/>
      <worldbody>
        <body name="obstacle_box" pos="0.35 0.0 0.35">
          <geom name="obs_geom" type="box" size="0.06 0.06 0.06" contype="1" conaffinity="1"/>
        </body>
        <body name="base" pos="0 0 0">
          <body name="link1" pos="0 0 0.12">
            <joint name="j1" type="hinge" axis="0 0 1" range="-2.6 2.6"/>
            <geom type="capsule" fromto="0 0 0 0 0 0.08" size="0.025" contype="1" conaffinity="1"/>
            <body name="link2" pos="0 0 0.08">
              <joint name="j2" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
              <geom type="capsule" fromto="0 0 0 0 0 0.28" size="0.025" contype="1" conaffinity="1"/>
              <body name="link3" pos="0 0 0.28">
                <joint name="j3" type="hinge" axis="0 1 0" range="-2.4 2.4"/>
                <geom type="capsule" fromto="0 0 0 0.26 0 0" size="0.022" contype="1" conaffinity="1"/>
                <body name="link4" pos="0.26 0 0">
                  <joint name="j4" type="hinge" axis="1 0 0" range="-2.6 2.6"/>
                  <geom type="capsule" fromto="0 0 0 0.06 0 0" size="0.02" contype="1" conaffinity="1"/>
                  <body name="link5" pos="0.06 0 0">
                    <joint name="j5" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
                    <geom type="capsule" fromto="0 0 0 0 0 -0.08" size="0.018" contype="1" conaffinity="1"/>
                    <body name="link6" pos="0 0 -0.08">
                      <joint name="j6" type="hinge" axis="0 0 1" range="-2.9 2.9"/>
                      <geom name="ee_geom" type="sphere" pos="0 0 -0.04" size="0.025" contype="1" conaffinity="1"/>
                      <site name="ee_site" pos="0 0 -0.06" quat="0 1 0 0"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(arm_xml)
    kin = MuJoCoArmKinematics(model, ["j1", "j2", "j3", "j4", "j5", "j6"], ee_site="ee_site")

    # 1. Exact FK -> DLS 6-DOF IK recovery from perturbed seed
    q_gt = np.array([0.25, 0.45, 0.65, -0.20, 0.40, 0.50], dtype=np.float64)
    p_tgt, rot_tgt = kin.fk(q_gt)
    q_seed = q_gt + np.array([-0.2, 0.15, -0.2, 0.15, -0.15, 0.25])
    ik_res = kin.solve_ik(p_tgt, rot_tgt, q_init=q_seed)
    assert ik_res.success
    assert ik_res.pos_err_m < 2.0e-3
    assert ik_res.rot_err_rad < 0.03
    assert np.all(ik_res.q >= kin.q_min - 1e-9) and np.all(ik_res.q <= kin.q_max + 1e-9)

    # 2. FK-verified 180-deg parallel-jaw branch selection with tilted approach
    rot_grasp = build_topdown_grasp_rotation(
        0.35, tilt_rad=0.35, approach_dir_xy=np.array([1.0, 0.0])
    )
    assert abs(np.linalg.det(rot_grasp) - 1.0) < 1e-6
    q_down = np.array([0.0, 0.4, 0.8, 0.0, 0.35, 0.0], dtype=np.float64)
    p_down, _ = kin.fk(q_down)
    res_180 = kin.solve_ik_180_branches(
        p_down,
        grasp_yaw_rad=0.4,
        tilt_rad=0.25,
        approach_dir_xy=np.array([1.0, 0.0]),
        q_init=q_down,
    )
    assert res_180.success and res_180.pos_err_m < 2.0e-3

    # 3. FK link cloud for zero-privilege robot body masking
    pts = kin.link_positions(q_gt)
    assert pts.shape == (7, 3) and np.all(np.isfinite(pts))

    # 4. Kinematic collision checker distinguishes clear vs colliding waypoints
    clear_res = kin.solve_ik(np.array([0.22, 0.25, 0.22]), q_init=q_gt)
    assert clear_res.success
    ok_clear, idx_clear = kin.check_trajectory_collision(
        np.vstack([clear_res.q]), obstacle_body_names=["obstacle_box"]
    )
    assert ok_clear and idx_clear == -1

    hit_res = kin.solve_ik(np.array([0.35, 0.0, 0.35]), q_init=q_gt)
    assert hit_res.success
    ok_hit, idx_hit = kin.check_trajectory_collision(
        np.vstack([clear_res.q, hit_res.q]), obstacle_body_names=["obstacle_box"]
    )
    assert not ok_hit and idx_hit == 1

    # 5. Stagnation early-exit on unreachable target avoids burning all 80 iterations
    unreach = kin.solve_ik(np.array([2.5, 0.0, 0.2]), rot_tgt, q_init=q_gt, max_iters=80)
    assert not unreach.success
    assert unreach.iters < 35, f"Expected early stagnation exit (<35 iters), got {unreach.iters}"


def test_intermediate_trial_export_guards_and_vel_scale(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    task_copy = tmp_path / "trial_demo"
    shutil.copytree(
        DEMO_DIR,
        task_copy,
        ignore=shutil.ignore_patterns("runs", "deliverables", "trials", "__pycache__"),
    )
    contract, report = validate_contract(task_copy)
    assert report.valid
    write_binding(report, contract)

    # Run ONLY dev (no sealed gate yet!)
    dev_sc, dev_sc_path, _ = evaluate_policy(
        task_copy, "policies/baseline_classical.py", split="dev", seeds_filter=[101], progress=False
    )
    assert dev_sc["summary"]["safety_rate"] == 1.0

    # 1. Production freeze MUST still be blocked (no sealed gate!)
    with pytest.raises(PermissionError, match="no passing sealed"):
        freeze_deliverable(task_copy, Path("policies/baseline_classical.py"))

    # 2. export-trial without explicit --allow-unsealed-trial opt-in MUST be blocked
    with pytest.raises(PermissionError, match="--allow-unsealed-trial"):
        export_trial_deliverable(
            task_copy, Path("policies/baseline_classical.py"), allow_unsealed_trial=False
        )

    # 3. export-trial with safety_rate < 1.0 MUST be blocked
    unsafe_sc = json.loads(dev_sc_path.read_text(encoding="utf-8"))
    unsafe_sc["summary"]["safety_rate"] = 0.5
    unsafe_sc_path = task_copy / "runs" / "scorecards" / "fake_unsafe_dev.json"
    unsafe_sc_path.write_text(json.dumps(unsafe_sc), encoding="utf-8")
    with pytest.raises(PermissionError, match="safety_rate"):
        export_trial_deliverable(
            task_copy,
            Path("policies/baseline_classical.py"),
            scorecard_path=unsafe_sc_path,
            allow_unsealed_trial=True,
        )

    # 4. export-trial with opt-in + 100% dev safety exports into trials/ (NEVER deliverables/)
    trial_dir, manifest = export_trial_deliverable(
        task_copy,
        Path("policies/baseline_classical.py"),
        scorecard_path=dev_sc_path,
        allow_unsealed_trial=True,
        vel_scale=0.65,
    )
    assert trial_dir.parent.name == "trials"
    assert not (task_copy / "deliverables").exists()
    assert manifest["bundle_tier"] == "intermediate_trial"
    assert manifest["sealed_gate_passed"] is False
    assert manifest["default_vel_scale"] == 0.65
    assert (trial_dir / "TRIAL_HANDOFF_REPORT.md").is_file()
    assert (trial_dir / "deploy_real.py").is_file()

    # 5. RealRobotWorker runs --check-only cleanly and enforces vel_scale clamping
    worker = RealRobotWorker(trial_dir)
    assert worker.run_check_only() == 0
    obs = Observation(
        step=0,
        sim_time_s=0.0,
        q_pos={"left": np.zeros(6), "right": np.zeros(6)},
        q_vel={"left": np.zeros(6), "right": np.zeros(6)},
        gripper_pos={"left": 0.05, "right": 0.05},
    )
    big_act = Action(joint_targets={"right": np.full(6, 1.0)}, gripper_targets={"right": 0.05})
    clamped_full = worker._clamp_action(obs, big_act, dt=0.04, vel_scale=1.0)
    clamped_half = worker._clamp_action(obs, big_act, dt=0.04, vel_scale=0.5)
    assert np.allclose(
        clamped_half.joint_targets["right"], 0.5 * clamped_full.joint_targets["right"]
    )
