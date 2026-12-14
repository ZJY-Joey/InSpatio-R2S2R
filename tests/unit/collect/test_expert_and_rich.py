"""Offline tests of the collision, trajectory and kinematics planners and of the task
pick_place_basket_train with its strong domain randomization. They import Isaac Lab task configs
and pinocchio and are skipped where Isaac Lab is not installed. Where it is installed, a missing
pinocchio is an error, not a skip."""

from __future__ import annotations

import pytest

pytest.importorskip("isaaclab")

import numpy as np
from scipy.spatial.transform import Rotation

from r2s2r.collect.experts.context import (
    ContainerState,
    EpisodeSpec,
    ObjectState,
    load_entry,
    wants_cameras,
)
from r2s2r.collect.experts.planning.collision import (
    BACKDROP_Y_M,
    LEFT_WALL_X_M,
    BasketCollider,
    WorkcellCollisionChecker,
    ee_clears_item,
)
from r2s2r.collect.experts.planning.kinematics import ArmKinematics, make_pose
from r2s2r.collect.experts.planning.trajectory import (
    blend_two_segments,
    sample_joint_segment,
    smooth_joint_trajectory,
    time_parameterize_polyline,
)
from r2s2r.collect.pipeline.plan import make_specs, parse_only
from r2s2r.collect.pipeline.robot import load_robot_info
from r2s2r.simulators.isaac.assets.registry import get_container, get_object, get_scene
from r2s2r.tasks.pick_place_basket.expert import MAX_TCP_X_UP, plan_pick_place
from r2s2r.tasks.registry import get_task

pytestmark = pytest.mark.isaac


def test_rich_task_registered_and_headless_expert():
    cfg = get_task("pick_place_basket_train")()
    assert len(cfg.variation["sku"]) == 22 and "Capture_RI_027" in cfg.variation["sku"]
    assert cfg.expert == "r2s2r.tasks.pick_place_basket.expert:run"
    fn = load_entry(cfg.expert)
    assert wants_cameras(fn) is False
    specs, digest = make_specs(get_task("pick_place_basket_train"), 12, seed=42)
    assert len(specs) == 12
    assert len(digest) == 16
    assert all(
        set(s.variant) == {"sku", "visual_mode"} for s in specs
    )  # layout and rest face are not in the variant


def test_smooth_joint_trajectory_respects_velocity_limits():
    q0 = np.array([0.0, 0.5, -0.5, 0.0, 0.4, 0.0])
    q1 = np.array([0.6, 1.3, -1.1, 0.5, 0.9, -0.4])
    q2 = np.array([-0.3, 1.1, -0.9, -0.2, 0.6, 0.5])
    dt = 0.05
    max_vel = 1.6
    traj = smooth_joint_trajectory(
        np.vstack([q0, q1, q2]), dt, max_vel_rad_s=max_vel, max_acc_rad_s2=4.5
    )
    assert traj.shape[1] == 6
    full = np.vstack([q0, traj])
    peak_vel = float(np.max(np.abs(np.diff(full, axis=0)))) / dt
    assert peak_vel <= max_vel * 1.05
    assert np.allclose(traj[-1], q2, atol=1e-6)


def test_blended_continuous_segments_no_waypoint_stop():
    q0 = np.array([0.0, 0.4, -0.4, 0.0, 0.3, 0.0])
    q1 = np.array([0.7, 1.2, -1.0, 0.2, 0.7, -0.2])
    q2 = np.array([0.7, 1.5, -1.3, 0.2, 0.9, -0.2])
    dt = 0.05
    seg_a = sample_joint_segment(np.vstack([q0, q1]), max_vel=1.6, max_acc=4.5, phase="pregrasp")
    seg_b = sample_joint_segment(np.vstack([q1, q2]), max_vel=0.6, max_acc=3.5, phase="approach")
    q_all, v_all, a_all, ph_all, (b0, b1) = blend_two_segments(
        seg_a,
        seg_b,
        blend_frac_a=0.25,
        blend_frac_b=0.30,
        max_blend_rad_a=0.25,
        max_blend_rad_b=0.14,
    )
    assert b1 > b0
    traj, phases = time_parameterize_polyline(q_all, v_all, a_all, ph_all, dt)
    assert len(traj) == len(phases) and len(traj) >= 4
    assert np.allclose(traj[-1], q2, atol=1e-6)
    # The phase order stays pregrasp -> approach
    compressed = [p for i, p in enumerate(phases) if i == 0 or p != phases[i - 1]]
    assert compressed == ["pregrasp", "approach"]
    full = np.vstack([q0, traj])
    step_v = np.max(np.abs(np.diff(full, axis=0)), axis=1) / dt
    assert step_v.max() <= 1.6 * 1.08
    assert np.max(np.abs(np.diff(full, axis=0))) < 0.12
    # Speed stays non-zero and continuous across the junction (no stop and restart)
    boundary_i = phases.index("approach")
    assert step_v[boundary_i] > 0.25, (
        f"expected continuous pass-through speed, got {step_v[boundary_i]:.3f}"
    )


def test_tall_round_bottle_smooth_rollout_on_fake_context():
    from types import SimpleNamespace

    from r2s2r.tasks.pick_place_basket.expert import run as run_expert
    from r2s2r.tasks.pick_place_basket.tall_round import is_tall_round

    from .fake_context import FakeContext

    # A convex hull of a standing bottle, 180 mm tall and 60 mm across (is_tall_round holds)
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    r, h = 0.030, 0.180
    ring_lo = np.column_stack([r * np.cos(angles), r * np.sin(angles), np.zeros_like(angles)])
    ring_hi = np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full_like(angles, h)])
    hull = np.vstack([ring_lo, ring_hi])
    bounds = np.array([[-r, -r, 0.0], [r, r, h]], dtype=np.float64)
    assert is_tall_round(bounds, np.eye(4))

    scene = get_scene()
    item_pose = make_pose([-0.24, -0.02, scene.table_top_z_m], np.eye(3))
    basket_pose = make_pose([0.08, -0.15, scene.table_top_z_m], np.eye(3))
    spec = EpisodeSpec(
        "fake_bottle",
        "pick_place_basket_train",
        1,
        {"sku": "Capture_RI_008", "arm": "left", "visual_mode": "clean"},
    )
    ctx = FakeContext(spec, item_pose, basket_pose)
    ctx._item_asset = SimpleNamespace(
        name="Synthetic_Bottle",
        label_zh="\u996e\u6599\u74f6",
        label_en="drink bottle",
        bounds_m=bounds,
        hull_m=hull,
        mass_kg=0.35,
    )
    ctx._width = 2.0 * r

    run_expert(ctx)
    assert ctx.success().success
    phases = [p for i, p in enumerate(ctx.phases) if i == 0 or p != ctx.phases[i - 1]]
    assert phases == [
        "pregrasp",
        "approach",
        "close",
        "lift",
        "lift_hold",
        "transfer",
        "lower",
        "release",
        "retreat",
        "home",
    ]
    actions = np.asarray(ctx.actions, dtype=np.float64)
    dq = np.max(np.abs(np.diff(actions[:, ctx.robot.arm_slice("left")], axis=0)), axis=1)
    assert float(dq.max()) < 0.12
    # The tall round bottle is approached frontally and deeply past its centre (>= 16 mm),
    # with gripper strictly full-open (100 mm) throughout pregrasp and approach, zero wrist
    # roll, body height <= 0.55h, and true cylindrical clearance for palm and camera.
    from r2s2r.collect.experts.planning.collision import palm_clears_item
    from r2s2r.collect.experts.planning.gripper_geometry import build_radial_profile

    idx_close = ctx.phases.index("close")
    grip_col = ctx.robot.gripper_index("left")
    assert np.allclose(actions[:idx_close, grip_col], ctx.robot.gripper_max_opening_m, atol=1e-6)
    assert actions[idx_close, grip_col] == 0.0
    q_close = actions[idx_close, ctx.robot.arm_slice("left")]
    kin_l = ArmKinematics(ctx.robot.arms["left"])
    tcp_close = kin_l.tcp_pose(q_close)
    app_xy = tcp_close[:2, 2]
    app_xy = app_xy / np.linalg.norm(app_xy)
    rad_xy = item_pose[:2, 3] - kin_l.base[:2, 3]
    rad_xy = rad_xy / np.linalg.norm(rad_xy)
    assert float(np.dot(app_xy, rad_xy)) >= 0.90, "expected frontal radial approach on bottle"
    assert abs(float(tcp_close[2, 1])) < 0.05, "expected level jaws without side roll on bottle"
    tip_past_center = float(np.dot(tcp_close[:2, 3] - item_pose[:2, 3], app_xy))
    assert tip_past_center >= 0.016, (
        f"expected deeper bottle grasp >=16mm past center, got {tip_past_center * 1000:.1f}mm"
    )
    grasp_z_rel = float(tcp_close[2, 3] - item_pose[2, 3])
    assert 0.28 * h <= grasp_z_rel <= 0.55 * h + 1e-4, (
        f"grasp height {grasp_z_rel:.3f}m out of band"
    )
    assert palm_clears_item(
        tcp_close, item_pose, bounds, margin_m=0.004, radial_profile=build_radial_profile(hull)
    )
    # The wrist camera (-x side of the TCP) is above the gripper, never under it
    assert float(tcp_close[2, 0]) < 0.0
    # After release the bottle still stands upright in the basket
    assert float(ctx._item_pose[2, 2]) > 0.95
    # Motion stays continuous across the junction
    arm_v = dq / ctx.control_dt
    idx_app = ctx.phases.index("approach")
    idx_low = ctx.phases.index("lower")
    idx_home = ctx.phases.index("home")
    assert arm_v[idx_app - 1] > 0.15
    assert arm_v[idx_low - 1] > 0.15
    assert arm_v[idx_home - 1] > 0.25


def test_collision_checker_guards_walls_basket_and_inner_fingers():
    robot = load_robot_info()
    kin = {s: ArmKinematics(a) for s, a in robot.arms.items()}
    scene = get_scene()
    basket_asset = get_container()
    b_pose = make_pose([0.0, -0.14, scene.table_top_z_m], np.eye(3))
    basket = ContainerState(
        basket_asset.name,
        b_pose,
        basket_asset.inner_half_extent_m,
        basket_asset.rim_height_m,
        basket_asset.floor_top_m,
    )
    idle_q = {s: robot.home_qpos[robot.arm_slice(s)] for s in ("left", "right")}
    checker = WorkcellCollisionChecker(kin, scene.table_top_z_m, basket, idle_q)

    # 1. Outside the left partition must be blocked
    wall_tcp = make_pose(
        [LEFT_WALL_X_M + 0.002, -0.15, 0.15],
        Rotation.from_euler("x", 180, degrees=True).as_matrix(),
    )
    assert not checker.check_tcp_quick(wall_tcp, 0.08).ok

    # 2. Close to the backdrop must be blocked
    back_tcp = make_pose(
        [0.0, BACKDROP_Y_M - 0.002, 0.15], Rotation.from_euler("x", 180, degrees=True).as_matrix()
    )
    assert not checker.check_tcp_quick(back_tcp, 0.08).ok

    # 3. Hovering over the hollow centre of the basket is safe; pressing a wall is blocked
    bc = BasketCollider(basket)
    assert bc.check_points_against_walls(np.array([[0.0, -0.14, 0.05]]), wall_margin_m=0.004) > 0.0
    assert (
        bc.check_points_against_walls(np.array([[0.123, -0.14, 0.05]]), wall_margin_m=0.004) < 0.0
    )

    # 4. An inner finger pad inside the object bounding box must be caught by ee_clears_item
    item_pose = make_pose([0.0, 0.0, 0.0], np.eye(3))
    item_bounds = np.array([[-0.03, -0.025, 0.0], [0.03, 0.025, 0.10]])
    tcp_narrow = make_pose(
        [0.0, 0.0, 0.05], Rotation.from_euler("x", 180, degrees=True).as_matrix()
    )
    assert not ee_clears_item(tcp_narrow, 0.030, item_pose, item_bounds, margin_m=0.002)
    assert ee_clears_item(tcp_narrow, 0.080, item_pose, item_bounds, margin_m=0.002)


def test_rich_layout_and_offline_planner_smoke():
    cfg = get_task("pick_place_basket_train")()
    specs, _ = make_specs(
        get_task("pick_place_basket_train"),
        12,
        seed=9001,
        only=parse_only(["visual_mode=clean"], cfg.variation),
    )
    robot = load_robot_info()
    kin = {s: ArmKinematics(a) for s, a in robot.arms.items()}
    scene = get_scene()
    basket_asset = get_container()
    idle_q = {s: robot.home_qpos[robot.arm_slice(s)] for s in ("left", "right")}

    solved = 0
    for sp in specs:
        ia = get_object(sp.variant["sku"])
        item_pose, basket_pose, rec = cfg.sample_offline_layout(sp)
        assert -180.0 <= rec["station_yaw_deg"] <= 180.0  # yaw is recorded in the station frame
        assert -90.0 <= rec["basket_station_yaw_deg"] <= 90.0
        item = ObjectState(
            ia.name, ia.label_zh, ia.label_en, item_pose, ia.bounds_m, ia.hull_m, ia.mass_kg
        )
        basket = ContainerState(
            basket_asset.name,
            basket_pose,
            basket_asset.inner_half_extent_m,
            basket_asset.rim_height_m,
            basket_asset.floor_top_m,
        )
        coll = WorkcellCollisionChecker(kin, scene.table_top_z_m, basket, idle_q)
        for side in ("left", "right"):
            try:
                plan = plan_pick_place(
                    kin[side],
                    item,
                    basket,
                    collision=coll,
                    side=side,
                    table_top_z_m=scene.table_top_z_m,
                )
            except Exception:
                continue
            # No plan grasps with the wrist camera (-x side of the TCP) under the gripper
            assert float(plan.grasp[2, 0]) <= MAX_TCP_X_UP, (sp.variant["sku"], sp.seed, side)
            assert plan.pre_open_m == pytest.approx(robot.gripper_max_opening_m, abs=1e-6)
            solved += 1
            break
    assert solved >= 11, f"expected >= 11/12 solved in offline smoke, got {solved}/12"


def test_round_bottle_rotated_45deg_keeps_frontal_deep_grasp():
    """An upright bottle rotated 45 deg must still get a frontal, zero-roll, deep body grasp
    instead of being forced sideways by square-AABB corner false collisions."""
    robot = load_robot_info()
    kin = {s: ArmKinematics(a) for s, a in robot.arms.items()}
    scene = get_scene()
    basket_asset = get_container()
    ia = get_object("Capture_RI_008")
    rot45 = Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
    z_off = -float(ia.bounds_m[0, 2])
    item_pose = make_pose([-0.24, -0.02, scene.table_top_z_m + z_off], rot45)
    basket_pose = make_pose([0.08, -0.15, scene.table_top_z_m], np.eye(3))
    item = ObjectState(
        ia.name, ia.label_zh, ia.label_en, item_pose, ia.bounds_m, ia.hull_m, ia.mass_kg
    )
    basket = ContainerState(
        basket_asset.name,
        basket_pose,
        basket_asset.inner_half_extent_m,
        basket_asset.rim_height_m,
        basket_asset.floor_top_m,
    )
    idle_q = {s: robot.home_qpos[robot.arm_slice(s)] for s in ("left", "right")}
    coll = WorkcellCollisionChecker(kin, scene.table_top_z_m, basket, idle_q)
    plan = plan_pick_place(
        kin["left"], item, basket, collision=coll, side="left", table_top_z_m=scene.table_top_z_m
    )
    app_xy = plan.grasp[:2, 2]
    app_xy = app_xy / np.linalg.norm(app_xy)
    rad_xy = item_pose[:2, 3] - kin["left"].base[:2, 3]
    rad_xy = rad_xy / np.linalg.norm(rad_xy)
    assert float(np.dot(app_xy, rad_xy)) >= 0.95
    assert abs(float(plan.grasp[2, 1])) < 0.05
    assert plan.insert_m >= 0.016
    assert plan.pre_open_m == pytest.approx(robot.gripper_max_opening_m, abs=1e-6)
    h_rel = (float(plan.grasp[2, 3]) - float(item.hull_world()[:, 2].min())) / plan.item_height_m
    assert 0.28 <= h_rel <= 0.55 + 1e-4


def test_arm_selection_prefers_closer_arm_over_stretched_opposite_arm():
    """When the basket sits near the left arm and the object sits clearly on the right side,
    auto arm selection must compare both arms and choose the closer right arm."""
    from r2s2r.tasks.pick_place_basket.expert import run as run_expert

    from .fake_context import FakeContext

    scene = get_scene()
    ia = get_object("Capture_RI_008")
    z_off = -float(ia.bounds_m[0, 2])
    # Object clearly on the right side (+x), basket shifted slightly left (-x)
    item_pose = make_pose([0.24, -0.05, scene.table_top_z_m + z_off], np.eye(3))
    basket_pose = make_pose([-0.08, -0.14, scene.table_top_z_m], np.eye(3))
    spec = EpisodeSpec(
        "fake_arm_choice",
        "pick_place_basket_train",
        1,
        {"sku": "Capture_RI_008", "visual_mode": "clean"},
    )
    ctx = FakeContext(spec, item_pose, basket_pose)
    run_expert(ctx)
    assert ctx.success().success
    actions = np.asarray(ctx.actions, dtype=np.float64)
    left_move = float(np.ptp(actions[:, ctx.robot.arm_slice("left")], axis=0).max())
    right_move = float(np.ptp(actions[:, ctx.robot.arm_slice("right")], axis=0).max())
    assert right_move > 0.2 and left_move < 1e-6


def test_trajectory_auditor_does_not_flag_direct_close_as_pause():
    """Direct gripper=0 commands during close must not trigger PAUSE_VIOLATION.
    A genuine stall outside close still fails the pause gate."""
    from tools.collect.expert_eval.metrics import TrajectoryAuditor

    robot = load_robot_info()
    auditor = TrajectoryAuditor(robot)
    n_rows = 40
    qpos = np.tile(robot.home_qpos, (n_rows, 1)).astype(np.float64)
    action = qpos.copy()
    # Active right arm sweeps smoothly in pregrasp/approach (rows 0..19), holds arm still while
    # commanding gripper=0 directly in close (rows 20..29 = 0.50 s > 0.30 s), then lifts (30..39).
    for i in range(20):
        action[i, 7] += 0.02 * i
        qpos[i, 7] = action[i, 7]
    action[20:30, 7] = action[19, 7]
    qpos[20:30, 7] = qpos[19, 7]
    action[20:30, 13] = 0.0
    qpos[20:30, 13] = np.linspace(0.10, 0.06, 10)
    for k, i in enumerate(range(30, n_rows), start=1):
        action[i, 7] = action[19, 7] + 0.02 * k
        qpos[i, 7] = action[i, 7]
        action[i, 13] = 0.0
        qpos[i, 13] = 0.06

    phase = np.array(["approach"] * 20 + ["close"] * 10 + ["lift"] * 10)
    poses = np.zeros((n_rows + 1, 2, 7), dtype=np.float64)
    poses[:, :, 6] = 1.0  # identity quaternion (xyzw)
    result = {"success": True, "attempts": [{"attempt": 0, "success": True, "failure": None}]}
    npz = {
        "qpos": qpos,
        "action": action,
        "phase": phase,
        "finger_contact_n": np.zeros((n_rows, 4), dtype=np.float64),
        "replay_joint_pos": np.zeros((n_rows + 1, 16), dtype=np.float64),
        "replay_object_pose": poses,
    }
    res_ok = auditor.audit(npz, result, {"sku": "Capture_RI_008"}, ["target", "basket"])
    assert res_ok["no_obvious_pause"] is True

    # Same 10-row standstill during 'transfer' (not close, fingers static) must still be flagged
    phase_stall = np.array(["approach"] * 20 + ["transfer"] * 10 + ["lift"] * 10)
    qpos_stall = qpos.copy()
    qpos_stall[20:30, 13] = 0.06
    npz_stall = dict(npz, phase=phase_stall, qpos=qpos_stall)
    res_stall = auditor.audit(npz_stall, result, {"sku": "Capture_RI_008"}, ["target", "basket"])
    assert res_stall["no_obvious_pause"] is False
