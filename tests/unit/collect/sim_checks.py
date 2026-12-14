"""Checks that need the simulator. Run: tools/collect/isaac.sh tests/unit/collect/sim_checks.py [CHECK ...]

Each check prints one PASS or FAIL line; the exit code is non-zero on any FAIL. The tests without a
simulator are tests/unit/collect/test_*.py, run with pytest.
"""

import os
import sys
import traceback

from isaaclab.app import AppLauncher

app = AppLauncher(enable_cameras=True).app  # the camera checks in the second half render

import dummy_experts  # noqa: E402  (this folder is on sys.path when run as a script)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from r2s2r.collect.experts.context import CamerasUnavailable, EpisodeSpec, EpisodeTimeout  # noqa: E402
from r2s2r.collect.pipeline.cameras import expert_cameras  # noqa: E402
from r2s2r.collect.pipeline.physics import build_env, hold, reset_episode, rollout  # noqa: E402
from r2s2r.collect.pipeline.render import capture  # noqa: E402
from r2s2r.collect.pipeline.robot import load_robot_info  # noqa: E402
from r2s2r.collect.pipeline.sim_context import SimContext  # noqa: E402
from r2s2r.tasks.registry import get_task  # noqa: E402

ROBOT_ROOT = (
    "/World/envs/env_0/Workcell/Robot"  # the robot root; camera table paths are relative to it
)
VARIANT = {"sku": "Capture_RI_023", "visual_mode": "clean"}
SPEC = EpisodeSpec(episode_id="check", task="pick_place_basket_train", seed=1234, variant=VARIANT)


def check_scene(env):
    """8 joints per arm, finger contact sensors, the object and the basket are there."""
    for side in ("left", "right"):
        assert env.scene[f"{side}_arm"].num_joints == 8, env.scene[f"{side}_arm"].joint_names
        assert env.scene[f"{side}_fingers"].data.net_forces_w.torch.shape[1] == 2
    assert env.action_manager.total_action_dim == 14
    assert env.sim.stage.GetPrimAtPath("/World/envs/env_0/Basket").IsValid()
    return "8 joints per arm, 14-dimensional actions"


def check_timing(env):
    """A row is exactly `decimation` physics steps; within a row the target moves linearly in
    interp_hz stages to the row's target."""
    timing = env.cfg.timing()
    reset_episode(env, SPEC, "physics")
    term = env.action_manager.get_term("joints")
    start = term.processed_actions[0].clone() if term._has_goal else None
    action = torch.as_tensor(load_robot_info().home_qpos, dtype=torch.float32).unsqueeze(0)
    hold(env, action[0].numpy(), 0.1)
    start = term.processed_actions[0].clone()
    goal = action.clone()
    goal[0, 0] += 0.25
    goal[0, 6] = 0.03
    commands, original = [], term.apply_actions

    def spy():
        original()
        commands.append(term.command[0].clone())

    term.apply_actions = spy
    before = env._sim_step_counter
    env.step(goal)
    term.apply_actions = original
    steps = env._sim_step_counter - before
    assert steps == timing.decimation == len(commands), (steps, timing.decimation, len(commands))
    for index, command in enumerate(commands):
        expected = start + (goal[0] - start) * timing.fraction(index)
        assert torch.allclose(command, expected, atol=1e-6), (index, command, expected)
    assert torch.allclose(commands[-1], goal[0], atol=1e-6)
    return f"{steps} physics steps per row, {timing.interp_steps} interpolation stages"


def check_tracking(env):
    """Joints and grippers reach their targets; a gripper opening w is w/2 on the main finger joint."""
    reset_episode(env, SPEC, "physics")
    goal = load_robot_info().home_qpos.copy()
    goal[[0, 7]] = [0.3, -0.3]
    goal[[6, 13]] = [0.04, 0.06]
    hold(env, goal, 2.0)
    ctx = SimContext(env, SPEC)
    error = np.abs(ctx.obs().qpos - goal)
    assert error[[0, 7]].max() < 5e-3 and error[[6, 13]].max() < 1e-3, error
    left = env.scene["left_arm"]
    master = left.data.joint_pos.torch[0, left.joint_names.index("gripper_joint1")].item()
    assert abs(master - 0.02) < 1e-3, master
    return f"joint error {error[[0, 7]].max():.4f} rad, gripper error {error[[6, 13]].max() * 1000:.2f} mm"


def check_interface(env):
    """The number of recorded rows equals the calls of step; each row's timestamp is the row index
    times the control period."""
    trajectory, result = rollout(env, SPEC, dummy_experts.wave)
    settle_rows = round(env.cfg.settle_s * env.cfg.control_hz)
    assert (
        result["rows"] == 40 + settle_rows == len(trajectory["action"]) == len(trajectory["qpos"])
    )
    assert len(trajectory["replay_joint_pos"]) == result["rows"] + 1
    assert np.allclose(trajectory["time_s"], np.arange(result["rows"]) / env.cfg.control_hz)
    assert list(trajectory["phase"][:40]) == ["wave"] * 40 and trajectory["phase"][-1] == "settle"
    assert not result["success"] and result["failure"] is None
    return f"{result['rows']} rows = 40 action rows + {settle_rows} settling rows"


def check_reactive(env):
    """The same actions give identical records in the active form and through the reactive adapter."""
    active, _ = rollout(env, SPEC, dummy_experts.wave)
    wrapped, _ = rollout(env, SPEC, dummy_experts.wave_reactive)
    for key in ("action", "qpos", "qvel", "replay_joint_pos", "replay_object_pose"):
        assert np.array_equal(active[key], wrapped[key]), key
    return "qpos, qvel, actions and replay state identical in both forms"


def check_determinism(env):
    """The same spec twice: same layout and trajectory; another retry index gives another layout."""
    from dataclasses import replace

    first, result1 = rollout(env, SPEC, dummy_experts.wave)
    second, result2 = rollout(env, SPEC, dummy_experts.wave)
    assert result1["randomization"]["layout"] == result2["randomization"]["layout"]
    assert np.array_equal(first["qpos"], second["qpos"])
    assert np.allclose(first["replay_object_pose"], second["replay_object_pose"], atol=1e-6)
    _, retry = rollout(env, replace(SPEC, attempt=1), dummy_experts.wave)
    assert (
        retry["randomization"]["layout"][0]["xy_m"] != result1["randomization"]["layout"][0]["xy_m"]
    )
    layout = result1["randomization"]["layout"][0]
    return f"layout xy={np.round(layout['xy_m'], 3).tolist()} yaw={layout['yaw_deg']:.1f} deg, the same twice"


def check_timeout(env):
    """An expert that never finishes gets a timeout failure at the step limit."""
    previous = env.cfg.max_episode_s
    env.cfg.max_episode_s = 2.0
    try:
        _, result = rollout(env, SPEC, dummy_experts.never_stop)
        limit = round(2.0 * env.cfg.control_hz)
        assert result["failure"]["kind"] == "timeout" and result["rows"] == limit, result
        reset_episode(env, SPEC, "physics")
        ctx = SimContext(env, SPEC)
        for _ in range(limit):
            ctx.step(ctx.robot.home_qpos)
        try:
            ctx.step(ctx.robot.home_qpos)
        except EpisodeTimeout:
            pass
        else:
            raise AssertionError("ctx.step did not raise EpisodeTimeout past the limit")
    finally:
        env.cfg.max_episode_s = previous
    return f"EpisodeTimeout after row {limit}"


def check_failure(env):
    """An ExpertFailure is recorded as a failure with its reason; actions of the wrong size raise."""
    _, result = rollout(env, SPEC, dummy_experts.give_up)
    assert (
        result["failure"] == {"kind": "expert_failure", "reason": "fake expert: failing on purpose"}
        and not result["success"]
    )
    reset_episode(env, SPEC, "physics")
    ctx = SimContext(env, SPEC)
    for bad in (np.zeros(7), np.full(14, np.nan)):
        try:
            ctx.step(bad)
        except ValueError:
            continue
        raise AssertionError("a wrong action was not rejected")
    return "failure reason recorded; 7-dimensional and NaN actions rejected"


def check_images_need_cameras(env):
    """An expert reading images without cameras aborts the whole run with a hint, instead of failing
    this episode and retrying."""
    try:
        rollout(env, SPEC, dummy_experts.look)
    except CamerasUnavailable as error:
        assert "needs_cameras" in str(error), error
        return "raised CamerasUnavailable with the hint to declare needs_cameras on the expert"
    raise AssertionError("got images although the cameras are off")


def check_world_state(env):
    """Privileged state: the object rests on the table, object and basket are where the layout put
    them, and the TCP pose matches the kinematic model."""
    reset_episode(env, SPEC, "physics")
    hold(env, load_robot_info().home_qpos, 0.5)
    ctx = SimContext(env, SPEC)
    world = ctx.state()
    item, basket = world.objects["target"], world.containers["basket"]
    lowest = item.hull_world()[:, 2].min()
    assert abs(lowest - world.table_top_z_m) < 2e-3, (lowest, world.table_top_z_m)
    planned = env.dr_report["layout"][0]
    points = item.hull_world()[:, :2]
    assert np.allclose((points.min(0) + points.max(0)) / 2, planned["xy_m"], atol=5e-3), (
        "the object is not where the layout put it"
    )
    assert np.allclose(basket.pose[:2, 3], planned["basket_xyz_m"][:2], atol=2e-3), (
        "the basket is not where the layout put it"
    )
    from r2s2r.collect.experts.planning.kinematics import ArmKinematics

    for side in ("left", "right"):
        model = ArmKinematics(ctx.robot.arms[side])
        expected = model.tcp_pose(ctx.obs().qpos[ctx.robot.arm_slice(side)])
        assert np.allclose(expected, world.tcp_pose[side], atol=2e-3), (
            side,
            expected,
            world.tcp_pose[side],
        )
    return f"object bottom {abs(lowest - world.table_top_z_m) * 1000:.2f} mm from the table top; TCP matches the kinematic model"


def check_contact_randomization(env):
    """Friction is the asset's own value times one factor per body. For the object and the basket:
    every collision shape holds the same material; static and dynamic friction are the authored ones
    times the recorded factor; a second reset of the spec gives the same values and another seed
    other values; the authored values come back when the term is off."""
    from dataclasses import replace

    import warp as wp

    terms = {"contact": "target", "basket_contact": "basket"}

    def shapes(entity):
        view = env.scene[entity].root_view
        return wp.to_torch(view.get_material_properties())[0].reshape(-1, 3).cpu().numpy()

    def authored(term):
        return env.event_manager.get_term_cfg(term).func._authored[0].cpu().numpy()

    reset_episode(env, SPEC, "physics")
    first, notes = {}, []
    for term, entity in terms.items():
        params = env.event_manager.get_term_cfg(term).params
        drawn, now, own = env.dr_report[term][0], shapes(entity), authored(term)
        assert np.all(now == now[0]), f"{entity}: collision shapes differ: {np.unique(now, axis=0)}"
        low, high = params["friction_scale"]
        assert low <= drawn["friction_scale"] <= high, (term, drawn)
        low, high = params["restitution_range"]
        assert low <= drawn["restitution"] <= high, (term, drawn)
        assert np.allclose(now[:, :2], own[:, :2] * drawn["friction_scale"], rtol=1e-5), (term, now)
        assert np.allclose(now[:, 2], drawn["restitution"], atol=1e-6), (term, now[:, 2])
        record = env.dr_report["physics"][entity]
        assert "per_shape" not in record, record
        assert np.allclose(
            [record["static_friction"], record["dynamic_friction"], record["restitution"]], now[0]
        ), record
        first[entity] = now.copy()
        notes.append(
            f"{entity} {len(now)} shapes, static {own[0, 0]:.2f} x {drawn['friction_scale']:.3f}"
        )
    reset_episode(env, SPEC, "physics")
    for entity in terms.values():
        assert np.array_equal(shapes(entity), first[entity]), f"{entity}: not the same twice"
    reset_episode(env, replace(SPEC, seed=SPEC.seed + 1), "physics")
    for entity in terms.values():
        assert not np.allclose(shapes(entity), first[entity]), (
            f"{entity}: another seed, same values"
        )
    # With the two terms off for one episode, the assets' own values are written back.
    env.cfg.configure_episode(SPEC, "physics")
    env.cfg.dr.active_terms = tuple(t for t in env.cfg.dr.active_terms if t not in terms)
    env.dr_report = {}
    env.reset(seed=SPEC.seed)
    for term, entity in terms.items():
        assert np.array_equal(shapes(entity), authored(term)), f"{entity}: not restored"
        assert term not in env.dr_report, env.dr_report.keys()
    return "; ".join(notes) + "; same twice, restored when off"


def check_table_contact(env):
    """The table has the scene's contact material: bound to its collider, recorded with every
    episode, and in effect. PhysX averages the two materials of a contact, so the basket sliding
    on the table decelerates by g times the mean of the two dynamic frictions."""
    import omni.usd
    import warp as wp
    from pxr import UsdPhysics, UsdShade

    from r2s2r.simulators.isaac.assets.scenes.workcell_sh.scene_cfg import (
        TABLE_COLLIDER,
        TABLE_CONTACT,
    )

    reset_episode(env, SPEC, "physics")
    record = env.dr_report["table_contact"][0]
    assert record == {**TABLE_CONTACT, "source": "scene config"}, record
    table = (
        omni.usd.get_context()
        .get_stage()
        .GetPrimAtPath(ROBOT_ROOT.rsplit("/", 1)[0] + TABLE_COLLIDER)
    )
    bound, _ = UsdShade.MaterialBindingAPI(table).ComputeBoundMaterial("physics")
    assert bound and bound.GetPrim().HasAPI(UsdPhysics.MaterialAPI), "no physics material bound"
    api = UsdPhysics.MaterialAPI(bound.GetPrim())
    values = (
        api.GetStaticFrictionAttr().Get(),
        api.GetDynamicFrictionAttr().Get(),
        api.GetRestitutionAttr().Get(),
    )
    assert np.allclose(values, [TABLE_CONTACT[key] for key in TABLE_CONTACT], atol=1e-6), values

    hold(env, load_robot_info().home_qpos, 0.5)
    view = env.scene["basket"].root_view
    env_ids = wp.from_torch(torch.zeros(1, dtype=torch.int32), dtype=wp.int32)
    basket_xy = wp.to_torch(view.get_transforms())[0, :2]
    object_xy = wp.to_torch(env.scene["target"].root_view.get_transforms())[0, :2]
    kick = torch.zeros(1, 6)
    kick[0, :2] = 0.5 * (basket_xy - object_xy) / (basket_xy - object_xy).norm()  # away, 0.5 m/s
    view.set_velocities(wp.from_torch(kick, dtype=wp.float32), env_ids)
    speeds = []
    for _ in range(60):
        env.sim.step(render=False)
        speeds.append(float(wp.to_torch(view.get_velocities())[0, :2].norm()))
    drops = -np.diff(speeds)[np.asarray(speeds[1:]) > 0.05]  # per physics step, while it slides
    steps = (drops / env.cfg.sim.dt).tolist()
    assert len(steps) >= 8, f"the basket stopped after {len(steps)} steps"
    measured = float(np.mean(steps)) / 9.81
    basket = env.dr_report["physics"]["basket"]["dynamic_friction"]
    expected = (TABLE_CONTACT["dynamic_friction"] + basket) / 2
    assert abs(measured - expected) < 0.05 * expected, (measured, expected)
    return (
        f"table {values[0]:.2f} / {values[1]:.2f} from the scene config; basket slides with dynamic "
        f"friction {measured:.3f}, mean of table and basket {expected:.3f}"
    )


def check_container_dynamic(env):
    """The basket is a rigid body: mass and friction within the randomization range, at rest flat on
    the table after settling, slides under a push and stops."""
    from scipy.spatial.transform import Rotation

    from r2s2r.simulators.isaac.assets.registry import get_container
    from r2s2r.simulators.isaac.common.mdp import state

    home = load_robot_info().home_qpos
    reset_episode(env, SPEC, "physics")
    physics = env.dr_report["physics"]["basket"]
    nominal = get_container().mass_kg
    mass_scale = env.cfg.events.basket_mass.params[
        "mass_distribution_params"
    ]  # range from the task config
    friction_low, friction_high = env.cfg.events.basket_contact.params["friction_scale"]
    friction_scale = env.dr_report["basket_contact"][0]["friction_scale"]
    assert mass_scale[0] * nominal - 1e-6 <= physics["mass_kg"] <= mass_scale[1] * nominal + 1e-6, (
        physics
    )
    assert friction_low <= friction_scale <= friction_high, friction_scale
    assert 0 < physics["dynamic_friction"] <= physics["static_friction"] + 1e-6, physics
    planned = env.dr_report["layout"][0]
    hold(env, home, 0.5)
    basket = env.scene["basket"]
    table_z = SimContext(env, SPEC).state().table_top_z_m
    rest = state.object_pose(env, "basket")
    speed = float(basket.data.root_com_vel_w.torch[0, :3].norm())
    tilt = np.degrees(np.arccos(np.clip(rest[2, 2], -1, 1)))
    yaw = Rotation.from_matrix(rest[:3, :3]).as_euler("zyx", degrees=True)[0]
    assert speed < 1e-3, f"the basket still moves after settling: {speed} m/s"
    assert abs(rest[2, 3] - table_z) < 1e-3, f"basket floor {rest[2, 3] - table_z} m from the table"
    assert tilt < 0.2, f"basket tilted by {tilt} deg"
    assert (
        np.allclose(rest[:2, 3], planned["basket_xyz_m"][:2], atol=1e-3)
        and abs(yaw - planned["basket_yaw_deg"]) < 0.2
    )
    # A horizontal initial speed of 0.3 m/s: it should slide some way on the table, then friction stops it.
    kick = torch.zeros(1, 6, device=env.device)
    kick[0, 1] = 0.3
    basket.write_root_velocity_to_sim_index(root_velocity=kick)
    hold(env, home, 1.0)
    moved = state.object_pose(env, "basket")
    slide = float(np.linalg.norm(moved[:2, 3] - rest[:2, 3]))
    speed = float(basket.data.root_com_vel_w.torch[0, :3].norm())
    assert 0.003 < slide < 0.08, f"implausible slide of {slide} m"
    assert speed < 1e-3 and abs(moved[2, 3] - table_z) < 1e-3, (speed, moved[2, 3] - table_z)
    # After a reset with another spec it is at the new layout; the previous push leaves nothing behind.
    reset_episode(env, SPEC, "physics")
    again = state.object_pose(env, "basket")
    assert np.allclose(again[:2, 3], planned["basket_xyz_m"][:2], atol=1e-6), again[:2, 3]
    return (
        f"mass {physics['mass_kg']:.3f} kg, static friction {physics['static_friction']:.2f}; speed 0 after settling, "
        f"basket floor {abs(rest[2, 3] - table_z) * 1000:.2f} mm from the table; slid {slide * 1000:.0f} mm at 0.3 m/s and stopped"
    )


# -- the checks below use the rendering environment with cameras --

RENDER_SPEC = EpisodeSpec(
    episode_id="check_render",
    task="pick_place_basket_train",
    seed=1234,
    variant=dict(VARIANT, visual_mode="random"),
)


class _ScriptedRng:
    """Replace the random stream of the camera events: extrinsics take the given extreme values,
    intrinsics the middle of their range (no change)."""

    def __init__(self, translation_sign, rotation_sign):
        self.signs = [*translation_sign, *rotation_sign]
        self.calls = 0

    def uniform(self, low, high):
        index, self.calls = self.calls, self.calls + 1
        if index < 6:
            return self.signs[index] * high
        return (low + high) / 2


def _camera_rows(env):
    return {row["camera"]: row for row in env.dr_report["camera"]}


def _housing_world(env, name):
    from r2s2r.simulators.isaac.assets.robots.piper_dual.robot_cfg import CAMERA_RIGS
    from r2s2r.simulators.isaac.common.mdp.events.base import prim_pose

    path = CAMERA_RIGS[name]["move"][1]
    return prim_pose(env.sim.stage.GetPrimAtPath(f"{ROBOT_ROOT}/{path}"))


def _reset_without_camera_dr(env):
    """Reset in clean mode: cameras return to their calibration."""
    from dataclasses import replace

    reset_episode(env, replace(RENDER_SPEC, variant=dict(VARIANT, visual_mode="clean")), "render")
    return {
        name: np.asarray(row["world_transform_readback"]) for name, row in _camera_rows(env).items()
    }


def check_camera_clip_and_occlusion(env):
    """The near clipping plane of all three cameras is at least the configured value; no mesh blocks a
    lens; an unregistered housing would be reported."""
    from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp import camera as camera_events
    from r2s2r.simulators.isaac.assets.robots.piper_dual.robot_cfg import (
        CAMERA_NEAR_CLIP_M,
        CAMERA_RIGS,
    )

    _reset_without_camera_dr(env)
    import carb

    capture(env, 2)
    settings = carb.settings.get_settings()
    dlss = settings.get("/rtx/post/dlss/execMode")
    assert dlss == env.cfg.render_dlss_mode == 0, (
        dlss
    )  # after reset and render of the rendering environment, the DLSS mode is still the configured one
    assert settings.get("/rtx/rendermode") == env.cfg.render_mode
    if env.cfg.render_mode == "PathTracing":
        assert settings.get("/rtx/pathtracing/maxBounces") == env.cfg.render_max_bounces
        assert (
            settings.get("/rtx/pathtracing/maxSpecularAndTransmissionBounces")
            == env.cfg.render_max_bounces
        )
        assert settings.get("/rtx/pathtracing/spp") == env.cfg.render_pt_spp
        assert (
            settings.get("/rtx/pathtracing/optixDenoiser/enabled")
            is env.cfg.render_pt_optix_denoiser
        )
    root, near = "/World/envs/env_0/Workcell", CAMERA_NEAR_CLIP_M
    for name, row in _camera_rows(env).items():
        assert all(clip[0] >= near - 1e-9 for clip in row["clipping_range_m"].values()), row[
            "clipping_range_m"
        ]
        assert len(row["clipping_range_m"]) == 2, row[
            "clipping_range_m"
        ]  # the VGA and 1080 camera prims
        assert camera_events.find_occluders(env.sim.stage, root, name, near) == []
    # Checking with a 1 mm near plane must find the housing meshes: proof that the check sees what
    # blocks a lens.
    blockers = camera_events.find_occluders(env.sim.stage, root, "top", 0.001)
    assert any("GlobalD435" in path for path, _ in blockers), blockers
    for name, entry in CAMERA_RIGS.items():
        sensor = env.scene[f"camera_{name}"]
        assert sensor.cfg.prim_path.endswith(entry["frame"])
    # The near plane is in effect when rendering: move only the head camera prim back 6 mm (housing
    # stays) and the front glass sits at about 11 mm.
    # With the scene file's 10 mm near plane the image would be blocked; with 20 mm it is visible.
    from r2s2r.simulators.isaac.common.mdp.events.base import local_pose, set_prim_pose

    frame = env.sim.stage.GetPrimAtPath(f"{ROBOT_ROOT}/{CAMERA_RIGS['top']['frame']}")
    original, back = local_pose(frame), np.eye(4)
    back[2, 3] = 0.006
    set_prim_pose(frame, original @ back)
    deviation = float(capture(env, 8)["top"].std())
    set_prim_pose(frame, original)
    assert deviation > 3.0, deviation
    return (
        f"near plane >= {near * 1000:.0f} mm; {len(blockers)} housing meshes in front of the head lens at 1 mm; "
        f"image standard deviation {deviation:.0f} with the head camera moved back 6 mm"
    )


def check_camera_rig_equivalent(env):
    """With the same seed, the world pose of a VGA camera equals calibration @ delta of the algorithm
    before the change; the rendering camera pose follows."""
    dr, saved = env.cfg.dr, env.cfg.dr.camera_components
    dr.camera_components = ("extrinsics",)  # the extrinsics perturbation is off by default; on here
    try:
        return _camera_rig_equivalent(env)
    finally:
        dr.camera_components = saved


def _camera_rig_equivalent(env):
    from scipy.spatial.transform import Rotation

    from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp import camera as camera_events
    from r2s2r.simulators.isaac.common.mdp.events.base import rng_for

    base = _reset_without_camera_dr(env)
    reset_episode(env, RENDER_SPEC, "render")
    dr, worst = env.cfg.dr, 0.0
    for name, row in _camera_rows(env).items():
        rng = rng_for(env, "camera:" + name, 0)  # replay the same random stream as written before
        bound = camera_events.translation_bound(dr, name)
        delta = np.eye(4)
        delta[:3, 3] = [rng.uniform(-bound, bound) for _ in range(3)]
        angles = [rng.uniform(-dr.rotation_deg, dr.rotation_deg) for _ in range(3)]
        delta[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        assert np.allclose(delta[:3, 3], row["translation_local_m"], atol=1e-12)
        actual = np.asarray(row["world_transform_readback"])
        worst = max(worst, float(np.abs(actual - base[name] @ delta).max()))
        assert np.linalg.norm(actual[:3, 3] - base[name][:3, 3]) > 1e-4, name  # it did move
    assert worst < 1e-9, worst
    # Image comparison: the new way (moving the whole group) and the old way (moving only the camera
    # prim) must see the same image under the same delta.
    # Extrinsics only; the old way gets blocked by the housing when a camera moves back too far, so
    # only cameras moved back by less than 2 mm are compared.
    from r2s2r.simulators.isaac.assets.robots.piper_dual.robot_cfg import CAMERA_RIGS
    from r2s2r.simulators.isaac.common.mdp.events.base import local_pose, set_prim_pose

    def mean_diff(a, b):
        return float(np.abs(a.astype(float) - b.astype(float)).mean())

    saved = dr.camera_components
    try:
        dr.camera_components = ("extrinsics",)
        reset_episode(env, RENDER_SPEC, "render")
        rows, new_images = _camera_rows(env), capture(env, 8)
        env.cfg.configure_episode(RENDER_SPEC, "render")
        dr.active_terms = tuple(term for term in dr.active_terms if term != "camera")
        env.dr_report = {}
        env.reset(seed=RENDER_SPEC.seed)
        still_images = capture(env, 8)
        for name, row in rows.items():
            frame = env.sim.stage.GetPrimAtPath(f"{ROBOT_ROOT}/{CAMERA_RIGS[name]['frame']}")
            delta = np.eye(4)
            delta[:3, 3] = row["translation_local_m"]
            delta[:3, :3] = Rotation.from_euler(
                "xyz", row["rotation_local_deg"], degrees=True
            ).as_matrix()
            set_prim_pose(frame, local_pose(frame) @ delta)
        old_images = capture(env, 8)
    finally:
        dr.camera_components = saved
    compared = []
    for name, row in rows.items():
        if row["translation_local_m"][2] > 0.002:
            continue
        same, moved = (
            mean_diff(new_images[name], old_images[name]),
            mean_diff(new_images[name], still_images[name]),
        )
        assert same < 2.0 and moved > 2 * same, (name, same, moved)
        compared.append(f"{name} new vs old {same:.2f}, moved vs still {moved:.2f}")
    assert compared, (
        "with this seed all three cameras moved back more than 2 mm; nothing to compare"
    )
    _reset_without_camera_dr(env)
    return (
        f"largest difference of the camera world poses from calibration @ delta {worst:.1e} m; mean pixel differences: "
        + "; ".join(compared)
    )


def check_camera_rig_worst_case(env):
    """Force every camera back to the range limit with a +-1 deg rotation: images are not black and
    the housing stays fixed to the lens. Then widen the range to 16 mm to confirm the housing follows
    in rendering."""
    from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp import camera as camera_events

    base = _reset_without_camera_dr(env)
    base_housing = {name: _housing_world(env, name) for name in base}
    dr, original = env.cfg.dr, camera_events.rng_for
    saved, saved_components = (dr.head_translation_m, dr.wrist_translation_m), dr.camera_components
    results = []
    try:
        dr.camera_components = (
            "extrinsics",
        )  # the extrinsics perturbation is off by default; on here
        for label, bounds, rotation in (
            ("5 mm/3 mm, +1°", saved, 1),
            ("5 mm/3 mm, -1°", saved, -1),
            ("16 mm, +1°", (0.016, 0.016), 1),
        ):
            dr.head_translation_m, dr.wrist_translation_m = bounds
            camera_events.rng_for = lambda env_, term, index=0, r=rotation: _ScriptedRng(
                (0, 0, 1), (r, r, r)
            )
            reset_episode(env, RENDER_SPEC, "render")
            images = capture(env, 8)
            for name, row in _camera_rows(env).items():
                bound = bounds[0] if name == "top" else bounds[1]
                assert np.allclose(row["translation_local_m"], [0, 0, bound]), row[
                    "translation_local_m"
                ]
                camera_world, housing_world = (
                    np.asarray(row["world_transform_readback"]),
                    _housing_world(env, name),
                )
                assert np.allclose(
                    np.linalg.inv(camera_world) @ housing_world,
                    np.linalg.inv(base[name]) @ base_housing[name],
                    atol=1e-9,
                ), name
                assert (
                    np.linalg.norm(housing_world[:3, 3] - base_housing[name][:3, 3]) > 0.5 * bound
                ), name
                assert float(images[name].std()) > 3.0, (label, name, float(images[name].std()))
            results.append(
                f"{label}: "
                + "/".join(
                    f"{images[name].std():.0f}" for name in ("top", "left_wrist", "right_wrist")
                )
            )
    finally:
        camera_events.rng_for = original
        dr.head_translation_m, dr.wrist_translation_m = saved
        dr.camera_components = saved_components
    restored = _reset_without_camera_dr(env)
    assert all(
        np.allclose(restored[name], base[name], atol=1e-12) for name in base
    )  # back to calibration
    return "image standard deviation (head/left wrist/right wrist) " + "; ".join(results)


def check_camera_intrinsics(env):
    """The recorded intrinsics equal K of the calibration file; by default the cameras do not move;
    an explicitly requested intrinsics perturbation is not applied and is marked so in the record."""
    from r2s2r.simulators.isaac.assets.registry import get_robot

    calibration = get_robot().camera_rig()["cameras"]
    dr, saved, worst = env.cfg.dr, env.cfg.dr.camera_components, 0.0
    assert saved == (), saved  # by default neither intrinsics nor extrinsics are perturbed
    try:
        for components, expected_flag in ((saved, None), (("extrinsics", "intrinsics"), False)):
            dr.camera_components = components
            reset_episode(env, RENDER_SPEC, "render")
            for name, row in _camera_rows(env).items():
                expected = np.asarray(calibration[name]["profiles"]["vga"]["K"])
                worst = max(worst, float(np.abs(np.asarray(row["intrinsics_px"]) - expected).max()))
                assert row["intrinsics_applied"] is expected_flag, row["intrinsics_applied"]
                assert row["focal_scale"] == 1.0 and row["principal_point_delta_px"] == [0.0, 0.0]
                moved = bool(
                    np.any(row["translation_local_m"])
                    or np.abs(row["rotation_local_deg"]).max() > 1e-9
                )
                assert moved == ("extrinsics" in components), (
                    components,
                    row["translation_local_m"],
                )
    finally:
        dr.camera_components = saved
    assert worst < 0.05, worst
    _reset_without_camera_dr(env)
    return f"recorded K differs from the calibration by at most {worst:.3f} px; cameras at calibration by default; requested intrinsics perturbation not applied and marked"


def _object_mask(env, name, xyz):
    """The pixels an object at xyz covers in this camera: the difference to the image without the
    object, largest connected blob."""
    from scipy import ndimage

    def put(position):
        pose = torch.tensor(
            [[*position, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device
        )
        env.scene["target"].write_root_pose_to_sim_index(root_pose=pose)
        env.scene["target"].write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(1, 6, device=env.device)
        )
        env.sim.forward()

    put(xyz)
    with_object = capture(env, 8)[name].astype(float)
    put([xyz[0], xyz[1], xyz[2] - 5.0])
    without_object = capture(env, 8)[name].astype(float)
    # Multi-bounce PathTracing casts glossy bounce reflections and contact shadows onto the table
    # up to ~60 RGB levels outside the object silhouette; threshold at 65 to isolate the object.
    mask = ndimage.binary_closing(np.abs(with_object - without_object).max(2) > 65, iterations=3)
    labels, count = ndimage.label(mask)
    if not count:
        return None
    sizes = ndimage.sum(np.ones_like(labels), labels, range(1, count + 1))
    ys, xs = np.nonzero(labels == 1 + int(np.argmax(sizes)))
    return None if len(xs) < 300 else np.array([xs.min(), ys.min(), xs.max(), ys.max()], float)


def _projected_box(row, points):
    """Project world points to pixels with the recorded intrinsics and camera world pose; returns
    the bounding box. USD camera frame: x right, y up, looking along -z."""
    pose, k = np.asarray(row["world_transform_readback"]), np.asarray(row["intrinsics_px"])
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    depth = -local[:, 2]
    u, v = k[0, 2] + k[0, 0] * local[:, 0] / depth, k[1, 2] - k[1, 1] * local[:, 1] / depth
    return np.array([u.min(), v.min(), u.max(), v.max()])


def check_camera_projection(env):
    """The recorded intrinsics and poses agree with the images: projecting the object outline with
    them gives a bounding box within 4 pixels of the object in the image.

    Checked at calibration, with the default perturbation range and with a widened range (10 mm
    translation, 3 deg rotation).
    With the widened range, predicting from the calibration must clearly fail, which shows that the
    check tells whether the perturbation took effect.
    """
    from r2s2r.simulators.isaac.assets.registry import get_object, get_scene

    dr, hull, table_z = env.cfg.dr, get_object(VARIANT["sku"]).hull_m, get_scene().table_top_z_m
    default = {
        "head_translation_m": dr.head_translation_m,
        "wrist_translation_m": dr.wrist_translation_m,
        "rotation_deg": dr.rotation_deg,
    }
    large = {"head_translation_m": 0.01, "wrist_translation_m": 0.01, "rotation_deg": 3.0}
    base = None
    worst, worst_uncorrected, compared = {}, 0.0, set()
    saved_components = dr.camera_components
    try:
        dr.camera_components = (
            "extrinsics",
        )  # the extrinsics perturbation is off by default; on here
        for label, seed, active, bounds in (
            ("calibration", 1, False, default),
            ("default range", 1, True, default),
            ("default range", 2, True, default),
            ("widened range", 1, True, large),
            ("widened range", 2, True, large),
            ("widened range", 3, True, large),
        ):
            for key, value in bounds.items():
                setattr(dr, key, value)
            from dataclasses import replace

            env.cfg.configure_episode(
                replace(RENDER_SPEC, seed=seed, variant=dict(VARIANT, visual_mode="clean")),
                "render",
            )
            dr.active_terms = ("layout", "camera") if active else ("layout",)
            env.dr_report = {}
            env.reset(seed=seed)
            rows = _camera_rows(env)
            base = base or rows
            for name, row in rows.items():
                pose = np.asarray(
                    base[name]["world_transform_readback"]
                )  # object placed near the image centre by the calibrated pose
                origin, direction = pose[:3, 3], -pose[:3, 2]
                distance = (table_z - origin[2]) / direction[2]
                if not 0 < distance < 1.2:
                    continue
                hit = origin + distance * direction
                xyz = [
                    hit[0] - (hull[:, 0].min() + hull[:, 0].max()) / 2,
                    hit[1] - (hull[:, 1].min() + hull[:, 1].max()) / 2,
                    table_z + 0.001 - hull[:, 2].min(),
                ]
                seen = _object_mask(env, name, xyz)
                if seen is None or seen[0] < 3 or seen[1] < 3 or seen[2] > 636 or seen[3] > 476:
                    continue  # object outside the image or at its edge
                points = hull + np.asarray(xyz)
                error = float(np.abs(_projected_box(row, points) - seen).max())
                assert error <= 4.0, (label, seed, name, error)
                worst[label] = max(worst.get(label, 0.0), error)
                compared.add(name)
                if label == "widened range":
                    worst_uncorrected = max(
                        worst_uncorrected,
                        float(np.abs(_projected_box(base[name], points) - seen).max()),
                    )
    finally:
        for key, value in default.items():
            setattr(dr, key, value)
        dr.camera_components = saved_components
    assert "top" in compared and len(compared) >= 2, compared
    assert worst_uncorrected > 10.0, worst_uncorrected
    _reset_without_camera_dr(env)
    return (
        "largest bounding box error (pixels): "
        + ", ".join(f"{k} {v:.1f}" for k, v in worst.items())
        + f"; predicted from the calibration in the widened range: up to {worst_uncorrected:.0f}; compared {sorted(compared)}"
    )


def check_appearance_overrides(env):
    """Overriding the appearance ranges in a task takes effect: light factors and colour temperature,
    prop count and shape, and strong lighting factors follow the override; turning it off restores."""
    from dataclasses import replace

    dr = env.cfg.dr
    overrides = {
        "appearance_parts": ("light", "decor", "strong_light"),
        "lighting": "warm_left",
        "decor_count": 5,
        "light_gain_jitter": (1.0, 1.0),
        "light_temperature_jitter_k": 0,  # no jitter: brightness and colour temperature are the presets
        "decor_shapes": ("tin",),
        "decor_colors": ((0.9, 0.1, 0.1),),
        "strong_environment_scale": (1.0, 1.0),
        "strong_key_scale": (1.0, 1.0),
        "strong_bright_scale": (2.0, 2.0),
        "strong_dim_scale": (0.5, 0.5),
        "strong_warm_k": (3500, 3500),
        "strong_cool_k": (8000, 8000),
    }
    saved = {name: getattr(dr, name) for name in overrides}
    try:
        env.cfg.configure_episode(
            replace(RENDER_SPEC, variant=dict(VARIANT, visual_mode="clean")), "render"
        )
        dr.active_terms = ("layout", "appearance")
        for name, value in overrides.items():
            setattr(dr, name, value)
        env.dr_report = {}
        env.reset(seed=RENDER_SPEC.seed)
        row = env.dr_report["appearance"][0]
        lamps = {
            fixture["prim"].rsplit("/", 1)[-1]: fixture for fixture in row["lights"]["fixtures"]
        }
        gains, kelvin = dr.light_presets["warm_left"]
        bright = row["strong_light"]["dominant_side"]
        dim = "Right" if bright == "Left" else "Left"
        side_gain = {"Left": gains[2], "Right": gains[3]}
        expected = dict(
            Environment=dr.light_environment_intensity * gains[0],
            Key=dr.light_key_intensity * gains[1],
            **{
                bright: dr.light_side_intensity * side_gain[bright] * 2.0,
                dim: dr.light_side_intensity * side_gain[dim] * 0.5,
            },
        )
        for name, intensity in expected.items():
            assert abs(lamps[name]["intensity"] / intensity - 1) < 1e-5, (
                name,
                lamps[name]["intensity"],
                intensity,
            )
        assert lamps["Key"]["temperature_K"] == kelvin[0], lamps["Key"]
        assert {lamps["Left"]["temperature_K"], lamps["Right"]["temperature_K"]} == {3500, 8000}, (
            lamps
        )
        decor = row["decor"]
        assert len(decor) == 5 and len({prop["actual_slot_m"] for prop in decor}) == 5, (
            decor
        )  # more than the old code's limit of 3
        assert all(
            prop["shape"] == "tin" and np.allclose(prop["rgb"], (0.9, 0.1, 0.1), atol=1e-6)
            for prop in decor
        )
        assert not any(prop["collision"] or prop["rigid_body"] for prop in decor)
        deviation = float(capture(env, 8)["top"].std())
        assert deviation > 3.0, deviation
    finally:
        for name, value in saved.items():
            setattr(dr, name, value)
    _reset_without_camera_dr(env)
    assert env.dr_report["appearance"][0]["parts"] == []
    assert not env.sim.stage.GetPrimAtPath(
        "/World/envs/env_0/Workcell/DomainRandomization"
    ).IsValid()
    return f"lights at the overridden presets (bright side {bright} x2, dark side x0.5), 5 red round cans in one slot each; prims created are deleted when off"


def check_expert_images(env):
    """Cameras in the physics stage: the expert gets three RGB and depth images on demand; images
    follow the current state without lag;
    depth units and meaning match known geometry; reading images does not change the trajectory."""
    from functools import partial

    from r2s2r.simulators.isaac.assets.registry import get_scene

    assert env.render_enabled is False, "the physics stage must not render every control period"
    plain, _ = rollout(env, SPEC, dummy_experts.wave)
    seen = []
    looked, result = rollout(env, SPEC, partial(dummy_experts.look, seen=seen))
    assert result["image_steps"] == [0, 10, 20, 30], result["image_steps"]
    assert len(seen) == 4
    for images in seen:
        assert set(images) == {"top", "left_wrist", "right_wrist"}, sorted(images)
        for name, image in images.items():
            assert image.rgb.shape == (480, 640, 3) and image.rgb.dtype == np.uint8, (
                name,
                image.rgb.shape,
            )
            assert image.rgb.std() > 10, f"{name} image is almost flat"
            assert image.depth_m.shape == (480, 640) and image.depth_m.dtype == np.float32, (
                name,
                image.depth_m.shape,
            )
            assert np.isfinite(image.depth_m).mean() > 0.9 and image.depth_m.min() > 0.015, name
    assert all(row["parts"] == [] for row in result["randomization"]["appearance"]), (
        "physics-stage images must have the calibrated look"
    )

    def difference(a, b, name):
        return float(np.abs(a[name].rgb.astype(float) - b[name].rgb.astype(float)).mean())

    def depth_difference(a, b, name):
        both = np.isfinite(a[name].depth_m) & np.isfinite(b[name].depth_m)
        return float(np.abs(a[name].depth_m[both] - b[name].depth_m[both]).mean())

    # Images follow the state: the left wrist image changes far more when the left arm swings 0.3 rad
    # than between two reads of the same state (render noise).
    read = expert_cameras(env)
    moved, still = (
        difference(seen[0], seen[1], "left_wrist"),
        difference(read(), read(), "left_wrist"),
    )
    assert moved > 5.0 and moved > 5 * still, (moved, still)
    for key in ("action", "qpos", "qvel", "replay_joint_pos"):
        assert np.array_equal(plain[key], looked[key]), key
    assert np.allclose(plain["replay_object_pose"], looked["replay_object_pose"], atol=1e-6)

    # No lag: two reads mid-motion without a step differ only by render noise; after one more row
    # they clearly differ.
    # If the first read showed the previous row, the first two would differ as much as one row does.
    # Checked for RGB and depth.
    frames = {}

    def moving(ctx):
        actions = dummy_experts.wave_actions(ctx)
        for action in actions[:20]:
            ctx.step(action, "wave")
        frames["first"], frames["again"] = ctx.images(), ctx.images()
        ctx.step(actions[20], "wave")
        frames["next"], frames["world"] = ctx.images(), ctx.state()

    rollout(env, SPEC, moving)
    repeat = difference(frames["first"], frames["again"], "left_wrist")
    one_row = difference(frames["again"], frames["next"], "left_wrist")
    assert one_row > 3 * repeat, (one_row, repeat)
    depth_repeat = depth_difference(frames["first"], frames["again"], "left_wrist")
    depth_one_row = depth_difference(frames["again"], frames["next"], "left_wrist")
    assert depth_repeat < 1e-4 and depth_one_row > 1e-3, (depth_repeat, depth_one_row)

    # Depth units and meaning: back-project the depth with the head camera's calibrated intrinsics
    # and pose into world points and compare with the known table height and object position.
    from r2s2r.tasks.pick_place_basket.mdp.layout import head_camera

    scene, calibration = (
        get_scene(),
        head_camera(),
    )  # head camera calibration, extrinsics in the scene frame
    k, pose = (
        np.asarray(calibration["profiles"]["vga"]["K"], float),
        np.asarray(calibration["T_world_optical"], float),
    )
    depth = frames["next"]["top"].depth_m.astype(float)
    v, u = np.mgrid[0:480, 0:640] + 0.5  # pixel centres at half pixels
    in_camera = np.stack(
        [(u - k[0, 2]) / k[0, 0] * depth, (v - k[1, 2]) / k[1, 1] * depth, depth], axis=-1
    )
    points = in_camera @ pose[:3, :3].T + pose[:3, 3]
    z = points[..., 2][np.isfinite(depth)]
    on_table = np.abs(z - scene.table_top_z_m) < 0.003
    table_error = float(np.median(z[on_table]) - scene.table_top_z_m)
    assert on_table.mean() > 0.5 and abs(table_error) < 0.001, (float(on_table.mean()), table_error)
    hull = frames["world"].objects["target"].hull_world()
    spot = np.r_[
        (hull.min(0)[:2] + hull.max(0)[:2]) / 2, hull[:, 2].max()
    ]  # centre of the object top
    spot_camera = np.linalg.inv(pose) @ np.r_[spot, 1.0]
    column = int(k[0, 0] * spot_camera[0] / spot_camera[2] + k[0, 2])
    row = int(k[1, 1] * spot_camera[1] / spot_camera[2] + k[1, 2])
    spot_error = float(np.linalg.norm(points[row, column] - spot))
    assert spot_error < 0.003, spot_error
    return (
        f"all 4 reads are three 640x480 RGB and depth images; mean left wrist difference (0 to 255): arm swung {moved:.1f}, same state twice {still:.2f}; "
        f"twice mid-motion {repeat:.2f}, after one row {one_row:.1f}; mean left wrist depth difference: twice {depth_repeat * 1000:.3f} mm, "
        f"after one row {depth_one_row * 1000:.1f} mm; table from head depth back-projection {table_error * 1000:+.2f} mm off the true height, "
        f"object top centre point off by {spot_error * 1000:.1f} mm; trajectories with and without reading images are equal"
    )


CHECKS = [
    check_scene,
    check_timing,
    check_tracking,
    check_interface,
    check_reactive,
    check_determinism,
    check_timeout,
    check_failure,
    check_images_need_cameras,
    check_world_state,
    check_contact_randomization,
    check_table_contact,
    check_container_dynamic,
]
EXPERT_CAMERA_CHECKS = [check_expert_images]  # physics stage, cameras on
RENDER_CHECKS = [
    check_camera_clip_and_occlusion,
    check_camera_rig_equivalent,
    check_camera_rig_worst_case,
    check_camera_intrinsics,
    check_camera_projection,
    check_appearance_overrides,
]


def main():
    wanted = set(sys.argv[1:])
    failed = 0
    try:
        for stage, cameras, checks in (
            ("physics", False, CHECKS),
            ("physics", True, EXPERT_CAMERA_CHECKS),
            ("render", True, RENDER_CHECKS),
        ):
            checks = [check for check in checks if not wanted or check.__name__ in wanted]
            if not checks:
                continue
            env = build_env(get_task("pick_place_basket_train"), VARIANT, stage, cameras=cameras)
            for check in checks:
                try:
                    print(f"PASS {check.__name__}: {check(env)}", flush=True)
                except Exception:
                    failed += 1
                    print(f"FAIL {check.__name__}:\n{traceback.format_exc()}", flush=True)
            env.close()
    except Exception:
        failed += 1
        print(f"FAIL building or closing the environment:\n{traceback.format_exc()}", flush=True)
    finally:
        print(f"SUMMARY {'some checks failed' if failed else 'all passed'}", flush=True)
        sys.stdout.flush()
        os._exit(
            1 if failed else 0
        )  # a normally closed simulation app always exits 0, so exit with the result


if __name__ == "__main__":
    main()
