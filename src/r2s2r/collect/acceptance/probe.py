"""Runtime acceptance probe of a mounted dual-arm delivery, through the collection pipeline.

Runs inside Isaac Sim's Python (``r2s2r.collect.acceptance.runtime`` starts it): builds the
task's environment the way ``r2s2r.collect.pipeline`` does, then per arm checks reset, measured
unloaded motion, gripper openings, live camera mounts and RGB, and target contact. The task
config class is passed in (D1); nothing here imports ``r2s2r.tasks`` or ``r2s2r.real2sim``.
Simulator modules are imported inside the functions, so the gates can be tested without Isaac.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

# The optical frame (x right, y down, z forward) to the USD camera frame (y up, looking along -z).
OPTICAL_TO_USD = np.diag([1.0, -1.0, -1.0, 1.0])
CAMERAS = ("top", "left_wrist", "right_wrist")
MAX_CONTACT_LAYOUTS = 8
CONTACT_OPENING_M = 0.095


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def _contact_pairs():
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    headers, _ = get_physx_simulation_interface().get_contact_report()
    return sorted(
        {
            tuple(
                sorted(
                    str(PhysicsSchemaTools.intToSdfPath(actor)) for actor in (h.actor0, h.actor1)
                )
            )
            for h in headers
        }
    )


def angle_deg(rot) -> float:
    """Rotation angle of a rotation matrix, in degrees."""
    s = np.linalg.norm([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    return math.degrees(math.atan2(s / 2.0, (np.trace(rot) - 1.0) / 2.0))


def _pose_change(first, second):
    delta = np.linalg.solve(first, second)
    return float(np.linalg.norm(delta[:3, 3])), angle_deg(delta[:3, :3])


def _world_pose(position, quaternion):
    from scipy.spatial.transform import Rotation

    pose = np.eye(4)
    pose[:3, 3] = position.torch[0].cpu().numpy()
    pose[:3, :3] = Rotation.from_quat(quaternion.torch[0].cpu().numpy()).as_matrix()
    if not np.isfinite(pose).all():
        raise ValueError("non-finite camera world pose")
    return pose


def _cached_optical_pose(sensor):
    # Observe Camera.data as the consumer exposes it, including an unavailable cache.
    try:
        data = sensor.data
        return _world_pose(data.pos_w, data.quat_w_ros), None
    except (AttributeError, LookupError, RuntimeError, TypeError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _camera_motion(before, after, before_rgb, after_rgb, *, fixed):
    live_m, live_deg = _pose_change(before["live_frame_pose"], after["live_frame_pose"])
    live_aligned = all(
        f["live_position_error_m"] < 0.004 and f["live_angle_error_deg"] < 1.0
        for f in (before, after)
    )
    motion_ok = live_m < 1e-5 and live_deg < 0.01 if fixed else live_deg > 2.0
    rgb_change = float(np.abs(before_rgb.astype(float) - after_rgb).mean())
    cache_m, cache_deg, diagnostic = None, None, "unavailable"
    if before["pose"] is not None and after["pose"] is not None:
        cache_m, cache_deg = _pose_change(before["pose"], after["pose"])
        if not fixed and live_deg > 2.0 and cache_m < 1e-5 and cache_deg < 0.01:
            diagnostic = "stale"
        elif all(
            f["position_error_m"] < 0.004 and f["angle_error_deg"] < 1.0 for f in (before, after)
        ):
            diagnostic = "aligned"
        else:
            diagnostic = "mismatch"
    return {
        "live_translation_m": live_m,
        "live_angle_deg": live_deg,
        "mean_rgb_change": rgb_change,
        "sampling_pass": bool(live_aligned and motion_ok and rgb_change > 0.05),
        "cache_diagnostic": diagnostic,
        # These two fields retain their meaning in older probe receipts.
        "translation_m": cache_m,
        "angle_deg": cache_deg,
    }


def wrist_link(model: dict) -> tuple[str, str]:
    """The calibrated link of a wrist camera and the key of its link-to-optical pose."""
    key = next(
        k for k in model if k.startswith("T_") and k.endswith("_optical") and k != "T_world_optical"
    )
    return key[2:-8], key


def _camera_frames(ctx, kinematics, folder, prefix):
    """Per camera: the live mount pose against the calibration (wrists through forward
    kinematics of the measured joints), the cached pose and the RGB frame."""
    import cv2

    from r2s2r.simulators.isaac.assets.registry import get_robot, get_scene

    images = ctx.images()
    rig = ctx.env.cfg.scene.workcell.spawn.usd_path
    mount = get_scene().mount()
    calibrated = get_robot().camera_rig()["cameras"]
    if set(images) != set(CAMERAS):
        raise ValueError(
            f"sampling camera streams differ: expected {sorted(CAMERAS)}, got {sorted(images)}"
        )
    result = {}
    for name in images:
        sensor = ctx.env.scene["camera_" + name]
        pose, cache_error = _cached_optical_pose(sensor)
        live = _world_pose(*sensor._view.get_world_poses()) @ OPTICAL_TO_USD
        model = calibrated[name]
        expected = np.asarray(mount.camera_in_scene(model)["T_world_optical"], float)
        for side in ctx.robot.arms:
            if name.startswith(side):
                link, key = wrist_link(model)
                angles = ctx.obs().qpos[ctx.robot.arm_slice(side)]
                link_pose = kinematics[side].link_pose(angles, link)  # base pose included
                expected = link_pose @ np.asarray(model[key], float)
        live_m, live_deg = _pose_change(expected, live)
        cache_m, cache_deg = _pose_change(expected, pose) if pose is not None else (None, None)
        rgb = images[name].rgb
        if rgb.shape != (sensor.cfg.height, sensor.cfg.width, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"{name}: unexpected RGB frame {rgb.shape} {rgb.dtype}")
        if not cv2.imwrite(str(folder / f"{prefix}-{name}.png"), rgb[:, :, ::-1]):
            raise OSError(f"{name}: cannot save {prefix} camera frame")
        result[name] = {
            "pose": pose.tolist() if pose is not None else None,
            "live_frame_pose": live.tolist(),
            "sensor_pose_refresh": getattr(sensor.cfg, "update_latest_camera_pose", None),
            "cache_read_error": cache_error,
            "expected": expected.tolist(),
            "mount": str(rig),
            "position_error_m": cache_m,
            "angle_error_deg": cache_deg,
            "live_position_error_m": live_m,
            "live_angle_error_deg": live_deg,
            "shape": list(rgb.shape),
        }
    return result, {k: v.rgb.copy() for k, v in images.items()}


def _approach_path_is_clear(pre, grasp, item, opening_m):
    from r2s2r.collect.experts.planning.gripper_geometry import ee_clears_item

    pose = grasp.copy()
    # The pregrasp is 75 mm back; sample the wrist, palm and open fingers every 15 mm.
    for xyz in np.linspace(pre[:3, 3], grasp[:3, 3], 6):
        pose[:3, 3] = xyz
        if not ee_clears_item(pose, opening_m, item.pose, item.bounds_m, margin_m=0.004):
            return False
    return True


def pick_approach(ctx, skills, side, *, height_fraction=0.32, seed_q=None):
    """Find a reachable pregrasp and grasp; use the original position and orientation IK tolerances."""
    from r2s2r.collect.experts.context import LayoutInfeasible
    from r2s2r.collect.experts.planning.kinematics import IKError, grasp_frame

    state = ctx.state()
    item = next(iter(state.objects.values()))
    lo, hi = item.bounds_m
    width_axis = int(np.argmin((hi - lo)[:2]))
    short = item.pose[:3, width_axis].copy()
    short[2] = 0.0
    short /= np.linalg.norm(short)
    along = np.cross([0.0, 0.0, 1.0], short)
    centre = item.pose[:3, 3] + item.pose[:3, :3] @ ((lo + hi) * 0.5)
    hull = item.hull_world()
    kin = skills.kinematics[side]
    seed_q = skills.arm_command(side) if seed_q is None else seed_q
    if along[:2] @ (centre[:2] - kin.base[:2, 3]) < 0:
        along = -along
    for fraction in (height_fraction, 0.45):
        centre[2] = hull[:, 2].min() + fraction * np.ptp(hull[:, 2])
        for degrees in (0, 15, 30, 45, 55, -15, -30, 65, 72, 78):
            a = np.deg2rad(degrees)
            direction = np.sin(a) * along + np.array([0.0, 0.0, -np.cos(a)])
            for sign in (1, -1):
                pose = np.eye(4)
                pose[:3, :3] = grasp_frame(direction, sign * short)
                pose[:3, 3] = centre
                above = pose.copy()
                above[:3, 3] -= 0.075 * direction
                if not _approach_path_is_clear(above, pose, item, CONTACT_OPENING_M):
                    continue
                try:
                    q = kin.solve(pose, seed_q)
                    top = kin.solve(above, q, global_search=False)
                    return above, top, pose
                except IKError:
                    continue
    raise LayoutInfeasible("no reachable pregrasp and grasp pose with clear approach")


def _unloaded_target(robot, side):
    target = robot.home_qpos[robot.arm_slice(side)].copy()
    target[0] = 0.16 if side == "left" else -0.16
    limits = robot.arms[side].joint_limits
    return np.clip(target, limits[:, 0] + 0.03, limits[:, 1] - 0.03)


def _select_layout(spec, side, prepare, rejected):
    """Try deterministic layouts before scoring this arm, never retry a failed measurement."""
    from r2s2r.collect.experts.context import LayoutInfeasible

    for attempt in range(spec.attempt, spec.attempt + MAX_CONTACT_LAYOUTS):
        current = replace(spec, attempt=attempt, variant={**spec.variant, "arm": side})
        try:
            return current, prepare(current, side)
        except LayoutInfeasible as error:
            rejected.append({"attempt": attempt, "reason": str(error)})
    raise LayoutInfeasible(f"{side}: no reachable contact layout in {MAX_CONTACT_LAYOUTS} attempts")


def probe(run: Path, out: Path, task_cls: type) -> dict:
    """Exercise reset, measured unloaded motion, camera tracking and target contact on both sides.

    ``run`` is a collection run (its first ``episodes.jsonl`` row is used); ``task_cls`` is the
    task config class of that row's task, from the task registry (layer 5)."""
    from r2s2r.collect.experts.context import EpisodeSpec
    from r2s2r.collect.experts.skills import Skills
    from r2s2r.collect.pipeline.cameras import expert_cameras
    from r2s2r.collect.pipeline.physics import build_env, hold, reset_episode
    from r2s2r.collect.pipeline.robot import load_robot_info
    from r2s2r.collect.pipeline.sim_context import SimContext
    from r2s2r.simulators.isaac.assets.registry import get_object, get_scene

    out.mkdir(parents=True, exist_ok=False)
    spec = EpisodeSpec.from_json((run / "episodes.jsonl").read_text().splitlines()[0])
    if getattr(task_cls, "task_name", spec.task) != spec.task:
        raise ValueError(f"task class {task_cls.__name__} is not the run's task {spec.task!r}")
    receipt = {"acceptance_profile": "sampling_live_mount_rgb_v1", "status": "RUNNING", "arms": {}}
    _write(out / "probe.json", receipt)
    env = None
    try:
        env = build_env(task_cls, spec.variant, "physics", cameras=True)
        receipt["build_env"] = True

        def prepare(current, side):
            reset_episode(env, current, "physics")
            hold(env, load_robot_info().home_qpos, 0.6)
            ctx = SimContext(env, current, expert_cameras(env))
            skills = Skills(ctx)
            pick_approach(ctx, skills, side, seed_q=_unloaded_target(ctx.robot, side))
            return ctx, skills

        for side in ("left", "right"):
            entry = {"layout_rejections": []}
            receipt["arms"][side] = entry
            current, (ctx, skills) = _select_layout(spec, side, prepare, entry["layout_rejections"])
            entry.update(
                reset_episode=True,
                layout_attempt=current.attempt,
                layout=env.dr_report.get("layout"),
            )
            _write(out / "probe.json", receipt)
            asset = get_object(spec.variant["sku"])
            scene = get_scene()
            target_entity = next(k for k, v in env.cfg.objects.items() if v == asset.name)
            bin_entity = next(iter(env.cfg.containers))
            entry["source_paths"] = {
                "mount": str(env.cfg.scene.workcell.spawn.usd_path),
                "object": str(getattr(env.cfg.scene, target_entity).spawn.usd_path),
                "container": str(getattr(env.cfg.scene, bin_entity).spawn.usd_path),
            }
            if (
                Path(entry["source_paths"]["mount"]).resolve() != scene.mount().usd.resolve()
                or Path(entry["source_paths"]["object"]).resolve() != asset.usd.resolve()
            ):
                raise ValueError("runtime loaded an unexpected mount or product")
            before, bimages = _camera_frames(ctx, skills.kinematics, out, side + "-rest")
            for arm in ctx.robot.arms:
                skills.move_joints(arm, _unloaded_target(ctx.robot, arm), "unloaded")
            skills.hold(0.45, "hold")
            err = np.abs(ctx.obs().qpos - skills.command)
            entry["unloaded_max_error_rad"] = float(np.max(np.delete(err, [6, 13])))
            entry["openings"] = []
            for opening in (0.075, 0.045, CONTACT_OPENING_M):
                skills.set_gripper(side, opening, "opening")
                skills.hold(0.35, "opening")
                entry["openings"].append([opening, float(skills.opening(side))])
            after, aimages = _camera_frames(ctx, skills.kinematics, out, side + "-moved")
            cameras = {
                name: _camera_motion(
                    before[name], after[name], bimages[name], aimages[name], fixed=name == "top"
                )
                for name in before
            }
            entry.update(camera_before=before, camera_after=after, camera_motion=cameras)
            _write(out / "probe.json", receipt)
            _, pre, grasp = pick_approach(ctx, skills, side)
            skills.move_joints(side, pre, "approach")
            skills.move_line(side, grasp, "descend")
            contact = skills.close_until_contact(side, "contact")
            entry["physx_actor_pairs"] = _contact_pairs()
            _camera_frames(ctx, skills.kinematics, out, side + "-closeup")
            q = ctx.trajectory()
            np.savez_compressed(out / f"{side}-raw.npz", **q)
            held = q["phase"] == "contact"
            forces = q["finger_contact_n"][held, : 2 if side == "left" else 4]
            if side == "right":
                forces = forces[:, 2:]
            entry["peak_per_finger_n"] = np.max(forces, axis=0).tolist()
            entry["bilateral_rows"] = int(np.sum(np.min(forces, axis=1) >= 1.0))
            entry["contact_confirmed"] = bool(contact)
            camera_ok = all(m["sampling_pass"] for m in cameras.values())
            entry["pass"] = bool(
                camera_ok
                and contact
                and entry["bilateral_rows"] >= 2
                and entry["unloaded_max_error_rad"] < 0.035
                and all(abs(a - b) < 0.003 for a, b in entry["openings"])
            )
            _write(out / "probe.json", receipt)
        receipt["status"] = "PASS" if all(a["pass"] for a in receipt["arms"].values()) else "FAIL"
    except Exception as e:
        receipt.update(status="FAIL", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        _write(out / "probe.json", receipt)
        if env is not None:
            env.close()
    return receipt
