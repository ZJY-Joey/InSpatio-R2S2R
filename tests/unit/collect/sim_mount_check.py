"""Check that the robot is mounted where recorded when the mounting pose is not the identity.
Run: tools/collect/isaac.sh tests/unit/collect/sim_mount_check.py

For the current scene and robot the mounting pose is the identity, so the usual tests never reach
the code that converts mounting poses. This makes a temporary
mount record (the robot shifted a few centimetres and turned a few degrees about the vertical),
builds the mount file and the environment, lets physics run half a second, then checks:
- the fixed bases of both arms land at mounting pose x base pose in the robot frame;
- the head camera and its housing follow the root, the table stays;
- the base poses given to experts (load_robot_info) match the simulation: the TCP computed with them
  equals the TCP read from the simulation.
No asset of the repository is changed: temporary files go to runs/_mount_check/ under the asset root.
Run it when adding a second scene or after changing tools/collect/build_mount.py.
"""

import dataclasses
import json
import os
import sys
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import r2s2r.simulators.isaac.assets.registry as registry  # noqa: E402

SHIFT = np.eye(4)
SHIFT[:3, :3] = Rotation.from_euler("z", 8.0, degrees=True).as_matrix()
SHIFT[:3, 3] = (0.04, 0.03, 0.02)


def _angle_deg(a, b) -> float:
    return float(np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))


def _pose(pose7) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = Rotation.from_quat(pose7[3:7]).as_matrix(), pose7[:3]
    return matrix


def check(folder: Path) -> str:
    real_get_scene = registry.get_scene

    def shifted_scene(name: str = "workcell_sh"):
        return dataclasses.replace(real_get_scene(name), mounts=folder / "mounts.json")

    record = json.loads(real_get_scene().mounts.read_text())
    record["robots"]["piper_dual"]["T_scene_robot"] = SHIFT.tolist()
    (folder / "mounts.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
    registry.get_scene = shifted_scene  # must be replaced before importing the modules that use it

    from pxr import Usd, UsdGeom
    from tools.collect.build_mount import build

    from r2s2r.collect.experts.context import EpisodeSpec
    from r2s2r.collect.experts.planning.kinematics import ArmKinematics
    from r2s2r.collect.pipeline.physics import build_env, hold, reset_episode
    from r2s2r.collect.pipeline.robot import load_robot_info
    from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp import state as robot_state
    from r2s2r.simulators.isaac.common.mdp.events.base import prim_pose
    from r2s2r.tasks.registry import get_task

    mount = build("workcell_sh", "piper_dual")
    assert np.allclose(mount.T_scene_robot, SHIFT) and mount.usd.parent == folder, mount

    variant = {"sku": "Capture_RI_023", "visual_mode": "clean"}
    spec = EpisodeSpec(
        episode_id="mount_check", task="pick_place_basket_train", seed=1234, variant=variant
    )
    env = build_env(get_task("pick_place_basket_train"), variant, "physics")
    reset_episode(env, spec, "physics")
    info = load_robot_info()
    hold(env, info.home_qpos, 0.5)
    origin = env.scene.env_origins[0].cpu().numpy()
    robot = registry.get_robot()
    lines = []

    # The fixed bases of both arms
    for side, arm_info in robot.description()["arms"].items():
        arm = env.scene[f"{side}_arm"]
        measured = (
            arm.data.body_link_pose_w.torch[0, arm.body_names.index("base_link")]
            .cpu()
            .numpy()
            .astype(float)
        )
        measured[:3] -= origin
        expected = SHIFT @ np.asarray(arm_info["base_pose"])
        offset, angle = (
            np.linalg.norm(measured[:3] - expected[:3, 3]),
            _angle_deg(_pose(measured), expected),
        )
        unmoved = np.linalg.norm(measured[:3] - np.asarray(arm_info["base_pose"])[:3, 3])
        assert offset < 1e-4 and angle < 1e-2, (
            f"{side} arm base is {offset * 1000:.2f} mm, {angle:.3f} deg off the expected pose"
            f" ({unmoved * 1000:.2f} mm from where it was before mounting)"
        )
        assert np.allclose(info.arms[side].base_pose, expected, atol=1e-12), side
        lines.append(f"{side} arm base off by {offset * 1e6:.1f} um / {angle:.4f} deg")

    # The base poses given to experts match the simulation: the TCP
    qpos = robot_state.qpos14(env)[0].cpu().numpy()
    assert np.abs(qpos - info.home_qpos).max() < 0.02, (
        qpos
    )  # still at the home pose after half a second
    for side in ("left", "right"):
        expected = ArmKinematics(info.arms[side]).tcp_pose(qpos[info.arm_slice(side)])
        assert np.allclose(expected, robot_state.tcp_pose(env, side), atol=2e-3), side
    lines.append("TCP matches the kinematic model")

    # Head camera and housing follow, the table stays
    robot_stage, scene_stage = (
        Usd.Stage.Open(str(robot.usd)),
        Usd.Stage.Open(str(real_get_scene().usd)),
    )

    def authored(stage, path):
        return np.array(
            UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
        ).T

    def live(path):
        pose = prim_pose(env.sim.stage.GetPrimAtPath("/World/envs/env_0/Workcell" + path))
        pose[:3, 3] -= origin
        return pose

    for path in (
        "/top_Mount/OpticalFrame/Camera_640x480",
        "/GlobalD435",
        "/GlobalCameraSupport/Pole",
    ):
        expected = SHIFT @ authored(robot_stage, f"/{registry.ROBOT_PRIM}{path}")
        assert np.allclose(live(f"/{registry.ROBOT_PRIM}{path}"), expected, atol=1e-6), path
    assert np.allclose(live("/Table"), authored(scene_stage, "/World/Table"), atol=1e-9)
    lines.append("head camera, housing and pole follow the root; the table stays")
    env.close()
    return "; ".join(lines)


def main():
    failed = 0
    try:
        with TemporaryDirectory(prefix="r2s2r-mount-") as temporary:
            print(f"PASS check_shifted_mount: {check(Path(temporary))}", flush=True)
    except Exception:
        failed = 1
        print(f"FAIL check_shifted_mount:\n{traceback.format_exc()}", flush=True)
    finally:
        print(f"SUMMARY {'some checks failed' if failed else 'all passed'}", flush=True)
        sys.stdout.flush()
        os._exit(failed)  # a normally closed simulation app always exits 0, so exit with the result


if __name__ == "__main__":
    main()
