"""A synthetic station for the world-assembly tests: a generic two-finger arm on each side of a
table, a fixed front camera, a wrist camera on each arm, and coloured boxes drawn into the
cameras' images. Nothing here is a real robot or a real recording."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
ARM_URDF = ROOT / "tests/fixtures/two_finger_arm.urdf"
KMAT = [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]
SIZE = (640, 480)
CAMERA = {"width": 640, "height": 480, "K": KMAT, "D": [0.0] * 5, "distortion": "none"}
BOARD = {
    "type": "charuco",
    "squares_x": 7,
    "squares_y": 5,
    "square_length_m": 0.036,
    "marker_length_m": 0.026,
    "dictionary": "DICT_4X4_50",
    "thickness_m": 0.0,
}
TABLE_BGR = (125, 125, 125)
# Objects of the tests: a hue each (OpenCV hue 0..180), far apart, and a box size in metres.
OBJECTS = {
    "alpha": {"bgr": (30, 30, 225), "hue": [[-1, 8], [172, 181]], "size": [0.05, 0.05, 0.05]},
    "beta": {"bgr": (30, 205, 30), "hue": [[50, 70]], "size": [0.05, 0.05, 0.05]},
    "gamma": {"bgr": (225, 60, 30), "hue": [[105, 125]], "size": [0.05, 0.05, 0.05]},
}


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Frame-from-camera pose of an optical frame (x right, y down, z forward) at ``eye``."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = (
        right,
        np.cross(forward, right),
        forward,
        eye,
    )
    return pose


def base_pose(x: float, yaw_deg: float = 90.0) -> np.ndarray:
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]], [x, 0.0, 0.25]  # on a riser
    return pose


BASES = {"left": base_pose(-0.25), "right": base_pose(0.25)}
FRONT = look_at([0.0, -0.30, 0.85], [0.0, 0.35, 0.0])
HAND_EYE = look_at([0.02, 0.0, 0.07], [0.50, 0.0, -0.12])  # in the wrist link's frame
SIMULATION = {
    "spec": "r2s2r.station_simulation/v0",
    "physics_hz": 250,
    "robot": {
        "base_link": "pedestal",
        "gripper": {
            "tool_link": "palm",
            "tool_point_m": [0.09, 0.0, 0.0],
            "fingers": {"jaw_a_slide": 0.5, "jaw_b_slide": -0.5},
        },
        "drives": {
            arm: {
                joint: {"stiffness": 100.0, "damping": 5.0}
                for joint in (
                    "shoulder_pan",
                    "shoulder_lift",
                    "elbow",
                    "jaw_a_slide",
                    "jaw_b_slide",
                )
            }
            for arm in ("left", "right")
        },
    },
    "cameras": {"front": "view_front", "left": "view_left", "right": "view_right"},
    "dataset": {"arms": {"left": "left", "right": "right"}, "gripper_axis": "gripper"},
    "table": {"corners_m": [[-0.6, -0.2], [0.6, -0.2], [0.6, 0.9], [-0.6, 0.9]]},
}


def calibration_record(urdf_sha256: str, offsets=None) -> dict:
    """A ``calibration.json`` as the station calibration writes it, holding the poses above."""
    from r2s2r.real2sim.calibration import charuco
    from r2s2r.real2sim.calibration import extrinsics as ex

    arms = {arm: ex.ArmPose(BASES[arm], HAND_EYE, np.zeros(3)) for arm in ex.ARMS}
    if offsets is not None:
        arms["left"] = ex.ArmPose(BASES["left"], HAND_EYE, np.asarray(offsets, float))
    chosen = {"left": (1,) if offsets is not None else (), "right": ()}
    calibration = ex.Calibration(FRONT, arms, {}, chosen, 3.0, "hand_link")
    cameras = {role: dict(CAMERA) for role in ex.ROLES}
    observations = {
        "spec": charuco.OBSERVATIONS_SPEC,
        "cameras": cameras,
        "boards": {"A": BOARD},
        "views": [],
    }
    inputs = {"urdf": {"path": ARM_URDF.name, "sha256": urdf_sha256, "modified": False}}
    return ex.record(calibration, observations, inputs)


def write_station(folder: Path) -> Path:
    """``station.json`` of the synthetic station in ``folder``, from a calibration file."""
    from r2s2r.real2sim.assembly import station_layer
    from r2s2r.real2sim.importers import station_rig

    folder.mkdir(parents=True, exist_ok=True)
    calibration = folder / "calibration.json"
    calibration.write_text(json.dumps(calibration_record(station_rig.sha256_file(ARM_URDF))))
    urdfs = dict.fromkeys(("left", "right"), ARM_URDF)
    rig = station_rig.load_calibration(calibration, urdfs)
    usds = dict.fromkeys(("left", "right"), folder / "robot.usd")
    record = station_layer.describe(rig, SIMULATION, urdfs, usds, folder)
    path = folder / "station.json"
    path.write_text(json.dumps(record))
    return path


def write_task(folder: Path, names=("alpha", "beta", "gamma"), **settings) -> Path:
    """Asset records for the test objects and a task file in ``folder``."""
    from r2s2r.real2sim.assembly.primitives import box_hull
    from r2s2r.real2sim.importers.object_asset import write_record

    physics = {"mass_kg": 0.06, "static_friction": 0.9, "dynamic_friction": 0.8, "restitution": 0.0}
    physics.update(
        {
            "source": dict.fromkeys(physics, "prior"),
            "in_asset": {"rigid_body": True, "colliders": 1},
        }
    )
    entries = {}
    for name in names:
        asset = folder / "objects" / name
        asset.mkdir(parents=True, exist_ok=True)
        usd = asset / "asset.usda"
        usd.write_text(f"#usda 1.0\n# stand-in for the asset of {name}\n")
        write_record(
            asset, name, usd, box_hull(OBJECTS[name]["size"]), physics, "builtin:box", 90.0, [usd]
        )
        cue = {
            "kind": "hsv",
            "hue": OBJECTS[name]["hue"],
            "min_saturation": {"front": 100, "wrist": 100},
        }
        entries[name] = {"asset": f"objects/{name}", "cue": cue, "fit_scale": False}
    path = folder / "task.json"
    path.write_text(json.dumps({"spec": "r2s2r.world_task/v0", "objects": entries, **settings}))
    return path


def draw(kmat, world_from_camera, placed: dict, image=None) -> np.ndarray:
    """A camera image of boxes: ``placed`` maps object names to world hull points; boxes are
    drawn far to near as filled convex polygons on a grey table."""
    import cv2

    from r2s2r.real2sim.assembly.silhouette import project

    image = np.full((SIZE[1], SIZE[0], 3), TABLE_BGR, np.uint8) if image is None else image
    shown = []
    for name, points in placed.items():
        pixels, depth = project(kmat, world_from_camera, points)
        if np.all(depth > 0.02):
            shown.append((float(depth.mean()), name, pixels))
    for _, name, pixels in sorted(shown, reverse=True):
        cv2.fillConvexPoly(
            image, cv2.convexHull(np.round(pixels).astype(np.int32)), OBJECTS[name]["bgr"]
        )
    return image


def episode_log(station, command: dict, feedback: dict, frame_count: int, fps: float = 30.0):
    """An episode log of the synthetic station: every camera has ``frame_count`` frames."""
    from r2s2r.datasets.episode_log import EpisodeLog

    times = np.arange(frame_count) / fps
    keys = list(station.views)
    videos = {key: Path(f"{key}.mp4") for key in keys}
    return EpisodeLog("episode_seconds", fps, videos, dict.fromkeys(keys, times), command, feedback)


def reach(arm, point, start=(0.0, 0.2, 1.0)) -> np.ndarray:
    """Joint values that put the tool point of the test arm at a world point."""
    from r2s2r.real2sim.assembly.silhouette import fit_soft_l1

    def residual(q):
        return 1000.0 * (arm.tool(np.r_[q, 0.05])[0] - point)

    q, cost, _ = fit_soft_l1(residual, start, [-2.6, -2.0, -2.4], [2.6, 2.0, 2.4], [0.1, 0.1, 0.1])
    assert cost < 1e-9, f"the test arm cannot reach {point}"
    return q


def viewing_episode(station, task, bias=(0.008, -0.004)):
    """Three seconds in which the right arm looks down at object alpha, moves in and closes its
    gripper at 2 s. The front camera shows alpha ``bias`` away from where the wrist camera (and
    the truth) has it: the disagreement stage 2 of the registration exists for."""
    from r2s2r.real2sim.assembly.silhouette import place

    truth = {"alpha": (0.25, 0.41, 0.3), "beta": (-0.15, 0.45, 0.6)}
    hull = {name: task.objects[name].hull for name in truth}
    stamps = np.arange(0.0, 3.0001, 0.01)
    moving = np.clip((stamps - 1.5) / 0.5, 0.0, 1.0)
    closing = np.clip((stamps - 2.0) / 0.2, 0.0, 1.0)
    right = np.c_[
        np.zeros(len(stamps)), 0.3 + 0.15 * moving, 0.5 + 0.1 * moving, 0.08 - 0.05 * closing
    ]
    right_measured = right.copy()
    right_measured[:, 3] = np.maximum(right[:, 3], 0.05)  # the jaw stops on the object
    left = np.tile([0.0, 0.0, 0.0, 0.08], (len(stamps), 1))
    command = {"left": (stamps, left), "right": (stamps, right)}
    feedback = {"left": (stamps, left), "right": (stamps, right_measured)}
    log = episode_log(station, command, feedback, frame_count=90)
    world = {name: place(hull[name], *pose, 0.0) for name, pose in truth.items()}
    seen = dict(
        world,
        alpha=place(
            hull["alpha"],
            truth["alpha"][0] + bias[0],
            truth["alpha"][1] + bias[1],
            truth["alpha"][2],
            0.0,
        ),
    )
    front = station.views[station.front]
    frames = {station.front: [draw(front.kmat, front.pose, seen)] * 90}
    for arm in station.arms:
        view = station.wrist_view(arm)
        poses = station.camera_poses(view.key, log.measured(arm, log.frame_times[view.key]))
        still = draw(view.kmat, poses[0], world)
        frames[view.key] = [
            still if np.allclose(pose, poses[0]) else draw(view.kmat, pose, world) for pose in poses
        ]
    return log, frames, truth


def transfer_episode(station, task):
    """Six seconds in which the right arm picks object alpha up and puts it on object beta, the
    start poses, the RGB final state, and the replay trace of a simulation that did the same."""
    start = {"alpha": (0.20, 0.40), "beta": (0.05, 0.45)}
    arm, edge = station.arms["right"], 0.05
    way = [  # time, tool point: over alpha, down, up, over beta, down
        (0.0, (*start["alpha"], 0.15)),
        (1.0, (*start["alpha"], 0.15)),
        (1.5, (*start["alpha"], 0.05)),
        (2.0, (*start["alpha"], 0.05)),
        (3.0, (*start["alpha"], 0.15)),
        (4.0, (*start["beta"], 0.15)),
        (4.4, (*start["beta"], 0.10)),
        (6.0, (*start["beta"], 0.10)),
    ]
    stamps = np.arange(0.0, 6.0001, 0.02)
    tool = np.stack(
        [np.interp(stamps, [w[0] for w in way], [w[1][i] for w in way]) for i in range(3)], 1
    )
    joints, q = [], reach(arm, tool[0])
    for point in tool:
        q = reach(arm, point, q)
        joints.append(q)
    asked = np.where((stamps >= 1.6) & (stamps < 4.6), 0.03, 0.08)
    opening = np.where((stamps >= 1.7) & (stamps < 4.6), 0.05, 0.08)  # the jaw stops on the object
    right_command, right_measured = np.c_[joints, asked], np.c_[joints, opening]
    left = np.tile([0.0, 0.0, 0.0, 0.08], (len(stamps), 1))
    command = {"left": (stamps, left), "right": (stamps, right_command)}
    feedback = {"left": (stamps, left), "right": (stamps, right_measured)}
    log = episode_log(station, command, feedback, frame_count=180)
    poses = {
        "objects": {
            n: {"final": {"x": x, "y": y, "yaw_deg": 0.0, "z": edge / 2}}
            for n, (x, y) in start.items()
        }
    }
    reference = {
        "order_bottom_to_top": ["beta", "alpha"],
        "objects": {
            "beta": {"xyz_m": [*start["beta"], edge / 2], "iou": 0.9},
            "alpha": {
                "xyz_m": [start["beta"][0] + 0.004, start["beta"][1] - 0.003, 1.5 * edge],
                "iou": 0.9,
            },
        },
    }
    # The simulation: perfect tracking; alpha rides with the tool point while it is held.
    times = np.arange(-0.5, 6.0001, 0.008)
    held = (times >= 1.7) & (times < 4.6)
    at = np.clip(times, 0.0, 6.0)
    tool_now = np.stack([np.interp(at, stamps, tool[:, i]) for i in range(3)], 1)
    alpha = np.tile([*start["alpha"], edge / 2], (len(times), 1))
    alpha[held] = tool_now[held] - [0.0, 0.0, 0.025]
    alpha[times >= 4.6] = [*start["beta"], 1.5 * edge]
    beta = np.tile([*start["beta"], edge / 2], (len(times), 1))
    names = ["alpha", "beta"]
    keys = [
        "table",
        *names,
        *(f"{a}:{link}" for a in station.arms for link in station.arms[a].finger_links),
        *station.arms,
        "other",
    ]
    contact = np.zeros((len(times), 2, len(keys)), bool)
    for link in arm.finger_links:
        contact[held, 0, keys.index(f"right:{link}")] = True
    rows = {
        "left": np.tile(left[0], (len(times), 1)),
        "right": np.stack([np.interp(at, stamps, right_measured[:, c]) for c in range(4)], 1),
    }
    trace = {
        "t": times,
        "q": np.stack([station.arms[a].targets(rows[a]) for a in station.arms], 1),
        "pos": np.stack([alpha, beta], 1),
        "quat": np.tile([1.0, 0.0, 0.0, 0.0], (len(times), 2, 1)),
        "speed": np.zeros((len(times), 2)),
        "contact": contact,
        "t_start": 0.0,
        "contact_keys": np.array(keys),
        "objects": np.array(names),
        "arms": np.array(list(station.arms)),
    }
    return log, poses, reference, trace


@pytest.fixture(scope="session")
def world_parts():
    """The synthetic station's parts, for tests to build what they need."""
    return SimpleNamespace(
        ROOT=ROOT,
        ARM_URDF=ARM_URDF,
        KMAT=np.array(KMAT),
        SIZE=SIZE,
        BASES=BASES,
        FRONT=FRONT,
        HAND_EYE=HAND_EYE,
        SIMULATION=SIMULATION,
        OBJECTS=OBJECTS,
        look_at=look_at,
        calibration_record=calibration_record,
        write_station=write_station,
        write_task=write_task,
        draw=draw,
        episode_log=episode_log,
        reach=reach,
        viewing_episode=viewing_episode,
        transfer_episode=transfer_episode,
    )


@pytest.fixture(scope="session")
def world_station(tmp_path_factory):
    """The synthetic station, loaded."""
    from r2s2r.real2sim.assembly.station_layer import Station

    return Station(write_station(tmp_path_factory.mktemp("station")))


@pytest.fixture(scope="session")
def world_task(tmp_path_factory):
    """Three boxes with a colour cue each, loaded."""
    from r2s2r.real2sim.assembly.world import Task

    return Task(write_task(tmp_path_factory.mktemp("task")))


@pytest.fixture(scope="session")
def world_pair(tmp_path_factory):
    """A task with two of the boxes: what the synthetic episodes show."""
    from r2s2r.real2sim.assembly.world import Task

    return Task(write_task(tmp_path_factory.mktemp("pair"), names=("alpha", "beta")))
