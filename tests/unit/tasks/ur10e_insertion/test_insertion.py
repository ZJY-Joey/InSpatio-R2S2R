"""Synthetic CPU checks for the standalone insertion pipeline."""

import numpy as np
import pytest

from r2s2r.tasks.ur10e_insertion.actuator import ClosureDrive
from r2s2r.tasks.ur10e_insertion.expert import visible
from r2s2r.tasks.ur10e_insertion.export import metadata
from r2s2r.tasks.ur10e_insertion.io_utils import digest, save
from r2s2r.tasks.ur10e_insertion.kinematics import frame, rot
from r2s2r.tasks.ur10e_insertion.sampling import pick
from r2s2r.tasks.ur10e_insertion.task_cfg import Station

pytestmark = pytest.mark.fast


@pytest.fixture
def station(tmp_path):
    task = Station(tmp_path)
    config = task.assets / "config"
    config.mkdir(parents=True)
    save(
        config / "dynamics.json",
        {
            "default_variant": "29.7mm",
            "variants": {"29.7mm": {"size_m": [0.0297, 0.0243, 0.064], "mass_kg": 0.0176}},
            "slot_m": [0.0395, 0.032, 0.03967],
        },
    )
    save(
        config / "task.json",
        {
            "terminal_draft": {
                "steps": 30,
                "speed": 0.005,
                "angular_speed": 0.05,
                "tilt_deg": 3,
                "floor_tolerance_m": 0.0015,
            },
            "action_joint_order": [f"j{i}" for i in range(6)],
        },
    )
    return task


def test_sampling_keeps_joint_priors_and_strata():
    cfg = {
        "bands": [800, 860, 945, 1005],
        "seed": 41,
        "jitter_mm_deg": [8, 8, 5],
        "window": [[800, 1005], [230, 340], [-45, 45]],
    }
    priors = [
        {"id": str(i), "x_mm": x, "y_mm": 249 + 27 * i, "yaw_from_y_deg": -40 + 40 * i}
        for i, x in enumerate([830, 910, 976])
    ]
    for k in range(18):
        sample = pick(k, cfg, priors)
        assert sample == pick(k, cfg, priors)
        band = k % 3
        assert sample["source_train"] == priors[band]["id"]
        assert cfg["bands"][band] <= sample["x_mm"] < cfg["bands"][band + 1]
        for field, lim in zip(
            ("x_mm", "y_mm", "yaw_from_y_deg"), cfg["jitter_mm_deg"], strict=True
        ):
            assert abs(sample[field] - priors[band][field]) <= lim
    with pytest.raises(ValueError, match="No training poses"):
        pick(2, cfg, priors[:2])


def test_binary_drive_and_rate_updates():
    cfg = {
        "control_hz": 30,
        "physics_hz": 240,
        "selected": {"startup_steps": 2, "startup_rad_s": 0.3, "travel_rad_s": 1.0},
        "opening_rad_s": 0.9,
        "initial_rad_s": 0.5,
    }
    updates = []
    drive = ClosureDrive(cfg, updates.append)
    rates = [drive.substep(x) for x in (0, 0, 1, 1, 1, 1, 0, 0, 1)]
    assert rates == [0.5, 0.5, 0.3, 0.3, 1, 1, 0.9, 0.9, 0.3]
    assert updates == [0.5, 0.3, 1, 0.9, 0.3]
    with pytest.raises(ValueError):
        drive.substep(0.5)
    with pytest.raises(ValueError):
        ClosureDrive(cfg, updates.append, physics_hz=120)


@pytest.mark.parametrize(
    "change",
    [
        {"released": False},
        {"linear_speed": 0.005},
        {"angular_speed": 0.05},
        {"settled_steps": 29},
    ],
)
def test_release_and_rest_are_required(station, change):
    tray = frame([0.5, 0.3, 0.019]) @ rot("Z", 1.43)
    center = tray @ frame(station.cell(3, 0))
    block = center @ station.block_offset()
    state = {"released": True, "linear_speed": 0.0, "angular_speed": 0.0, "settled_steps": 30}
    assert station.seated(block, tray, 3, 0, **state)
    assert not station.seated(block, tray, 3, 0, **(state | change))


def test_seating_is_relative_to_moving_tray(station):
    tray = frame([0.4, 0.1, 0.016]) @ rot("Z", 1.51)
    np.testing.assert_allclose(station.cell(3, 0), [0.02475, 0.021, 0.003])
    center = tray @ frame(station.cell(3, 0))

    def seated(delta):
        return station.seated(
            center @ delta @ station.block_offset(),
            tray,
            3,
            0,
            released=True,
            linear_speed=0.0,
            angular_speed=0.0,
            settled_steps=35,
        )

    assert seated(frame([0, 0.0038, 0]))
    assert not seated(frame([0, 0.004, 0]))
    assert not seated(frame([0, 0, 0.002]))
    assert not seated(rot("Y", np.deg2rad(4.0)))
    with pytest.raises(ValueError):
        station.cell(-1, 0)


def test_projection_preserves_out_of_frame_coordinates():
    intrinsics = [[100, 0, 320], [0, 100, 240], [0, 0, 1]]
    bounds = visible(np.eye(4), intrinsics, frame([3, 0, 1]), [0.5, 0.5, 1])
    np.testing.assert_allclose(bounds, [470, 240, 670, 290])
    with pytest.raises(ValueError):
        visible(np.eye(4), intrinsics, frame([0, 0, -1]), [0.5, 0.5, 0.1])


def test_dataset_names_and_units(station):
    info = metadata(station, 3, 1143)
    assert info["fps"] == 30 and info["total_videos"] == 6
    fields = info["features"]
    for key, last in [("observation.state", "finger_gap_m"), ("action", "close_binary")]:
        assert fields[key]["names"] == [*(f"j{i}" for i in range(6)), last]
        assert fields[key]["shape"] == [7]
    for camera in ["opst_cam", "wrist_cam"]:
        assert fields[f"observation.images.{camera}"]["dtype"] == "video"


@pytest.mark.parametrize(
    "file", ["assets/config/task.json", "runs/a/scene.json", "runs/a/targets.npz"]
)
def test_resume_rejects_modified_inputs(station, file):
    for name in (
        "scene/driven.usdc",
        "scene/render.usda",
        "scene/split.usda",
        "urdf/robotiq_2f_85_macro.urdf.xacro",
    ):
        path = station.assets / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    root = station.root / "runs"
    folder = root / "a"
    folder.mkdir(parents=True)
    actions = folder / "targets.npz"
    actions.write_bytes(b"demo")
    scene = folder / "scene.json"
    save(scene, {"targets_sha256": digest(actions)})
    save(
        root / "plan.json",
        {**station.fingerprints(), "episodes": [{"id": "a", "scene_sha256": digest(scene)}]},
    )
    station.verify_plan(root)
    (station.root / file).write_bytes(b"edited")
    with pytest.raises(ValueError, match="changed"):
        station.verify_plan(root)
