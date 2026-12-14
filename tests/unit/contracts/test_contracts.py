"""The contract models accept the v0 files and cards written today and reject broken ones."""

import copy
import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from r2s2r.contracts import dataset, policy, station, world
from r2s2r.datasets.storage import DATA_PATH, VIDEO_PATH

pytestmark = pytest.mark.fast

ROOT = Path(__file__).resolve().parents[3]
STATION_DIR = ROOT / "stations/piper_dual"
IDENTITY = {"matrix": [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]}


def _policy_card() -> dict:
    return {
        "policy_type": "starvla",
        "model_id": "pi05-piper",
        "weights": {"file": "checkpoints/model.safetensors"},
        "observation_dim": 14,
        "action_dim": 14,
        "control_hz": 20,
        "action": {"chunk_size": 30},
        "starvla": {"framework": "PI05"},
    }


def test_committed_station_files_validate():
    geometry = station.validate_station(STATION_DIR / "station.json")
    assert set(geometry.arms) == {"left", "right"} and len(geometry.home_deg) == 6
    assert geometry.notes  # unknown fields are kept
    simulation = station.validate_simulation(STATION_DIR / "simulation.json")
    assert simulation.physics_hz > 0 and simulation.robot.base_link


def test_station_spec_and_shape_are_checked():
    record = json.loads((STATION_DIR / "station.json").read_text())
    with pytest.raises(ValidationError):
        station.validate_station({**record, "spec": "r2s2r.piper_dual_station/v1"})
    broken = copy.deepcopy(record)
    broken["arms"]["left"]["base_xyz"] = [0.0, 0.0]
    with pytest.raises(ValidationError):
        station.validate_station(broken)


def test_calibration_record_as_the_solver_writes_it():
    record = {
        "spec": station.CALIBRATION_SPEC,
        "use": "default",
        "cameras": {
            "front": {
                "intrinsics": {"width": 640, "height": 480},
                "parent": "world",
                "T_world_camera": IDENTITY,
            },
            "left": {
                "intrinsics": {"width": 640, "height": 480},
                "parent": "left arm link6",
                "T_link6_camera": IDENTITY,
            },
        },
        "arms": {
            "left": {"T_world_base": IDENTITY, "joint_offsets_rad": [0.0] * 6, "offset_joints": []}
        },
    }
    calibration = station.validate_calibration(record)
    assert calibration.arms["left"].T_world_base.matrix[3][3] == 1.0
    record["arms"]["left"]["T_world_base"] = {"matrix": [[1.0, 0.0, 0.0]]}
    with pytest.raises(ValidationError):
        station.validate_calibration(record)


def test_world_records_as_world_building_writes_them():
    station_record = {
        "spec": world.WORLD_STATION_SPEC,
        "source": {"kind": "calibration"},
        "physics_hz": 250,
        "table": {"z_m": 0.0},
        "arms": {"left": {}},
        "cameras": {"front": {}},
        "dataset": {"fps": 30},
    }
    assert world.validate_world_station(station_record).physics_hz == 250
    asset = {
        "spec": world.OBJECT_SPEC,
        "name": "cup",
        "usd": "cup.usda",
        "layers": {"cup.usda": "0" * 64},
        "extent_m": [[0.0, 0.0, 0.0], [0.1, 0.1, 0.1]],
        "hull_m": [[0.0, 0.0, 0.0], [0.1, 0.1, 0.1]],
        "yaw_symmetry_deg": 0.0,
        "physics": {"mass_kg": 0.2},
    }
    assert world.validate_object_asset(asset).role == "object"
    with pytest.raises(ValidationError):
        world.validate_object_asset({**asset, "layers": {"cup.usda": "not-a-digest"}})


@pytest.fixture
def dataset_meta(tmp_path):
    """A two-frame episode with only the files consumed by the metadata contract."""
    meta = tmp_path / "meta"
    meta.mkdir()
    info = {
        "codebase_version": "v2.1",
        "fps": 30,
        "total_episodes": 1,
        "total_frames": 2,
        "total_tasks": 1,
        "total_videos": 1,
        "total_chunks": 1,
        "chunks_size": 1000,
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "features": {"observation.images.cam_high": {"dtype": "video", "shape": [24, 32, 3]}},
    }
    episode = {"episode_index": 0, "tasks": ["move the block"], "length": 2}
    task = {"task_index": 0, "task": "move the block"}
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "episodes.jsonl").write_text(json.dumps(episode) + "\n", encoding="utf-8")
    (meta / "tasks.jsonl").write_text(json.dumps(task) + "\n", encoding="utf-8")
    return tmp_path


def test_fixture_dataset_meta_validates_and_counts_match(dataset_meta):
    info = dataset.validate_meta(dataset_meta)
    assert info.codebase_version == "v2.1" and info.fps == 30
    assert "observation.images.cam_high" in info.video_keys
    assert dataset.validate_tasks(dataset_meta / "meta/tasks.jsonl")[0].task_index == 0


def test_dataset_meta_rejects_inconsistent_frame_count(dataset_meta):
    path = dataset_meta / "meta/info.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**record, "total_frames": 3}), encoding="utf-8")
    with pytest.raises(ValueError, match="total_frames"):
        dataset.validate_meta(dataset_meta)


def test_dataset_info_rejects_other_versions_and_missing_video_path(dataset_meta):
    record = json.loads((dataset_meta / "meta/info.json").read_text(encoding="utf-8"))
    with pytest.raises(ValidationError):
        dataset.validate_info({**record, "codebase_version": "v3.0"})
    with pytest.raises(ValidationError):
        dataset.validate_info({**record, "video_path": None})


def test_policy_card_preserves_framework_metadata():
    card = policy.validate_card(_policy_card())
    assert card.rate_hz == 20 and card.action_size == 14
    assert card.action["chunk_size"] == 30
    assert card.model_dump()["starvla"]["framework"] == "PI05"


def test_starvla_card_and_weights_checksum(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    card = {
        "policy_type": "starvla",
        "model_id": "pi05-piper",
        "weights": {"file": "model.safetensors", "sha256": digest},
        "observation_dim": 14,
        "action_dim": 14,
        "control_hz": 30,
    }
    (tmp_path / policy.CARD_FILE).write_text(json.dumps(card))
    parsed = policy.validate_card(tmp_path)
    parsed.verify_weights(tmp_path)
    assert parsed.rate_hz == 30 and parsed.action_size == 14
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="sha256"):
        parsed.verify_weights(tmp_path)


def test_policy_card_rejects_missing_fields_and_bad_rates():
    for field in ("policy_type", "model_id", "weights"):
        broken = _policy_card()
        del broken[field]
        with pytest.raises(ValidationError):
            policy.validate_card(broken)
    with pytest.raises(ValidationError):
        policy.validate_card({**_policy_card(), "control_hz": 0})
    with pytest.raises(ValidationError, match="disagree"):
        policy.validate_card({**_policy_card(), "action": {"period_s": 0.1}})
    with pytest.raises(ValidationError):
        policy.validate_card({**_policy_card(), "weights": {"file": "m", "sha256": "abc"}})
