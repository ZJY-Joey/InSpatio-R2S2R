"""Start-up checks for a Piper station session; no hardware, ROS or server (the environment
check runs against ROS 2 where it is installed)."""

from __future__ import annotations

import json
import shutil
import types
from pathlib import Path

import pytest

from r2s2r.deploy.runtime.config import load_config
from r2s2r.deploy.station import station_check

REPO = Path(__file__).resolve().parents[4]


@pytest.fixture
def piper_configs(tmp_path, monkeypatch):
    configs = tmp_path / "piper"
    shutil.copytree(
        REPO / "src/r2s2r/deploy/runtime/configs/piper",
        configs,
        ignore=shutil.ignore_patterns("*.local.py"),
    )
    # station.py bases the shared collection profile by a relative path.
    shutil.copytree(
        REPO / "src/r2s2r/deploy/runtime/configs/02_collection", tmp_path / "02_collection"
    )
    shutil.copytree(REPO / "src/r2s2r/deploy/runtime/configs/01_deploy", tmp_path / "01_deploy")
    shutil.copytree(REPO / "src/r2s2r/deploy/runtime/configs/00_base", tmp_path / "00_base")
    monkeypatch.setattr(station_check, "PIPER_CONFIGS", configs)
    data = tmp_path / "data"
    (configs / "station.local.py").write_text(
        f"collection = dict(storage=dict(log_dir={str(data)!r}, fps=20),"
        " tasks=dict(_delete_=True, blocks=[('Stack the blocks', -1)]))\n"
    )
    return configs, data


def test_session_config_layers_model_and_station_files(piper_configs, tmp_path):
    session = tmp_path / "session.py"
    station_check.write_session_config(session, "pi05_qpos", 15.0)
    config = load_config(str(session))
    assert config.policy.type == "starvla"  # from the model file
    assert list(config.collection.tasks) == ["blocks"]  # from the station file
    assert config.collection.storage.fps == 15.0  # from --fps
    with pytest.raises(SystemExit, match="no model file .*available: .*pi05_qpos"):
        station_check.write_session_config(session, "missing", None)


def test_missing_station_file_is_named(piper_configs, tmp_path):
    configs, _ = piper_configs
    (configs / "station.local.py").unlink()
    with pytest.raises(SystemExit, match="station.local.py"):
        station_check.write_session_config(tmp_path / "s.py", None, None)


def test_collection_check_refuses_mixed_rates_and_rates_above_the_cameras(piper_configs, tmp_path):
    _, data = piper_configs
    session = tmp_path / "session.py"
    station_check.write_session_config(session, None, None)
    config = load_config(str(session))
    summary = station_check.check_collection(config, 30, create_dirs=True, min_free_gb=0)
    assert "saved grid 20 Hz" in summary

    info = data / "blocks/raw/meta/info.json"
    info.parent.mkdir(parents=True)
    info.write_text(json.dumps({"fps": 30}))
    with pytest.raises(SystemExit, match="'blocks' already holds 30 Hz"):
        station_check.check_collection(config, 30, create_dirs=False, min_free_gb=0)
    with pytest.raises(SystemExit, match="between 1 Hz and the camera 15 Hz"):
        station_check.check_collection(config, 15, create_dirs=False, min_free_gb=0)


def test_policy_self_check_reports_the_speed_its_chunk_needs(piper_configs, tmp_path, monkeypatch):
    import numpy as np

    from r2s2r.deploy.runtime.registry import POLICY_REGISTRY

    session = tmp_path / "session.py"
    station_check.write_session_config(session, "pi05_basket_20hz", None)
    config = load_config(str(session))
    # Make sync the default to check that the speed estimate stops at its execution horizon.
    config.inference_strategies = {"sync": config.inference_strategies["sync"]}
    chunk = np.zeros((30, 14), np.float32)
    chunk[:, 1] = np.arange(30) * 0.05  # joint 2: 0.05 rad per 50 ms step = 1 rad/s
    chunk[1:, 6] = 0.09  # a gripper step is not a joint speed
    chunk[15:, 3] = 1.0  # past the 15 executed steps: never played, so not counted

    sent = []

    class _Client:
        def infer(self, observation):
            sent.append(observation["state"])
            return {"actions": chunk}

    monkeypatch.setattr(POLICY_REGISTRY, "build", lambda *_args: _Client())
    report = station_check.check_policy(config, 1.2)
    assert "needs up to 1.00 rad/s" in report and "WARN" not in report
    assert "WARN the arm will lag" in station_check.check_policy(config, 0.3)
    # The test request starts where Setup does: grippers open, as models are trained.
    assert list(sent[0]) == pytest.approx(list(config.robot.initial_qpos))


@pytest.mark.parametrize("model", ["pi05_basket_17hz", "pi05_basket_20hz"])
def test_basket_rollouts_are_saved_at_the_model_step(piper_configs, tmp_path, model):
    session = tmp_path / "session.py"
    station_check.write_session_config(session, model, None)
    config = load_config(str(session))
    assert config.rollout.storage.fps == pytest.approx(config.inference_cfg.publish_rate)
    assert config.rollout.storage.log_dir.endswith(f"piper_{model}")


def test_setup_pose_opens_the_grippers_like_home_all(piper_configs, tmp_path):
    session = tmp_path / "session.py"
    station_check.write_session_config(session, "pi05_basket_20hz", None)
    station_check.match_gripper_opening(session, load_config(str(session)), 0.1)
    robot = load_config(str(session)).robot
    assert list(robot.initial_qpos) == [0, 0, 0, 0, 0, 0, 0.1] * 2
    assert robot.gripper_open == 0.1


def test_a_module_built_against_numpy_1_is_told_by_how_it_looks_numpy_up(tmp_path):
    def module(name, payload):
        path = tmp_path / f"{name}.so"
        path.write_bytes(payload)
        return types.SimpleNamespace(__name__=name, __file__=str(path))

    numpy1 = b"\x7fELF numpy.core._multiarray_umath\x00_ARRAY_API\x00"
    numpy2 = b"\x7fELF numpy._core._multiarray_umath\x00numpy.core._multiarray_umath\x00_ARRAY_API"
    old = module("cv_bridge_boost", numpy1)
    modules = [
        old,
        module("cv2", numpy2),  # built with numpy 2's headers: runs with numpy 1.x and 2
        module("_rclpy_pybind11", b"\x7fELF no numpy C API"),
        module("numpy.core._multiarray_umath", numpy1),  # numpy's own
        module("empty", b""),
        types.SimpleNamespace(__name__="script", __file__=str(tmp_path / "script.py")),
        types.SimpleNamespace(__name__="builtin"),
        old,
    ]
    assert station_check.numpy1_extensions(modules) == [old.__file__]


@pytest.mark.parametrize("placeholder", ["left_follower", "front"])
def test_station_check_rejects_template_serials_before_loading_ros(tmp_path, placeholder):
    settings, bindings = tmp_path / "four_arm.local.yaml", tmp_path / "camera_bindings.local.yaml"
    adapters = {
        f"{s}_{r}": f"test_{s}_{r}" for s in ("left", "right") for r in ("leader", "follower")
    }
    cameras = {r: {"serial": f"test_{r}"} for r in ("front", "left_wrist", "right_wrist")}
    if placeholder in adapters:
        adapters[placeholder] = "REPLACE_ME_ADAPTER"
    else:
        cameras[placeholder]["serial"] = "REPLACE_ME_CAMERA"
    settings.write_text(json.dumps({"adapters": adapters}))
    bindings.write_text(json.dumps({"cameras": cameras, "requested_streams": {"fps": 30}}))
    with pytest.raises(SystemExit, match=f"replace the placeholder serial for {placeholder}"):
        station_check.main(
            [str(tmp_path / "session.py"), "--settings", str(settings), "--bindings", str(bindings)]
        )


@pytest.mark.parametrize("source", ["required", "optional_dependency", "message_type_support"])
def test_numpy_abi_reports_import_errors(monkeypatch, source):
    class CannotImport(type):
        @classmethod
        def __import_type_support__(cls):
            raise ImportError("type support missing")

    class Message(metaclass=CannotImport):
        pass

    def import_module(name):
        if name == "compiled_backend":
            if source == "optional_dependency":
                raise ModuleNotFoundError("dependency missing", name="a_dependency")
            raise ImportError("compiled backend missing")
        return types.SimpleNamespace(Message=Message)

    monkeypatch.setattr(
        station_check, "STATION_MODULES", ("compiled_backend",) if source == "required" else ()
    )
    monkeypatch.setattr(
        station_check,
        "STATION_OPTIONAL_MODULES",
        ("compiled_backend",) if source == "optional_dependency" else (),
    )
    monkeypatch.setattr(station_check, "STATION_MESSAGE_TYPES", {"messages": "Message"})
    monkeypatch.setattr(station_check.importlib, "import_module", import_module)
    with pytest.raises(SystemExit, match=r"station module import failed with numpy .*missing"):
        station_check.check_numpy_abi()


def test_the_environment_check_fails_under_numpy_2_and_warns_under_numpy_1(monkeypatch):
    monkeypatch.setattr(station_check, "STATION_MODULES", ())
    monkeypatch.setattr(station_check, "STATION_OPTIONAL_MODULES", ("no_such_module_here",))
    monkeypatch.setattr(station_check, "STATION_MESSAGE_TYPES", {})
    found = ["/opt/ros/jazzy/lib/python3.12/site-packages/cv_bridge/boost/cv_bridge_boost.so"]
    monkeypatch.setattr(station_check, "numpy1_extensions", lambda modules: found)
    monkeypatch.setattr(station_check, "np", types.SimpleNamespace(__version__="2.4.1"))
    with pytest.raises(SystemExit, match="cannot run with numpy 2.4.1"):
        station_check.check_numpy_abi()
    monkeypatch.setattr(station_check, "np", types.SimpleNamespace(__version__="1.26.4"))
    assert station_check.check_numpy_abi().startswith("warning: built against numpy 1.x")
    monkeypatch.setattr(station_check, "numpy1_extensions", lambda modules: [])
    assert "no compiled module" in station_check.check_numpy_abi()


def test_what_the_station_loads_from_ros_2_runs_with_numpy_2():
    pytest.importorskip("rclpy")  # the station's environment (ROS 2 Jazzy sourced)
    summary = station_check.check_numpy_abi()
    assert "no compiled module of the station is built against numpy 1.x" in summary
