"""Checks run by start_station_ros2.sh before anything is started.

Writes the session config InSpatio will load, then checks it: station switches,
data directory and disk space, saved grid rate, and, when a model is selected,
that its inference server answers with a usable action chunk. Also checks the
environment: no compiled module the station loads is built against numpy 1.x.
Exits non-zero with one line saying what is wrong.

    python -m r2s2r.deploy.station.station_check SESSION_CONFIG \\
        --settings four_arm.local.yaml --bindings camera_bindings.yaml \\
        [--model pi05_qpos] [--fps 20] [--create-dirs]
"""

from __future__ import annotations

import argparse
import importlib
import json
import mmap
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[4]
PIPER_CONFIGS = REPO / "src/r2s2r/deploy/runtime/configs/piper"
# What the station's processes load from ROS 2 and for images: the node and the camera
# publisher (r2s2r.hardware.piper.ros2) and InSpatio's ROS 2 transport. For each message
# package, one of its types, whose loading brings in the package's compiled type support.
STATION_MODULES = ("rclpy", "cv2")
STATION_OPTIONAL_MODULES = ("pyrealsense2",)  # installed with the cameras only
STATION_MESSAGE_TYPES = {
    "sensor_msgs.msg": "Image",
    "std_msgs.msg": "String",
    "geometry_msgs.msg": "PoseStamped",
    "std_srvs.srv": "Trigger",
}


def built_against_numpy1(path: Path) -> bool:
    """Whether a compiled module calls numpy's C API with the headers of numpy 1.x. Such a module
    does not run under numpy 2: it fails to import or, like ROS 2 Jazzy's cv_bridge, crashes the
    process when it converts an array. numpy 2's headers look numpy up as ``numpy._core``."""
    with path.open("rb") as stream:
        if path.stat().st_size == 0:
            return False
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return data.find(b"_ARRAY_API") >= 0 and data.find(b"numpy._core") < 0


def numpy1_extensions(modules) -> list[str]:
    """The files of the compiled modules among ``modules`` built against numpy 1.x, numpy's own
    modules aside."""
    found = set()
    for module in modules:
        path, name = getattr(module, "__file__", None), getattr(module, "__name__", "")
        if path and path.endswith(".so") and name.partition(".")[0] != "numpy":
            if built_against_numpy1(Path(path)):
                found.add(path)
    return sorted(found)


def check_numpy_abi() -> str:
    """Loads what the station loads (``STATION_MODULES``, the type support of
    ``STATION_MESSAGE_TYPES``) and looks for compiled modules built against numpy 1.x. ROS 2
    Jazzy is built with Ubuntu 24.04's numpy 1.26, but its Python message support does not call
    numpy's C API, so the station can run on numpy 2. Under numpy 2 such a module is an error;
    under numpy 1.x, a warning."""
    try:
        for name in STATION_MODULES:
            importlib.import_module(name)
        for name in STATION_OPTIONAL_MODULES:
            try:
                importlib.import_module(name)
            except ModuleNotFoundError as error:
                if error.name != name:
                    raise
        for package, type_name in STATION_MESSAGE_TYPES.items():
            message_type = getattr(importlib.import_module(package), type_name)
            message_type.__class__.__import_type_support__()
    except ImportError as error:
        raise SystemExit(
            f"station module import failed with numpy {np.__version__}: {error}"
        ) from error
    found = numpy1_extensions(list(sys.modules.values()))
    version = np.__version__
    if not found:
        return f"numpy {version}: no compiled module of the station is built against numpy 1.x"
    if int(version.split(".")[0]) >= 2:
        raise SystemExit(f"built against numpy 1.x, cannot run with numpy {version}: {found}")
    return f"warning: built against numpy 1.x (they would not run with numpy 2): {found}"


def write_session_config(path: Path, model: str | None, fps: float | None) -> None:
    """The session config: station or model file, then the station-local overlay."""
    base = PIPER_CONFIGS / "models" / f"{model}.py" if model else PIPER_CONFIGS / "station.py"
    if not base.is_file():
        names = sorted(p.stem for p in (PIPER_CONFIGS / "models").glob("*.py"))
        raise SystemExit(f"no model file {base}; available: {', '.join(names) or 'none'}")
    local = PIPER_CONFIGS / "station.local.py"
    if not local.is_file():
        raise SystemExit(
            f"missing {local} (data directory and tasks); see stations/piper_dual/usage.md"
        )
    text = f"_base_ = [{str(base)!r}, {str(local)!r}]\n"
    if fps is not None:
        text += f"collection = dict(storage=dict(fps={fps!r}))\n"
    path.write_text(text)


def match_gripper_opening(path: Path, config, open_m: float) -> None:
    """InSpatio opens the grippers as wide as HOME ALL does (gripper_open_max_m): in Setup's
    pose and for the OPEN/toggle buttons and the rollout recorder (robot.gripper_open)."""
    qpos = [float(v) for v in config.robot.initial_qpos]
    for i in range(6, len(qpos), 7):  # Piper: 6 joints and a gripper per arm
        qpos[i] = float(open_m)
    if qpos == list(config.robot.initial_qpos) and config.robot.gripper_open == open_m:
        return
    with path.open("a") as session:
        session.write(f"robot = dict(initial_qpos={qpos!r}, gripper_open={float(open_m)!r})\n")


def check_collection(config, camera_fps: float, create_dirs: bool, min_free_gb: float = 50) -> str:
    from r2s2r.deploy.runtime.recorder.episode import sanitize_path_component

    storage = config.collection.storage
    log_dir = Path(storage.log_dir)
    if not log_dir.is_absolute():
        raise SystemExit(f"collection.storage.log_dir must be absolute, got {log_dir}")
    if create_dirs:
        log_dir.mkdir(parents=True, exist_ok=True)
    existing = next(path for path in (log_dir, *log_dir.parents) if path.exists())
    free_gb = shutil.disk_usage(existing).free / 1e9
    if free_gb < min_free_gb:
        raise SystemExit(
            f"{log_dir} has only {free_gb:.0f} GB free; at least {min_free_gb:g} GB is required"
        )
    fps = float(storage.fps)
    if not 1 <= fps <= camera_fps:
        raise SystemExit(
            f"saved grid {fps:g} Hz must be between 1 Hz and the camera {camera_fps} Hz"
        )
    # One dataset holds one rate. Every listed dataset is checked, not only the one
    # that will be selected, because the page lets the operator pick any of them.
    for name in config.collection.tasks:
        info = log_dir / sanitize_path_component(name) / "raw" / "meta" / "info.json"
        if info.is_file() and float(json.loads(info.read_text())["fps"]) != fps:
            held = json.loads(info.read_text())["fps"]
            raise SystemExit(
                f"dataset {name!r} already holds {held:g} Hz episodes; for {fps:g} Hz use a new "
                "dataset name in station.local.py (or re-export with r2s2r.deploy.runtime.conversion.resample)"
            )
    return (
        f"data {log_dir} ({free_gb:.0f} GB free) | saved grid {fps:g} Hz | cameras {camera_fps} Hz"
    )


def check_policy(config, command_speed_rad_s: float) -> str:
    """Ask the inference server for one chunk on a synthetic observation.

    Also reports the joint speed that chunk needs at the configured step rate,
    against the adapter's policy speed limit: above it the arm lags and, more than
    10 degrees behind, faults. The chunk comes from blank images at Setup's pose
    (robot.initial_qpos, grippers open to gripper_open_max_m), so it is a first
    indication; [POLICY] step-to-step max on live runs is the measure.
    """
    import r2s2r.deploy.robots.models
    import r2s2r.deploy.runtime.policy_client  # noqa: F401 - registers every backend
    from r2s2r.deploy.robots.registry import ROBOT_REGISTRY
    from r2s2r.deploy.runtime.policy_client.base import PolicyBuildContext
    from r2s2r.deploy.runtime.registry import POLICY_REGISTRY

    policy = config.policy
    where = f"{policy.type} {policy.host}:{policy.port}"
    robot = ROBOT_REGISTRY.build(config.robot.type)
    try:
        client = POLICY_REGISTRY.build(policy.type, policy, PolicyBuildContext(max_retries=1))
    except Exception as error:
        raise SystemExit(f"[POLICY] no inference server at {where}: {error}") from error
    height, width = config.transport.image_height, config.transport.image_width
    images = {
        camera.observation_key: np.zeros((height, width, 3), np.uint8)
        for camera in robot.observation_schema.cameras
    }
    tasks = list(config.inference_cfg.debug_tasks or ["test"])
    observation = robot.build_observation(
        images=images, state=np.asarray(config.robot.initial_qpos, np.float32), prompt=tasks[0]
    )
    started = time.monotonic()
    try:
        actions = np.asarray(client.infer(observation)["actions"])
    except Exception as error:
        raise SystemExit(f"[POLICY] {where} failed a test request: {error}") from error
    elapsed_ms = 1000 * (time.monotonic() - started)
    if actions.ndim == 3:
        actions = actions[0]
    dim = robot.total_action_dim
    if actions.ndim != 2 or actions.shape[1] != dim or not np.isfinite(actions).all():
        raise SystemExit(
            f"[POLICY] {where} returned shape {actions.shape}; expected [steps, {dim}] finite "
            "absolute joint targets (see stations/piper_dual/usage.md 4.1, connecting a new model)"
        )
    joints = [i for i in range(dim) if i % 7 != 6]  # Piper: 6 joints + gripper per arm
    rate = float(config.inference_cfg.publish_rate)
    # Only the rows the default strategy plays reach the arm.
    played = next(iter(config.inference_strategies.values()))["args"].get("execute_horizon")
    needed = float(np.abs(np.diff(actions[:played, joints], axis=0)).max(initial=0.0)) * rate
    lines = [
        f"[POLICY] self-check {where}: {actions.shape[0]}x{dim} in {elapsed_ms:.0f} ms",
        f"[POLICY] test chunk at {rate:.2f} Hz needs up to {needed:.2f} rad/s; "
        f"policy speed limit {command_speed_rad_s} rad/s",
    ]
    if needed > command_speed_rad_s:
        lines.append(
            "[POLICY] WARN the arm will lag the model: raise command_joint_speed_rad_s in "
            "four_arm.local.yaml (up to 1.5) or lower publish_rate (stations/piper_dual/usage.md 4.2)"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_config", type=Path)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--bindings", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--fps", type=float)
    parser.add_argument("--create-dirs", action="store_true")
    args = parser.parse_args(argv)

    from r2s2r.deploy.runtime.config import load_config
    from r2s2r.hardware.piper.ros2.config import PLACEHOLDER_PREFIX, load_settings

    try:
        settings = load_settings(args.settings)
        bindings = yaml.safe_load(args.bindings.read_text())
        for role, serial in settings.adapters.items():
            if serial.startswith(PLACEHOLDER_PREFIX):
                raise ValueError(f"{args.settings}: replace the placeholder serial for {role}")
        for role, camera in bindings["cameras"].items():
            if str(camera["serial"]).startswith(PLACEHOLDER_PREFIX):
                raise ValueError(f"{args.bindings}: replace the placeholder serial for {role}")
        write_session_config(args.session_config, args.model, args.fps)
        config = load_config(str(args.session_config))
        match_gripper_opening(args.session_config, config, settings.gripper_open_max_m)
        config = load_config(str(args.session_config))
    except (OSError, ValueError, TypeError) as error:
        raise SystemExit(str(error)) from error
    print(
        f"model={args.model or '-'} follow={settings.hardware_follow_enabled} "
        f"hold={settings.hardware_hold_enabled} home={settings.hardware_home_enabled} "
        f"high_follow={settings.follow_high_follow} "
        f"leader={settings.follow_joint_speed_rad_s} rad/s "
        f"policy={settings.command_joint_speed_rad_s} rad/s "
        f"gripper={settings.gripper_open_max_m * 1000:g} mm"
    )
    print(check_numpy_abi())
    camera_fps = bindings["requested_streams"]["fps"]
    print(check_collection(config, camera_fps, args.create_dirs))
    if args.model:
        print(check_policy(config, settings.command_joint_speed_rad_s))


if __name__ == "__main__":
    try:
        main()
    except SystemExit as stop:
        if isinstance(stop.code, str):
            print(stop.code, file=sys.stderr)
            sys.exit(1)
        raise
