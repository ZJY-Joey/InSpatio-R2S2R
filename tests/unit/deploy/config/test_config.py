"""Tests for config loading and helpers (r2s2r.deploy.runtime.config)."""

from __future__ import annotations

from pathlib import Path

import pytest

import r2s2r.deploy.robots.models
import r2s2r.deploy.runtime.transport  # noqa: F401  (registers r2s2r.deploy.runtime.transport backends)
from r2s2r.deploy.runtime.app import rl as app_rl
from r2s2r.deploy.runtime.config import ConfigDict, load_config, resolve_video_key
from r2s2r.deploy.runtime.registry import TRANSPORT_REGISTRY
from r2s2r.deploy.runtime.transport.base import resolve_topics

_CONFIGS_DIR = Path(__file__).resolve().parents[4] / "src/r2s2r/deploy/runtime/configs"
_DEFAULTS = _CONFIGS_DIR / "00_base" / "defaults.py"


def _write_config(path: Path, body: str) -> Path:
    """Write a .py config inheriting the real defaults via an absolute ``_base_``."""
    path.write_text(f"_base_ = [{str(_DEFAULTS)!r}]\n{body}", encoding="utf-8")
    return path


def test_resolve_video_key_default_convention():
    assert resolve_video_key(ConfigDict(video_keys={}), "cam_high") == "observation.images.cam_high"


def test_resolve_video_key_explicit_override():
    keys = ConfigDict(video_keys={"cam_high": "videos.top"})
    assert resolve_video_key(keys, "cam_high") == "videos.top"


def test_resolve_topics_builds_camera_and_group_maps():
    cameras, groups = resolve_topics(
        {
            "camera_topics": {"front": "/front", "left_wrist": "/left"},
            "group_topics": {
                "left_arm": {"state_topic": "/state", "command_topic": "/cmd"},
            },
        }
    )
    assert cameras == {"front": "/front", "left_wrist": "/left"}
    assert groups["left_arm"].state_topic == "/state"
    assert groups["left_arm"].command_topic == "/cmd"
    assert groups["left_arm"].eef_state_topic is None


def test_resolve_topics_empty_raises():
    with pytest.raises(ValueError, match="transport.topics is required"):
        resolve_topics({})


def test_transport_registry_only_exposes_supported_backends():
    available = [name for name in TRANSPORT_REGISTRY.available() if name != "debug"]
    assert available == ["dataset", "ros2", "zmq"]


def test_load_deploy_config_resolves_spaces_and_defaults():
    cfg = load_config(_CONFIGS_DIR / "01_deploy" / "dual_agilex_piper" / "openpi_qpos.py")
    assert cfg.robot.type == "agilex_piper"
    assert cfg.policy.type == "openpi_rtc"
    assert cfg.policy.backend_options["latency_k"] == 4
    assert cfg.inference_cfg.publish_rate > 0
    assert not cfg.inference_cfg.obs_space.is_eef()
    assert cfg.eval_cfg is None
    assert cfg.eval is None
    assert cfg.rl_cfg is None
    assert cfg.rl is None


@pytest.mark.parametrize(
    ("subdir", "pattern", "tab"),
    [
        ("01_deploy", "*/_base.py", "debug"),
        ("02_collection", "*.py", "collect"),
        ("03_evaluation", "*.py", "eval"),
        ("04_rl", "*_rl.py", "rl"),
    ],
)
def test_console_initial_tab_contract(subdir: str, pattern: str, tab: str):
    paths = sorted((_CONFIGS_DIR / subdir).glob(pattern))
    assert paths
    for path in paths:
        assert load_config(path).console.initial_tab == tab


def test_rl_config_exposes_preview_models_and_lerobot_storage():
    cfg = load_config(_CONFIGS_DIR / "04_rl" / "ur5e_rl.py")

    assert cfg.rl.cli_mode == "real"
    assert cfg.rl.inference_strategy == "async"
    assert cfg.rl.data.format == "lerobot"
    assert cfg.rl.policies[0].name == "ur5e_openpi_qpos"
    assert cfg.rl.policies[0].config.policy.type == "openpi_rtc"
    assert cfg.rl.policies[0].config.policy.host == "127.0.0.1"
    assert cfg.rl.policies[0].config.policy.port == 9000
    assert cfg.rl.critics[0].name == "ur5e_critic"
    assert cfg.rl.intervention.get("source", "transport") == "transport"


@pytest.mark.parametrize(
    ("filename", "robot_type"),
    [
        ("dual_agilex_piper_rl.py", "agilex_piper"),
        ("ur5e_rl.py", "ur5e"),
    ],
)
def test_all_robot_rl_templates_load(filename: str, robot_type: str):
    cfg = load_config(_CONFIGS_DIR / "04_rl" / filename)

    assert cfg.robot.type == robot_type
    assert cfg.rl.policies[0].config.robot.type == robot_type
    assert cfg.rl.inference_strategy == "async"
    assert cfg.rl.critics[0].type == "websocket"
    assert cfg.rl.data.format == "lerobot"
    assert cfg.rl.intervention.control_mode == "relative"


@pytest.mark.parametrize(
    "filename",
    ["dual_agilex_piper_rl.py", "ur5e_rl.py"],
)
def test_leader_follower_rl_templates_use_transport_hil(filename: str):
    cfg = load_config(_CONFIGS_DIR / "04_rl" / filename)

    assert cfg.rl.intervention.get("source", "transport") == "transport"
    assert cfg.rollout.intervention.get("source", "transport") == "transport"


_VR_RL_WORKSPACE = """\
_base_ = [{collection!r}]

console = dict(initial_tab="rl")

rl_cfg = dict(
    cli_mode="real",
    inference_strategy="async",
    tasks=["placeholder task"],
    policies=[dict(name="openpi_qpos", config={policy!r}, host="127.0.0.1", port=9000)],
    critics=[
        dict(name="critic", type="websocket", host="127.0.0.1", port=9100, backend_options={{}}),
    ],
    data=dict(
        format="lerobot",
        storage=dict(log_dir="work_dirs/rl/vr", fps=30, save_queue_max=15, async_save=True),
    ),
    intervention=dict(control_mode="relative", source="teleop_client"),
)
"""


def _vr_rl_workspace(folder: Path) -> Path:
    """An RL workspace whose interventions come from the WebXR teleoperation client: the shape of
    the VR RL templates of the removed robots, on the dual-PiPER VR collection config."""
    path = folder / "vr_rl.py"
    path.write_text(
        _VR_RL_WORKSPACE.format(
            collection=str(_CONFIGS_DIR / "02_collection" / "dual_agilex_piper_vr.py"),
            policy=str(_CONFIGS_DIR / "01_deploy" / "dual_agilex_piper" / "openpi_qpos.py"),
        ),
        encoding="utf-8",
    )
    return path


def test_vr_rl_workspace_reuses_client_teleop_and_opens_on_rl_tab(tmp_path):
    """`teleop_client` is accepted as the intervention source when the client drives teleop."""
    cfg = load_config(_vr_rl_workspace(tmp_path))

    assert cfg.robot.type == "agilex_piper"
    assert cfg.console.initial_tab == "rl"
    assert cfg.collection.teleop.control_source == "client"
    assert cfg.collection.teleop.client.type == "vr_webxr"
    assert cfg.rl.intervention.source == "teleop_client"
    assert cfg.rl.policies[0].config.robot.type == "agilex_piper"


def test_build_rl_active_config_preserves_vr_teleop_contract(tmp_path):
    """The active config of an RL policy keeps the teleoperation source and the intervention of the
    RL workspace, not those of the policy's own deployment config."""
    cfg = load_config(_vr_rl_workspace(tmp_path))
    assert cfg.rl.policies[0].config.collection.teleop.control_source == "transport"

    active = app_rl.build_rl_active_config(cfg, 0)

    assert active.robot.type == "agilex_piper"
    assert active.collection.teleop.control_source == "client"
    assert active.collection.teleop.client.type == "vr_webxr"
    assert active.rollout.intervention.source == "teleop_client"
    assert active.rollout.storage.enabled is True
    # A copy: the workspace config does not follow changes of the active one.
    active.collection.teleop.control_source = "transport"
    assert cfg.collection.teleop.control_source == "client"
    with pytest.raises(ValueError, match="out of range"):
        app_rl.build_rl_active_config(cfg, len(cfg.rl.policies))


def test_rl_local_config_pattern_is_ignored():
    gitignore = (_CONFIGS_DIR.parents[4] / ".gitignore").read_text(encoding="utf-8")

    assert "src/r2s2r/deploy/runtime/configs/01_deploy/*/*.local.py" in gitignore
    assert "src/r2s2r/deploy/runtime/configs/04_rl/*.local.py" in gitignore


def test_rl_config_rejects_unimplemented_transition_storage(tmp_path):
    config = tmp_path / "rl_transition.py"
    config.write_text(
        "_base_ = ['"
        + str((_CONFIGS_DIR / "04_rl" / "ur5e_rl.py").resolve())
        + "']\nrl_cfg = dict(data=dict(format='transition'))\n"
    )

    with pytest.raises(ValueError, match="rl.data.format must be 'lerobot'"):
        load_config(config)


def test_rl_teleop_client_source_requires_client_control_source(tmp_path):
    config = tmp_path / "rl_bad_source.py"
    config.write_text(
        "_base_ = ['"
        + str((_CONFIGS_DIR / "04_rl" / "dual_agilex_piper_rl.py").resolve())
        + "']\ncollection = dict(teleop=dict("
        + "_delete_=True, control_source='transport', client={}))\n"
        + "rl_cfg = dict(intervention=dict(source='teleop_client'))\n"
    )

    with pytest.raises(ValueError, match="requires collection.teleop.control_source='client'"):
        load_config(config)


def test_load_eef_config_builds_eef_space():
    cfg = load_config(_CONFIGS_DIR / "01_deploy" / "dual_agilex_piper" / "openpi_eef.py")
    assert cfg.inference_cfg.obs_space.is_eef()
    assert cfg.inference_cfg.action_space.is_eef()


def test_load_collection_config_exposes_schema():
    cfg = load_config(_CONFIGS_DIR / "02_collection" / "dual_agilex_piper.py")
    assert cfg.collection.schema.robot_type == "agilex_piper"
    assert set(cfg.collection.schema.columns) == {"qpos", "eef", "action_qpos", "action_eef"}
    assert cfg.collection.schema.cameras["cam_high"] == "observation.images.cam_high"
    assert cfg.collection.storage.log_dir


def test_load_vr_collection_config_selects_client_input_source():
    for filename in ("dual_agilex_piper_vr.py",):
        cfg = load_config(_CONFIGS_DIR / "02_collection" / filename)

        assert cfg.collection.teleop.control_source == "client"
        assert cfg.collection.teleop.client.type == "vr_webxr"
        assert set(cfg.collection.schema.columns) == {
            "qpos",
            "eef",
            "action_qpos",
            "action_eef",
        }


def test_load_ur5e_collection_uses_transport_teleop():
    cfg = load_config(_CONFIGS_DIR / "02_collection" / "ur5e.py")

    assert cfg.robot.type == "ur5e"
    assert cfg.transport.type == "zmq"
    assert cfg.transport.sub_endpoint == "tcp://127.0.0.1:5555"
    assert cfg.transport.pub_endpoint == "tcp://127.0.0.1:5556"
    assert cfg.transport.disabled_cameras == []
    assert cfg.collection.storage.log_dir == "work_dirs/collection/ur5e"
    assert cfg.collection.teleop.control_source == "transport"
    assert cfg.collection.teleop.client == {}


def test_vr_collection_has_no_default_remote_upload_target():
    cfg = load_config(_CONFIGS_DIR / "02_collection" / "dual_agilex_piper_vr.py")

    assert not cfg.collection.storage.get("sftp")
    assert not cfg.collection.storage.get("s3")
    assert cfg.collection.storage.log_dir == "work_dirs/collection/dual_agilex_piper"


def test_vr_collection_opens_on_collect_tab():
    cfg = load_config(_CONFIGS_DIR / "02_collection" / "dual_agilex_piper_vr.py")

    assert cfg.console.initial_tab == "collect"
    assert cfg.inference_cfg.publish_rate == 30
    assert cfg.collection.storage.fps == 30


def test_console_initial_tab_rejects_unknown_workspace(tmp_path):
    with pytest.raises(ValueError, match="console.initial_tab"):
        load_config(
            _write_config(
                tmp_path / "invalid_initial_tab.py",
                "console = dict(initial_tab='unknown')\n",
            )
        )


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (
            "collection = dict(teleop=dict(control_source='invalid'))\n",
            "control_source",
        ),
        (
            "collection = dict(teleop=dict(client=dict(type='vr_webxr')))\n",
            "transport-driven",
        ),
        (
            "collection = dict(teleop=dict("
            "control_source='client', client=dict(type='unknown')))\n",
            "unsupported teleop client type",
        ),
        (
            "rl_cfg = dict(data=dict(format='lerobot'), intervention=dict(source='invalid'))\n",
            "rl.intervention.source",
        ),
        (
            "rl_cfg = dict(\n"
            "    data=dict(format='lerobot'),\n"
            "    intervention=dict(source='teleop_client'),\n"
            ")\n",
            "collection.teleop.control_source='client'",
        ),
    ],
)
def test_teleop_config_validation_rejects_unsafe_combinations(tmp_path, body, match):
    with pytest.raises(ValueError, match=match):
        load_config(_write_config(tmp_path / "invalid_teleop.py", body))


@pytest.mark.parametrize(
    "robot_name",
    ["ur5e", "dual_agilex_piper"],
)
def test_deploy_configs_enable_relative_hil_rollout(robot_name: str):
    cfg = load_config(_CONFIGS_DIR / "01_deploy" / robot_name / "openpi_qpos.py")
    assert cfg.rollout.storage.enabled is True
    assert "enabled" not in cfg.rollout.intervention
    assert cfg.rollout.intervention.control_mode == "relative"


def test_rollout_config_parses(tmp_path):
    cfg_path = _write_config(
        tmp_path / "rollout.py",
        "rollout = dict(\n"
        "    storage=dict(enabled=True, log_dir='work_dirs/rollout/test', fps=15),\n"
        "    intervention=dict(control_mode='relative'),\n"
        ")\n",
    )
    cfg = load_config(cfg_path)
    assert cfg.rollout.storage.enabled is True
    assert cfg.rollout.storage.log_dir == "work_dirs/rollout/test"
    assert cfg.rollout.storage.fps == 15
    assert cfg.rollout.intervention.control_mode == "relative"


def test_operator_control_defaults_disabled():
    cfg = load_config(_CONFIGS_DIR / "00_base" / "defaults.py")

    assert cfg.operator_control.enabled is False
    assert cfg.operator_control.action_topic == "/inspatio/operator_action"


def test_rollout_defaults_keep_recording_off_and_interventions_absolute():
    """What a deploy config inherits unless it says otherwise, as a robot without a leader does."""
    cfg = load_config(_DEFAULTS)

    assert cfg.rollout.storage.enabled is False
    assert cfg.rollout.intervention.control_mode == "absolute"
    assert "source" not in cfg.rollout.intervention


def test_load_eval_config_resolves_checkpoints():
    cfg = load_config(_CONFIGS_DIR / "03_evaluation" / "dual_agilex_piper_eval.py")
    assert cfg.eval_cfg is cfg.eval
    assert cfg.eval is not None
    assert len(cfg.eval.checkpoints) == 1
    for checkpoint in cfg.eval.checkpoints:
        resolved = checkpoint["config"]
        assert isinstance(resolved, ConfigDict)
        assert resolved.policy.port == checkpoint["port"]


def test_load_eval_config_resolves_every_checkpoint(tmp_path):
    """A sweep over two checkpoints: each gets a deploy config of its own with its endpoint."""
    base = str(_CONFIGS_DIR / "03_evaluation" / "dual_agilex_piper_eval.py")
    deploy = str(_CONFIGS_DIR / "01_deploy" / "dual_agilex_piper" / "openpi_qpos.py")
    config = tmp_path / "sweep_eval.py"
    config.write_text(
        f"_base_ = [{base!r}]\n"
        "eval_cfg = dict(checkpoints=[\n"
        f"    dict(name='modified', config={deploy!r}, port=9000),\n"
        f"    dict(name='baseline', config={deploy!r}, host='gpu-b.example', port=9001),\n"
        "])\n",
        encoding="utf-8",
    )

    cfg = load_config(config)

    first, second = cfg.eval.checkpoints
    assert (first["name"], second["name"]) == ("modified", "baseline")
    for checkpoint in (first, second):
        assert isinstance(checkpoint["config"], ConfigDict)
    assert (first["config"].policy.host, first["config"].policy.port) == ("127.0.0.1", 9000)
    assert (second["config"].policy.host, second["config"].policy.port) == ("gpu-b.example", 9001)
    assert first["config"] is not second["config"]


def test_collection_log_dir_derives_from_filename(tmp_path):
    cfg_path = _write_config(
        tmp_path / "myrun.py",
        "collection = dict(schema=dict(\n"
        "    robot_type='ur5e', arms=dict(arm='arm'),\n"
        "    cameras=dict(cam_high='observation.images.cam_high'),\n"
        "    columns=dict(qpos='o.q', eef='o.e', action_qpos='a.q', action_eef='a.e'),\n"
        "))\n",
    )
    cfg = load_config(cfg_path)
    assert cfg.collection.storage.log_dir.endswith("myrun")


def test_collection_schema_requires_core_columns(tmp_path):
    cfg_path = _write_config(
        tmp_path / "bad.py",
        "collection = dict(schema=dict(\n"
        "    robot_type='ur5e', arms=dict(arm='arm'),\n"
        "    cameras=dict(cam_high='observation.images.cam_high'),\n"
        "    columns=dict(qpos='o.q', action_qpos='a.q'),\n"
        "))\n",
    )
    with pytest.raises(ValueError, match="collection.schema.columns"):
        load_config(cfg_path)


def test_collection_schema_requires_cameras(tmp_path):
    cfg_path = _write_config(
        tmp_path / "no_cam.py",
        "collection = dict(schema=dict(\n"
        "    robot_type='ur5e', arms=dict(arm='arm'), cameras=dict(),\n"
        "    columns=dict(qpos='o.q', eef='o.e', action_qpos='a.q', action_eef='a.e'),\n"
        "))\n",
    )
    with pytest.raises(ValueError, match="collection.schema.cameras"):
        load_config(cfg_path)


def test_collection_tasks_are_dataset_to_prompt_target_lists(tmp_path):
    cfg_path = _write_config(
        tmp_path / "tasks.py",
        "collection = dict(tasks=dict(cup_set=[('pick up cup', 10), ('place cup', -1)]))\n",
    )

    cfg = load_config(cfg_path)

    assert dict(cfg.collection.tasks) == {
        "cup_set": [("pick up cup", 10), ("place cup", -1)],
    }


def test_collection_tasks_allow_prompt_in_multiple_datasets(tmp_path):
    cfg_path = _write_config(
        tmp_path / "duplicate_prompts.py",
        "collection = dict(tasks=dict(\n"
        "    cup_set_scene_1_20260828=[('pick up cup', 1)],\n"
        "    cup_set_scene_2_20260828=[('pick up cup', 2)],\n"
        "))\n",
    )

    cfg = load_config(cfg_path)

    assert cfg.collection.tasks.cup_set_scene_1_20260828 == [("pick up cup", 1)]
    assert cfg.collection.tasks.cup_set_scene_2_20260828 == [("pick up cup", 2)]


@pytest.mark.parametrize(
    "tasks",
    [
        "['pick up cup']",
        "dict(cup_set=[])",
        "dict(cup_set=['pick up cup'])",
        "dict(cup_set=[('pick up cup',)])",
        "dict(cup_set=[('pick up cup', 0)])",
        "dict(cup_set=[('pick up cup', -2)])",
        "dict(cup_set=[('pick up cup', 1.5)])",
        "dict(**{'..': [('pick up cup', 1)]})",
    ],
)
def test_collection_tasks_reject_invalid_grouping(tmp_path, tasks):
    cfg_path = _write_config(
        tmp_path / "bad_tasks.py",
        f"collection = dict(tasks={tasks})\n",
    )

    with pytest.raises(ValueError, match="collection.tasks"):
        load_config(cfg_path)


@pytest.mark.parametrize(
    "remote_dir",
    [
        "/datasets/../escape",
        "/datasets/./current",
    ],
)
def test_collection_sftp_remote_dir_rejects_noncanonical_absolute_paths(tmp_path, remote_dir):
    cfg_path = _write_config(
        tmp_path / "bad_sftp.py",
        "collection = dict(storage=dict(sftp=dict("
        "host='upload.example.com', port=22, remote_dir="
        f"{remote_dir!r}"
        ")))\n",
    )

    with pytest.raises(ValueError, match="collection.storage.sftp.remote_dir"):
        load_config(cfg_path)


@pytest.mark.parametrize(
    "preset",
    sorted(str(p) for p in _CONFIGS_DIR.glob("01_deploy/**/*.py") if not p.name.startswith("_")),
)
def test_all_deploy_presets_load_without_error(preset):
    cfg = load_config(preset)
    assert cfg.robot.type
    assert cfg.inference_cfg.publish_rate > 0


@pytest.mark.parametrize(
    "preset",
    sorted(str(p) for p in _CONFIGS_DIR.glob("02_collection/*.py")),
)
def test_all_collection_presets_load_without_error(preset):
    cfg = load_config(preset)
    assert cfg.collection.schema.robot_type
    assert set(cfg.collection.schema.columns) == {"qpos", "eef", "action_qpos", "action_eef"}
    assert isinstance(cfg.collection.tasks, dict)


@pytest.mark.parametrize(
    "preset",
    sorted(str(p) for p in _CONFIGS_DIR.glob("03_evaluation/*.py")),
)
def test_all_eval_presets_load_without_error(preset):
    cfg = load_config(preset)
    assert cfg.eval is not None
