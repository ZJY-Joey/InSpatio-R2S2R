"""Offline tests for the minimal 2-file reference Piper adapter (`robots/piper/`).

Zero network sockets, zero ROS 2 / pyrealsense2 dependencies required.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import sys
import time as _time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import yaml

from r2s2r.code_policy.real_worker import RealRobotWorker
from r2s2r.policies.code_policy.interfaces import Action, LazyCameraMap, Observation

REPO_ROOT = Path(__file__).resolve().parents[3]
DEPLOY_DIR = REPO_ROOT / "src" / "r2s2r" / "deploy"
BRIDGE_FILE = DEPLOY_DIR / "robots" / "piper" / "code_policy_bridge.py"
TRANSPORT_FILE = DEPLOY_DIR.parent / "code_policy" / "transports" / "piper.py"
SITE_CONFIG_EXAMPLE = DEPLOY_DIR.parent / "code_policy" / "assets" / "piper" / "config.example.yaml"

pytestmark = pytest.mark.fast


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bridge_mod = _load_module("test_piper_ros2_bridge", BRIDGE_FILE)
transport_mod = _load_module("test_piper_transport_mod", TRANSPORT_FILE)


def _has_real_codec() -> bool:
    for mod_name in ("cv2", "PIL"):
        try:
            __import__(mod_name)
            return True
        except ImportError:
            continue
    return False


def _encode_rgb_jpg_b64(h: int = 16, w: int = 24, val: int = 123) -> str:
    arr = np.full((h, w, 3), val, dtype=np.uint8)
    try:
        import cv2

        ok, buf = cv2.imencode(".jpg", arr)
        assert ok
        return base64.b64encode(buf.tobytes()).decode("ascii")
    except ImportError:
        pass
    try:
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except ImportError:
        return base64.b64encode(arr.tobytes()).decode("ascii")


def _encode_depth_png16_b64(h: int = 16, w: int = 24, mm: int = 650) -> str:
    arr = np.full((h, w), mm, dtype=np.uint16)
    try:
        import cv2

        ok, buf = cv2.imencode(".png", arr)
        assert ok
        return base64.b64encode(buf.tobytes()).decode("ascii")
    except ImportError:
        pass
    try:
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except ImportError:
        return base64.b64encode(arr.tobytes()).decode("ascii")


@pytest.fixture(autouse=True)
def _fallback_raw_codec_if_no_cv2_or_pil(monkeypatch):
    if _has_real_codec():
        return

    def _raw_decode(b64_text: str, *, is_depth: bool) -> np.ndarray:
        raw = base64.b64decode(b64_text)
        if is_depth:
            return np.frombuffer(raw, dtype=np.uint16).reshape(16, 24)
        return np.frombuffer(raw, dtype=np.uint8).reshape(16, 24, 3)

    monkeypatch.setattr(transport_mod, "_decode_image_b64", _raw_decode)


def _sample_contract() -> dict:
    return {
        "project_name": "piper_adapter_test",
        "robot": {
            "max_joint_vel_rad_s": 0.28,
            "startup_q_deg": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "park_rest_q_deg": [0.0, 3.0, -3.0, 0.0, 0.0, 0.0],
            "gripper": {
                "max_opening_m": 0.090,
                "encoder_max_opening_m": 0.105,
            },
        },
        "sensors": {
            "cameras": [
                {"role": "front"},
                {"role": "left_wrist"},
                {"role": "right_wrist"},
            ]
        },
        "policy_io": {"control_hz": 50},
        "task": {"name": "pickbin"},
        "assets": {},
        "evaluation": {"max_episode_steps": 5},
        "hardware": {"require_check_only_before_execute": True},
    }


class FakeBridge:
    """In-memory mock of piper_ros2_bridge.py covering all real-hardware states."""

    def __init__(
        self,
        *,
        read_only: bool = False,
        phase: str = "connected",
        motion_stopped: bool = False,
        atomic_rgbd: bool = True,
        guard: dict | None = None,
        station: bool = True,
    ):
        self.read_only = read_only
        # What a bridge reports whose namespace is served by the station's ROS 2 safety node.
        self.guard = {"ok": True, "reason": "", "backend": "sim"} if guard is None else guard
        self.station = station
        self.phase = phase
        self.motion_stopped = motion_stopped
        self.atomic_rgbd = atomic_rgbd
        self.left_q = np.zeros(6, dtype=np.float64)
        self.right_q = np.zeros(6, dtype=np.float64)
        self.left_grip = 0.0996
        self.right_grip = 0.0997
        self.calls: list[tuple[str, dict | None]] = []
        self.jpg_b64 = _encode_rgb_jpg_b64()
        self.png16_b64 = _encode_depth_png16_b64(mm=720)
        self.K = [600.0, 0.0, 12.0, 0.0, 600.0, 8.0, 0.0, 0.0, 1.0]

    def rpc(self, path: str, body: dict | None = None, *, timeout_s: float | None = None) -> dict:
        _ = timeout_s
        self.calls.append((path, body))
        if path == "/health":
            return {
                "ok": True,
                "read_only": self.read_only,
                "has_status": True,
                "atomic_rgbd": self.atomic_rgbd,
                "station_phase": self.phase,
                "arms_seen": ["left_follower", "right_follower"]
                if self.phase != "disconnected"
                else [],
                **({"station_guard": self.guard} if self.guard != "absent" else {}),
            }
        if path == "/connect":
            self.phase = "connected"
            return {"ok": True}
        if path == "/state":
            return {
                "timestamp_s": 100.0 + len(self.calls) * 0.02,
                "left_follower": {
                    "q": self.left_q.tolist(),
                    "gripper_m": self.left_grip,
                    "received_s": 100.0,
                },
                "right_follower": {
                    "q": self.right_q.tolist(),
                    "gripper_m": self.right_grip,
                    "received_s": 100.0,
                },
                "station_status": None
                if not self.station
                else {
                    "phase": self.phase,
                    "motion_stopped": self.motion_stopped,
                    "hold": {"state": "idle"},
                    "devices": {
                        "left_follower": {"mode": "CAN_CTRL"},
                        "right_follower": {"mode": "CAN_CTRL"},
                    },
                },
            }
        if path == "/prepare":
            self.motion_stopped = False
            self.phase = "ready"
            return {"ok": True}
        if path == "/set_commanding":
            self.phase = "following" if (body and body.get("data")) else "ready"
            return {"ok": True}
        if path == "/command":
            return {"ok": True, "published": list((body or {}).keys())}
        if path == "/execute_trajectory":
            return {
                "ok": True,
                "completed": True,
                "steps_sent": len((body or {}).get("waypoints", [])),
            }
        if path == "/execute_bimanual_trajectory":
            return {
                "ok": True,
                "completed": True,
                "steps_sent": len((body or {}).get("left_waypoints", [])),
            }
        if path == "/stop_motion":
            return {"ok": True}
        if path.startswith("/camera/") and path.endswith("/rgbd"):
            if not self.atomic_rgbd:
                raise RuntimeError(f"Bridge {path} returned HTTP 404: not found")
            return {
                "jpeg_b64": self.jpg_b64,
                "png16_b64": self.png16_b64,
                "depth_scale_m": 0.001,
                "aligned_to_color": True,
                "received_s": 100.0,
                "camera_info": {"k": self.K},
            }
        if path.startswith("/camera/") and path.endswith("/color"):
            return {"jpeg_b64": self.jpg_b64, "received_s": 100.0, "camera_info": {"k": self.K}}
        if path.startswith("/camera/") and path.endswith("/depth"):
            return {
                "png16_b64": self.png16_b64,
                "depth_scale_m": 0.001,
                "received_s": 100.0,
                "camera_info": {"k": self.K},
            }
        raise AssertionError(f"Unexpected RPC path: {path}")


def test_full_open_encoder_accepted_and_command_clamped(tmp_path, monkeypatch):
    fake = FakeBridge(read_only=False, phase="connected")
    t = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)
    monkeypatch.setattr(t, "_rpc", fake.rpc)
    monkeypatch.setattr(transport_mod.time, "sleep", lambda _s: None)

    t.connect()
    obs = t.get_observation()
    assert obs.gripper_pos["left"] == pytest.approx(0.0996)
    assert obs.gripper_pos["right"] == pytest.approx(0.0997)
    assert isinstance(obs.cameras, LazyCameraMap)
    assert not any(p.startswith("/camera/") for p, _ in fake.calls)

    t.begin_execution()
    t.send_action(
        Action(
            joint_targets={"left": np.zeros(6), "right": np.zeros(6)},
            gripper_targets={"left": 0.095, "right": 0.100},
        )
    )
    cmd_calls = [b for p, b in fake.calls if p == "/command"]
    assert cmd_calls
    assert cmd_calls[-1]["left_follower"]["gripper_m"] <= 0.088
    assert cmd_calls[-1]["right_follower"]["gripper_m"] <= 0.088
    t.disconnect()
    assert any(p == "/stop_motion" for p, _ in fake.calls)


@pytest.mark.parametrize(
    "start_phase,motion_stopped",
    [
        ("disconnected", False),
        ("connected", False),
        ("ready", False),
        ("connected", True),
    ],
)
def test_one_command_bringup_handles_all_real_station_phases(
    tmp_path, monkeypatch, start_phase, motion_stopped
):
    fake = FakeBridge(read_only=False, phase=start_phase, motion_stopped=motion_stopped)
    t = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)
    monkeypatch.setattr(t, "_rpc", fake.rpc)
    monkeypatch.setattr(transport_mod.time, "sleep", lambda _s: None)

    t.connect()
    t.begin_execution()
    assert fake.phase == "following"
    assert not fake.motion_stopped
    t.park()
    assert any(p == "/set_commanding" and b == {"data": False} for p, b in fake.calls)
    assert any(p == "/stop_motion" for p, _ in fake.calls)


def test_refuses_execute_on_readonly_bridge(tmp_path, monkeypatch):
    fake = FakeBridge(read_only=True, phase="connected")
    t = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)
    monkeypatch.setattr(t, "_rpc", fake.rpc)
    t.connect()
    with pytest.raises(PermissionError, match="READ-ONLY"):
        t.begin_execution()


def test_atomic_rgbd_and_legacy_color_depth_fallback_and_wrist_fk(tmp_path, monkeypatch):
    rig = {
        "cameras": {
            "top": {"T_world_optical": np.eye(4).tolist()},
            "left_wrist": {"T_link6_optical": np.eye(4).tolist()},
            "right_wrist": {"T_link6_optical": np.eye(4).tolist()},
        },
        "robot_bases": {
            "left": np.eye(4).tolist(),
            "right": np.eye(4).tolist(),
        },
    }
    rig_path = tmp_path / "camera_rig.json"
    rig_path.write_text(json.dumps(rig), encoding="utf-8")
    contract = _sample_contract()
    contract["sensors"]["calibration_file"] = str(rig_path)

    fake_atomic = FakeBridge(atomic_rgbd=True)
    t1 = transport_mod.PiperHardwareTransport(contract, tmp_path)
    monkeypatch.setattr(t1, "_rpc", fake_atomic.rpc)
    t1.connect()
    obs1 = t1.get_observation()
    f_front = obs1.cameras["front"]
    f_lw = obs1.cameras["left_wrist"]
    assert f_front.rgb.shape == (16, 24, 3)
    assert f_front.depth_m[0, 0] == pytest.approx(0.72, abs=1e-3)
    assert np.linalg.norm(f_lw.T_world_optical[:3, 3]) > 0.20
    assert any(p == "/camera/front/rgbd" for p, _ in fake_atomic.calls)

    fake_legacy = FakeBridge(atomic_rgbd=False)
    t2 = transport_mod.PiperHardwareTransport(contract, tmp_path)
    monkeypatch.setattr(t2, "_rpc", fake_legacy.rpc)
    t2.connect()
    obs2 = t2.get_observation()
    f2 = obs2.cameras["front"]
    assert f2.depth_m[0, 0] == pytest.approx(0.72, abs=1e-3)
    assert any(p == "/camera/front/color" for p, _ in fake_legacy.calls)
    assert any(p == "/camera/front/depth" for p, _ in fake_legacy.calls)


def test_startup_from_both_zero_and_standby_and_auto_resume_ramp(tmp_path, monkeypatch):
    fake = FakeBridge(read_only=False, phase="ready")
    fake.left_q = np.deg2rad([0.0, 3.0, -3.0, 0.0, 0.0, 0.0])
    fake.right_q = np.zeros(6)
    t = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)
    monkeypatch.setattr(t, "_rpc", fake.rpc)
    monkeypatch.setattr(transport_mod.time, "sleep", lambda _s: None)

    t.connect()
    t.begin_execution()
    obs = t.get_observation()
    q_jump = obs.q_pos["right"].copy()
    q_jump[1] += 0.08
    t.send_action(
        Action(
            joint_targets={"left": obs.q_pos["left"], "right": q_jump},
            gripper_targets={"left": 0.090, "right": 0.05},
            metadata={"arm": "right", "stop_on_grip_drop_m": 0.02},
        )
    )
    traj_calls = [b for p, b in fake.calls if p == "/execute_trajectory"]
    assert len(traj_calls) == 1
    assert traj_calls[0]["side"] == "right_follower"
    assert traj_calls[0]["stop_on_grip_drop_m"] == pytest.approx(0.02)
    assert len(traj_calls[0]["waypoints"]) >= 2


def test_real_worker_clamp_advances_smoothly_under_servo_lag(tmp_path):
    """Ensure _clamp_action rate-limits from prev_cmd (not starving real PD servos at 0.32 deg)."""
    bundle = tmp_path / "bundle"
    (bundle / "policy").mkdir(parents=True)
    p = bundle / "policy" / "p.py"
    p.write_text("x = 1\n", encoding="utf-8")
    c = bundle / "task_contract.yaml"
    c.write_text(yaml.safe_dump(_sample_contract()), encoding="utf-8")
    m = {
        "run_id": "lag_test",
        "project_name": "lag",
        "policy_relpath": "policy/p.py",
        "policy_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "contract_sha256": hashlib.sha256(c.read_bytes()).hexdigest(),
        "control_hz": 50,
        "robot_max_joint_vel_rad_s": 0.28,
    }
    (bundle / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    worker = RealRobotWorker(bundle)

    # Simulate physical arm lagging behind by sitting at 0.0 while policy requests +0.30 rad
    q_meas = np.zeros(6)
    q_goal = np.array([0.30, 0.0, 0.0, 0.0, 0.0, 0.0])
    sent = []
    prev_cmd: dict[str, np.ndarray] = {}
    for k in range(20):
        obs = Observation(
            k, k * 0.02, {"left": q_meas.copy()}, {"left": np.zeros(6)}, {"left": 0.08}
        )
        act = worker._clamp_action(
            obs, Action({"left": q_goal}, {"left": 0.08}), dt=0.02, prev_cmd=prev_cmd
        )
        sent.append(float(act.joint_targets["left"][0]))
    # Rate-limited cleanly at 0.0056 rad/step up to bounded lead 0.07 rad (~4 deg), never stuck at 0.0056!
    assert sent[0] == pytest.approx(0.0056, abs=1e-6)
    assert sent[4] == pytest.approx(5 * 0.0056, abs=1e-6)
    assert sent[-1] == pytest.approx(0.07, abs=1e-6)


def test_real_robot_worker_end_to_end_with_piper_transport(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    (bundle / "policy").mkdir(parents=True)
    policy_path = bundle / "policy" / "dummy_policy.py"
    policy_path.write_text(
        "import numpy as np\n"
        "from r2s2r.policies.code_policy.interfaces import Action, PolicyBase\n"
        "class DummyPolicy(PolicyBase):\n"
        "    def __init__(self, task_info): self.n = 0\n"
        "    def reset(self, task_info): self.n = 0\n"
        "    def act(self, obs):\n"
        "        _ = obs.cameras['front']\n"
        "        self.n += 1\n"
        "        return Action(\n"
        "            joint_targets={s: obs.q_pos[s].copy() for s in ('left', 'right')},\n"
        "            gripper_targets={'left': 0.085, 'right': 0.085},\n"
        "            done=(self.n >= 2),\n"
        "        )\n",
        encoding="utf-8",
    )
    contract_path = bundle / "task_contract.yaml"
    contract_path.write_text(yaml.safe_dump(_sample_contract()), encoding="utf-8")
    manifest = {
        "run_id": "test_piper_run",
        "project_name": "piper_adapter_test",
        "policy_relpath": "policy/dummy_policy.py",
        "policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
        "contract_sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
        "control_hz": 50,
        "robot_max_joint_vel_rad_s": 0.28,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    fake = FakeBridge(read_only=False, phase="connected")

    class _FakeResp:
        def __init__(self, payload: dict):
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        _ = timeout
        path = "/" + req.full_url.split("://", 1)[1].split("/", 1)[1]
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        return _FakeResp(fake.rpc(path, body))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(_time, "sleep", lambda _s: None)

    worker = RealRobotWorker(bundle, transport_override=f"{TRANSPORT_FILE}:PiperHardwareTransport")
    if not _has_real_codec():
        orig_load = worker._load_transport

        def _patched_load():
            tr = orig_load()
            mod = sys.modules[tr.__class__.__module__]
            monkeypatch.setattr(
                mod,
                "_decode_image_b64",
                lambda b64, *, is_depth: np.frombuffer(
                    base64.b64decode(b64), dtype=np.uint16 if is_depth else np.uint8
                ).reshape((16, 24) if is_depth else (16, 24, 3)),
            )
            return tr

        monkeypatch.setattr(worker, "_load_transport", _patched_load)
    assert worker.run_check_only() == 0
    assert worker.run_execute(max_steps=4) == 0
    assert any(p == "/prepare" for p, _ in fake.calls)
    assert any(p == "/stop_motion" for p, _ in fake.calls)


def test_bridge_upsampling_and_config_helpers(tmp_path):
    cfg_file = tmp_path / "site.yaml"
    cfg_file.write_text(SITE_CONFIG_EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    cfg = bridge_mod.load_bridge_config(cfg_file)
    assert cfg["bridge"]["ros_namespace"] == "/inspatio/piper"
    assert bridge_mod.DEFAULT_NAMESPACE == "/inspatio/piper"

    dense = bridge_mod.upsample_single_arm(
        np.zeros(6),
        0.0997,
        np.array([[0.1, 0.0, 0.0, 0.0, 0.0, 0.0], [0.2, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        np.array([0.095, 0.04]),
        dt_s=0.02,
        stream_hz=100.0,
        max_gripper_m=0.089,
    )
    assert len(dense) == 4
    assert max(row[6] for row in dense) <= 0.089
    assert dense[-1][0] == pytest.approx(0.2)
    assert dense[-1][6] == pytest.approx(0.04)


def test_home_smooth_opens_grippers_first_and_respects_keep_gripper(tmp_path, monkeypatch):
    fake = FakeBridge(read_only=False, phase="fault", motion_stopped=True)
    fake.left_q = np.deg2rad([0.0, 25.0, -20.0, 0.0, 10.0, 0.0])
    fake.right_q = np.zeros(6)
    fake.left_grip = 0.045
    fake.right_grip = 0.070

    orig_rpc = fake.rpc

    def _rpc_with_ops(path, body=None, timeout_s=None):
        res = orig_rpc(path, body, timeout_s=timeout_s)
        if path == "/state":
            res["station_status"]["operations"] = ["prepare", "stop_motion"]
        if path == "/execute_bimanual_trajectory" and body:
            fake.left_q = np.asarray(body["left_waypoints"][-1], dtype=np.float64)
            fake.right_q = np.asarray(body["right_waypoints"][-1], dtype=np.float64)
            fake.left_grip = float(body["left_gripper_m"])
            fake.right_grip = float(body["right_gripper_m"])
        return res

    t = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)
    monkeypatch.setattr(t, "_rpc", _rpc_with_ops)
    monkeypatch.setattr(transport_mod.time, "sleep", lambda _s: None)

    out = t.home_smooth(max_vel_rad_s=0.15)
    bimanual = [b for p, b in fake.calls if p == "/execute_bimanual_trajectory"]
    assert len(bimanual) == 2
    # Chunk 1: hold current pose while opening both grippers to full safe max (0.088 m)
    assert np.allclose(
        bimanual[0]["left_waypoints"][0], np.deg2rad([0.0, 25.0, -20.0, 0.0, 10.0, 0.0])
    )
    assert bimanual[0]["left_gripper_m"] == pytest.approx(0.088)
    assert bimanual[0]["right_gripper_m"] == pytest.approx(0.088)
    # Chunk 2: smoothly return joints to zero while keeping grippers open
    assert np.allclose(bimanual[1]["left_waypoints"][-1], np.zeros(6))
    assert bimanual[1]["left_gripper_m"] == pytest.approx(0.088)
    assert out["left"] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Opt-in --keep-gripper preserves current gripper opening and runs a single trajectory chunk
    fake2 = FakeBridge(read_only=False, phase="ready", motion_stopped=False)
    fake2.left_q = np.deg2rad([0.0, 15.0, -10.0, 0.0, 5.0, 0.0])
    fake2.left_grip = 0.042
    fake2.right_grip = 0.068
    orig_rpc2 = fake2.rpc

    def _rpc2(path, body=None, timeout_s=None):
        res = orig_rpc2(path, body, timeout_s=timeout_s)
        if path == "/state":
            res["station_status"]["operations"] = ["prepare", "stop_motion"]
        return res

    t2 = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)
    monkeypatch.setattr(t2, "_rpc", _rpc2)
    monkeypatch.setattr(transport_mod.time, "sleep", lambda _s: None)
    t2.home_smooth(max_vel_rad_s=0.15, open_gripper_first=False)
    bimanual2 = [b for p, b in fake2.calls if p == "/execute_bimanual_trajectory"]
    assert len(bimanual2) == 1
    assert bimanual2[0]["left_gripper_m"] == pytest.approx(0.042)
    assert bimanual2[0]["right_gripper_m"] == pytest.approx(0.068)


def test_real_worker_rolls_smooth_100hz_trajectory_chunks_and_flushes_on_phase_change(
    tmp_path, monkeypatch
):
    import time as _time
    import urllib.request

    from r2s2r.code_policy.contract import sha256_file
    from r2s2r.code_policy.real_worker import RealRobotWorker

    bundle = tmp_path / "chunk_bundle"
    (bundle / "policy").mkdir(parents=True)
    contract_path = bundle / "task_contract.yaml"
    contract_path.write_text(
        yaml.safe_dump(
            {
                "project": {"name": "piper_chunk_test"},
                "robot": {
                    "name": "agilex_piper_dual",
                    "sides": ["left", "right"],
                    "max_joint_vel_rad_s": 1.2,
                    "gripper": {"min_opening_m": 0.0, "max_opening_m": 0.095},
                },
                "sensors": {"cameras": [{"role": "front"}]},
                "policy_io": {"control_hz": 50.0},
                "task": {},
                "assets": {},
                "evaluation": {"max_episode_steps": 40},
                "hardware": {"bridge_url": "http://127.0.0.1:18765"},
            }
        ),
        encoding="utf-8",
    )
    policy_path = bundle / "policy" / "ramp_policy.py"
    policy_path.write_text(
        "import numpy as np\n"
        "from r2s2r.policies.code_policy.interfaces import Action, PolicyBase\n"
        "class RampPolicy(PolicyBase):\n"
        "    def reset(self, task_info):\n"
        "        self.cmd = np.zeros(6)\n"
        "        self.speed = 0.0\n"
        "        self.goal = np.array([0.0, 0.50, 0.0, 0.0, 0.0, 0.0])\n"
        "        self.n = 0\n"
        "    def act(self, obs):\n"
        "        self.n += 1\n"
        "        rem = float(self.goal[1] - self.cmd[1])\n"
        "        if rem > 1e-4:\n"
        "            self.speed = min(0.022, self.speed + 0.004, rem)\n"
        "            self.cmd[1] += self.speed\n"
        "            return Action(\n"
        "                joint_targets={'left': self.cmd.copy(), 'right': np.zeros(6)},\n"
        "                gripper_targets={'left': 0.088, 'right': 0.088},\n"
        "                metadata={'phase': 'transit', 'arm': 'left'},\n"
        "            )\n"
        "        return Action(\n"
        "            joint_targets={'left': self.goal.copy(), 'right': np.zeros(6)},\n"
        "            gripper_targets={'left': 0.088, 'right': 0.088},\n"
        "            done=True,\n"
        "            metadata={'phase': 'done', 'arm': 'left'},\n"
        "        )\n"
        "def build_policy(task_info):\n"
        "    p = RampPolicy(); p.reset(task_info); return p\n",
        encoding="utf-8",
    )
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                "project_name": "piper_chunk_test",
                "policy_relpath": "policy/ramp_policy.py",
                "policy_sha256": sha256_file(policy_path),
                "contract_sha256": sha256_file(contract_path),
                "hardware_transport": "",
                "robot_max_joint_vel_rad_s": 1.2,
                "control_hz": 50.0,
            }
        ),
        encoding="utf-8",
    )

    fake = FakeBridge(read_only=False, phase="ready")
    fake.left_q = np.zeros(6)
    fake.right_q = np.zeros(6)
    orig_rpc = fake.rpc

    def _rpc_track(path, body=None, timeout_s=None):
        res = orig_rpc(path, body, timeout_s=timeout_s)
        if path == "/execute_trajectory" and body:
            fake.left_q = np.asarray(body["waypoints"][-1], dtype=np.float64)
        return res

    class _FakeResp:
        def __init__(self, payload):
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        _ = timeout
        path = "/" + req.full_url.split("://", 1)[1].split("/", 1)[1]
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        return _FakeResp(_rpc_track(path, body))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(_time, "sleep", lambda _s: None)

    worker = RealRobotWorker(bundle, transport_override=f"{TRANSPORT_FILE}:PiperHardwareTransport")
    assert worker.run_execute(max_steps=40) == 0
    traj_calls = [b for p, b in fake.calls if p == "/execute_trajectory"]
    assert len(traj_calls) == 1, (
        f"Expected entire smooth 0.50 rad ramp in 1 chunk, got {len(traj_calls)}"
    )
    assert len(traj_calls[0]["waypoints"]) > 20
    assert traj_calls[0]["stream_hz"] == 100.0
    assert isinstance(traj_calls[0]["gripper_m"], list)
    assert len(traj_calls[0]["gripper_m"]) == len(traj_calls[0]["waypoints"])
    assert fake.left_q[1] == pytest.approx(0.50, abs=1e-3)


def test_real_worker_rolls_long_chunks_for_an_arm_with_a_low_speed_cap(tmp_path, monkeypatch):
    """PiPER is capped at 0.28 rad/s, 0.0056 rad per 50 Hz tick. Cruise used to mean 0.012 rad per
    tick, which that arm never reaches: every chunk stayed at 15 ticks and the arm paused about
    three times a second."""
    from r2s2r.code_policy.contract import sha256_file

    bundle = tmp_path / "slow_arm_bundle"
    (bundle / "policy").mkdir(parents=True)
    contract_path = bundle / "task_contract.yaml"
    contract_path.write_text(
        yaml.safe_dump(
            {
                "project": {"name": "piper_slow_cruise_test"},
                "robot": {
                    "name": "agilex_piper_dual",
                    "sides": ["left", "right"],
                    "max_joint_vel_rad_s": 0.28,
                    "gripper": {"min_opening_m": 0.0, "max_opening_m": 0.095},
                },
                "sensors": {"cameras": [{"role": "front"}]},
                "policy_io": {"control_hz": 50.0},
                "task": {},
                "assets": {},
                "evaluation": {"max_episode_steps": 120},
                "hardware": {"bridge_url": "http://127.0.0.1:18765"},
            }
        ),
        encoding="utf-8",
    )
    policy_path = bundle / "policy" / "slow_ramp_policy.py"
    policy_path.write_text(
        "import numpy as np\n"
        "from r2s2r.policies.code_policy.interfaces import Action, PolicyBase\n"
        "class SlowRampPolicy(PolicyBase):\n"
        "    def reset(self, task_info):\n"
        "        self.cmd = np.zeros(6)\n"
        "        self.speed = 0.0\n"
        "        self.goal = np.array([0.0, 0.40, 0.0, 0.0, 0.0, 0.0])\n"
        "    def act(self, obs):\n"
        "        rem = float(self.goal[1] - self.cmd[1])\n"
        "        if rem > 1e-4:\n"
        "            self.speed = min(0.005, self.speed + 0.001, rem)\n"
        "            self.cmd[1] += self.speed\n"
        "            return Action(\n"
        "                joint_targets={'left': self.cmd.copy(), 'right': np.zeros(6)},\n"
        "                gripper_targets={'left': 0.088, 'right': 0.088},\n"
        "                metadata={'phase': 'transit', 'arm': 'left'},\n"
        "            )\n"
        "        return Action(\n"
        "            joint_targets={'left': self.goal.copy(), 'right': np.zeros(6)},\n"
        "            gripper_targets={'left': 0.088, 'right': 0.088},\n"
        "            done=True,\n"
        "            metadata={'phase': 'done', 'arm': 'left'},\n"
        "        )\n"
        "def build_policy(task_info):\n"
        "    p = SlowRampPolicy(); p.reset(task_info); return p\n",
        encoding="utf-8",
    )
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                "project_name": "piper_slow_cruise_test",
                "policy_relpath": "policy/slow_ramp_policy.py",
                "policy_sha256": sha256_file(policy_path),
                "contract_sha256": sha256_file(contract_path),
                "hardware_transport": "",
                "robot_max_joint_vel_rad_s": 0.28,
                "control_hz": 50.0,
            }
        ),
        encoding="utf-8",
    )

    fake = FakeBridge(read_only=False, phase="ready")
    fake.left_q = np.zeros(6)
    fake.right_q = np.zeros(6)
    orig_rpc = fake.rpc

    def _rpc_track(path, body=None, timeout_s=None):
        res = orig_rpc(path, body, timeout_s=timeout_s)
        if path == "/execute_trajectory" and body:
            fake.left_q = np.asarray(body["waypoints"][-1], dtype=np.float64)
        return res

    class _FakeResp:
        def __init__(self, payload):
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        _ = timeout
        path = "/" + req.full_url.split("://", 1)[1].split("/", 1)[1]
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        return _FakeResp(_rpc_track(path, body))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(_time, "sleep", lambda _s: None)

    worker = RealRobotWorker(bundle, transport_override=f"{TRANSPORT_FILE}:PiperHardwareTransport")
    assert worker.run_execute(max_steps=120) == 0
    chunk_lengths = [len(b["waypoints"]) for p, b in fake.calls if p == "/execute_trajectory"]
    # About 82 ticks of motion at 0.25 rad/s: one 1.0 s chunk and the rest, not six 0.3 s chunks.
    assert max(chunk_lengths) == 50
    assert len(chunk_lengths) <= 3
    assert fake.left_q[1] == pytest.approx(0.40, abs=1e-3)


def test_real_worker_no_phantom_chunk_on_clamped_gripper_or_steady_state_droop(
    tmp_path, monkeypatch
):
    """Reproduces the exact 0.6 deg droop + 87.6 mm vs 90.0 mm gripper ceiling bug."""
    import time as _time
    import urllib.request

    from r2s2r.code_policy.contract import sha256_file
    from r2s2r.code_policy.real_worker import RealRobotWorker

    bundle = tmp_path / "droop_bundle"
    (bundle / "policy").mkdir(parents=True)
    contract_path = bundle / "task_contract.yaml"
    contract_path.write_text(
        yaml.safe_dump(
            {
                "project": {"name": "piper_droop_test"},
                "robot": {
                    "name": "agilex_piper_dual",
                    "sides": ["left", "right"],
                    "max_joint_vel_rad_s": 1.2,
                    "gripper": {"min_opening_m": 0.0, "max_opening_m": 0.095},
                },
                "sensors": {"cameras": [{"role": "front"}]},
                "policy_io": {"control_hz": 50.0},
                "task": {},
                "assets": {},
                "evaluation": {"max_episode_steps": 20},
                "hardware": {"bridge_url": "http://127.0.0.1:18765"},
            }
        ),
        encoding="utf-8",
    )
    policy_path = bundle / "policy" / "settle_policy.py"
    policy_path.write_text(
        "import numpy as np\n"
        "from r2s2r.policies.code_policy.interfaces import Action, PolicyBase\n"
        "class SettlePolicy(PolicyBase):\n"
        "    def reset(self, task_info):\n"
        "        self.goal = np.array([0.0, 0.50, 0.0, 0.0, 0.0, 0.0])\n"
        "        self.settled = 0\n"
        "    def act(self, obs):\n"
        "        vel = float(np.max(np.abs(obs.q_vel['left'])))\n"
        "        if vel < 0.03:\n"
        "            self.settled += 1\n"
        "        else:\n"
        "            self.settled = 0\n"
        "        return Action(\n"
        "            joint_targets={'left': self.goal.copy(), 'right': np.zeros(6)},\n"
        "            gripper_targets={'left': 0.090, 'right': 0.090},\n"
        "            done=(self.settled >= 3),\n"
        "            metadata={'phase': 'descend', 'arm': 'left'},\n"
        "        )\n"
        "def build_policy(task_info):\n"
        "    p = SettlePolicy(); p.reset(task_info); return p\n",
        encoding="utf-8",
    )
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                "project_name": "piper_droop_test",
                "policy_relpath": "policy/settle_policy.py",
                "policy_sha256": sha256_file(policy_path),
                "contract_sha256": sha256_file(contract_path),
                "hardware_transport": "",
                "robot_max_joint_vel_rad_s": 1.2,
                "control_hz": 50.0,
            }
        ),
        encoding="utf-8",
    )

    fake = FakeBridge(read_only=False, phase="ready")
    # Simulate 0.6 deg steady-state gravity droop + 87.6 mm hardware gripper ceiling
    fake.left_q = np.array([0.0, 0.50 - np.deg2rad(0.6), 0.0, 0.0, 0.0, 0.0])
    fake.right_q = np.zeros(6)
    fake.left_grip = 0.0876
    fake.right_grip = 0.0877

    class _FakeResp:
        def __init__(self, payload):
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        _ = timeout
        path = "/" + req.full_url.split("://", 1)[1].split("/", 1)[1]
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        return _FakeResp(fake.rpc(path, body))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(_time, "sleep", lambda _s: None)

    worker = RealRobotWorker(bundle, transport_override=f"{TRANSPORT_FILE}:PiperHardwareTransport")
    assert worker.run_execute(max_steps=20) == 0
    # Must settle cleanly in <= 5 steps (NOT spin all 20 steps via phantom k=1 fake velocity!)
    cmd_calls = [b for p, b in fake.calls if p == "/command"]
    assert len(cmd_calls) <= 13  # 8 begin_execution holds + <= 5 control steps


# --- Real hardware only through the station's ROS 2 safety node -------------------------------

NS = "/inspatio/piper"
SAFETY = (bridge_mod.SAFETY_NODE_NAME, NS)
NODE_STATUS = {"backend": "socketcan", "operations": ["connect", "prepare", "start_command"]}
MOTION_PATHS = (
    "/prepare",
    "/home_all",
    "/set_commanding",
    "/command",
    "/execute_trajectory",
    "/execute_bimanual_trajectory",
)


def _readers(*extra):
    return {side: [SAFETY, *extra] for side in bridge_mod.FOLLOWER_SIDES}


def test_safety_node_name_matches_the_station_node():
    node_src = (REPO_ROOT / "src/r2s2r/hardware/piper/ros2/node.py").read_text(encoding="utf-8")
    assert f'"{bridge_mod.SAFETY_NODE_NAME}"' in node_src
    assert transport_mod.SAFETY_NODE_NAME == bridge_mod.SAFETY_NODE_NAME
    assert f'"{bridge_mod.MONOTONIC_FRAME}' in node_src.replace("MONOTONIC_FRAME = ", "")


@pytest.mark.parametrize("backend", ["sim", "socketcan"])
def test_guard_accepts_the_station_safety_node(backend):
    guard = bridge_mod.station_guard(NS + "/", {**NODE_STATUS, "backend": backend}, _readers())
    assert guard == {"ok": True, "reason": "", "backend": backend}


@pytest.mark.parametrize(
    ("status", "readers", "reason"),
    [
        (None, _readers(), "not running"),
        ({"phase": "connected"}, _readers(), "does not come from"),
        ({**NODE_STATUS, "backend": "piper_sdk"}, _readers(), "does not come from"),
        ({**NODE_STATUS, "operations": ["connect"]}, _readers(), "policy control"),
        (NODE_STATUS, {"left_follower": [SAFETY]}, "does not read /inspatio/piper/right_follower"),
        (NODE_STATUS, _readers(("piper_ctrl_single_node", "/")), "also read by /piper_ctrl"),
        (
            NODE_STATUS,
            {s: [(bridge_mod.SAFETY_NODE_NAME, "/other")] for s in bridge_mod.FOLLOWER_SIDES},
            "also read by /other/inspatio_piper_adapter",
        ),
    ],
)
def test_guard_refuses_anything_but_the_safety_node(status, readers, reason):
    guard = bridge_mod.station_guard(NS, status, readers)
    assert guard["ok"] is False and reason in guard["reason"]


def test_bridge_safety_error_is_an_http_403_permission_error():
    assert issubclass(bridge_mod.UnprotectedHardwareError, PermissionError)
    assert issubclass(transport_mod.UnprotectedHardwareError, PermissionError)


@pytest.mark.parametrize(
    ("guard", "reason"),
    [
        ({"ok": False, "reason": "/inspatio/piper/left_follower/command is also read by /x"}, "/x"),
        ("absent", "does not report station_guard"),
    ],
)
def test_transport_refuses_real_hardware_without_the_safety_node(
    tmp_path, monkeypatch, guard, reason
):
    fake = FakeBridge(read_only=False, phase="connected", guard=guard)
    t = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)
    monkeypatch.setattr(t, "_rpc", fake.rpc)
    monkeypatch.setattr(transport_mod.time, "sleep", lambda _s: None)
    t.connect()
    t.get_observation()  # reading stays allowed
    with pytest.raises(transport_mod.UnprotectedHardwareError, match=f"SAFETY.*{reason}"):
        t.begin_execution()
    with pytest.raises(transport_mod.UnprotectedHardwareError):
        t.home_smooth()
    assert not [p for p, _ in fake.calls if p in MOTION_PATHS]


def test_transport_refuses_a_bridge_without_station_status(tmp_path, monkeypatch):
    fake = FakeBridge(read_only=False, phase="connected", station=False)
    t = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)
    monkeypatch.setattr(t, "_rpc", fake.rpc)
    monkeypatch.setattr(transport_mod.time, "sleep", lambda _s: None)
    with pytest.raises(transport_mod.UnprotectedHardwareError, match="no station status"):
        t.begin_execution()
    assert not [p for p, _ in fake.calls if p in MOTION_PATHS]


def test_real_worker_closes_the_gripper_on_real_jaw_readings(tmp_path, monkeypatch):
    """A gripper gate decides the clamp from the encoder, so closing ticks reach the robot one at a
    time. Rolled into a chunk on a frozen reading, the gate saw no jaw motion, reported a clamp
    after its 0.22 s hold while the jaws were still wide open, and the squeeze went out with it."""
    from r2s2r.code_policy.contract import sha256_file

    object_m, jaw_speed_m_s, hold_s = 0.060, 0.10, 0.22
    bundle = tmp_path / "close_bundle"
    (bundle / "policy").mkdir(parents=True)
    contract_path = bundle / "task_contract.yaml"
    contract_path.write_text(
        yaml.safe_dump(
            {
                "project": {"name": "piper_close_test"},
                "robot": {
                    "name": "agilex_piper_dual",
                    "sides": ["left", "right"],
                    "max_joint_vel_rad_s": 1.2,
                    "gripper": {"min_opening_m": 0.0, "max_opening_m": 0.095},
                },
                "sensors": {"cameras": [{"role": "front"}]},
                "policy_io": {"control_hz": 50.0},
                "task": {},
                "assets": {},
                "evaluation": {"max_episode_steps": 120},
                "hardware": {"bridge_url": "http://127.0.0.1:18765"},
            }
        ),
        encoding="utf-8",
    )
    # Close with a gripper gate (as the retail policy does), then squeeze at 0 mm for a few ticks. The
    # closing ramp ends at 5 mm, so the first 0 mm command is the squeeze, and like the retail
    # policy's ramp to 0 mm it runs longer than the 0.22 s preload hold.
    policy_path = bundle / "policy" / "close_policy.py"
    policy_path.write_text(
        "import numpy as np\n"
        "from r2s2r.policies.code_policy.classical import GripperGateConfig, PhysicalGripperGate\n"
        "from r2s2r.policies.code_policy.interfaces import Action, PolicyBase\n"
        "class ClosePolicy(PolicyBase):\n"
        "    def reset(self, task_info):\n"
        "        self.gate = PhysicalGripperGate(GripperGateConfig.from_contract(task_info['robot']))\n"
        "        self.phase, self.started, self.squeezed = 'close', False, 0\n"
        "    def act(self, obs):\n"
        "        g, now, done = float(obs.gripper_pos['left']), float(obs.sim_time_s), False\n"
        "        if self.phase == 'close':\n"
        "            if not self.started:\n"
        "                self.gate.begin_close('left', g, now)\n"
        "                self.started = True\n"
        "            grip, closed, _ = self.gate.step_close('left', g, now, 0.02, target_m=0.005)\n"
        "            phase = 'close'\n"
        "            if closed:\n"
        "                self.phase = 'squeeze'\n"
        "        else:\n"
        "            grip, phase = 0.0, 'squeeze'\n"
        "            self.squeezed += 1\n"
        "            done = self.squeezed >= 5\n"
        "        return Action(\n"
        "            joint_targets={'left': np.zeros(6), 'right': np.zeros(6)},\n"
        "            gripper_targets={'left': grip, 'right': 0.088},\n"
        "            done=done,\n"
        "            metadata={'phase': phase, 'arm': 'left'},\n"
        "        )\n"
        "def build_policy(task_info):\n"
        "    p = ClosePolicy(); p.reset(task_info); return p\n",
        encoding="utf-8",
    )
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                "project_name": "piper_close_test",
                "policy_relpath": "policy/close_policy.py",
                "policy_sha256": sha256_file(policy_path),
                "contract_sha256": sha256_file(contract_path),
                "hardware_transport": "",
                "robot_max_joint_vel_rad_s": 1.2,
                "control_hz": 50.0,
            }
        ),
        encoding="utf-8",
    )

    fake = FakeBridge(read_only=False, phase="ready")
    fake.left_grip = fake.right_grip = 0.088
    clock = {"now": 1000.0, "stalled_at": None, "squeeze": None}

    def jaw_toward(target_m: float, seconds: float) -> None:
        """The jaw moves at a finite speed and stops on the object."""
        step = jaw_speed_m_s * seconds
        g = fake.left_grip
        g = max(target_m, g - step) if target_m < g else min(target_m, g + step)
        fake.left_grip = max(object_m, g)
        if fake.left_grip <= object_m + 1e-9 and clock["stalled_at"] is None:
            clock["stalled_at"] = clock["now"]

    def note_squeeze(commands) -> None:
        if clock["squeeze"] is None and any(float(c) <= 1e-9 for c in commands):
            clock["squeeze"] = (clock["now"], fake.left_grip, clock["stalled_at"])

    orig_rpc = fake.rpc

    def _rpc(path, body=None, timeout_s=None):
        if path == "/command" and body and "left_follower" in body:
            command = float(body["left_follower"]["gripper_m"])
            note_squeeze([command])
            jaw_toward(command, 0.02)
        elif body and (
            (path == "/execute_trajectory" and body.get("side") == "left_follower")
            or path == "/execute_bimanual_trajectory"
        ):
            commands = body.get("gripper_m", body.get("left_gripper_m"))
            commands = commands if isinstance(commands, list) else [commands]
            note_squeeze(commands)  # the whole chunk is sent before the jaw moves
            for command in commands:  # one waypoint per control period
                jaw_toward(float(command), float(body["dt_s"]))
                clock["now"] += float(body["dt_s"])
        return orig_rpc(path, body, timeout_s=timeout_s)

    class _FakeResp:
        def __init__(self, payload):
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        _ = timeout
        path = "/" + req.full_url.split("://", 1)[1].split("/", 1)[1]
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        return _FakeResp(_rpc(path, body))

    def _sleep(seconds):
        clock["now"] += max(0.0, float(seconds))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(_time, "sleep", _sleep)
    monkeypatch.setattr(_time, "monotonic", lambda: clock["now"])

    worker = RealRobotWorker(bundle, transport_override=f"{TRANSPORT_FILE}:PiperHardwareTransport")
    assert worker.run_execute(max_steps=120) == 0
    assert clock["squeeze"] is not None, "the squeeze never reached the robot"
    sent_at, jaw_at_squeeze, stalled_at = clock["squeeze"]
    # The squeeze goes out only after the jaw has stopped on the object and held the preload
    assert jaw_at_squeeze == pytest.approx(object_m, abs=1e-6), jaw_at_squeeze
    assert stalled_at is not None and sent_at - stalled_at >= hold_s - 0.03


def _executing_transport(tmp_path, monkeypatch, fake, rpc=None):
    t = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)
    monkeypatch.setattr(t, "_rpc", rpc or fake.rpc)
    monkeypatch.setattr(transport_mod.time, "sleep", lambda _s: None)
    t.connect()
    t.begin_execution()
    return t


@pytest.mark.parametrize("failure", ["unreachable", "refused"])
def test_a_stop_that_was_not_confirmed_is_reported_and_sent_again(
    tmp_path, monkeypatch, capsys, failure
):
    fake = FakeBridge()
    stops = []

    def rpc(path, body=None, *, timeout_s=None):
        if path == "/stop_motion":
            stops.append(path)
            if len(stops) == 1:
                if failure == "unreachable":
                    raise RuntimeError("Bridge unreachable")
                return {"ok": False, "error": "stop_motion timed out"}
        return fake.rpc(path, body, timeout_s=timeout_s)

    t = _executing_transport(tmp_path, monkeypatch, fake, rpc)
    t.stop_motion()
    message = capsys.readouterr().err
    assert "NOT confirmed" in message and "E-stop" in message
    with pytest.raises(PermissionError):  # and nothing more is sent in the meantime
        t.send_action(Action(joint_targets={"left": np.zeros(6)}, gripper_targets={}))

    t.disconnect()
    assert len(stops) == 2
    assert capsys.readouterr().err == ""


def test_a_confirmed_stop_is_not_repeated(tmp_path, monkeypatch, capsys):
    fake = FakeBridge()
    t = _executing_transport(tmp_path, monkeypatch, fake)
    t.park()
    t.disconnect()
    assert [p for p, _ in fake.calls].count("/stop_motion") == 1
    assert capsys.readouterr().err == ""


def test_a_stop_during_bringup_is_repeated_once_policy_control_was_enabled(tmp_path, monkeypatch):
    fake = FakeBridge(phase="connected")
    t = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)

    def rpc(path, body=None, *, timeout_s=None):
        reply = fake.rpc(path, body, timeout_s=timeout_s)
        if path == "/prepare":
            t.stop_motion()  # Ctrl+C here; bringup then goes on to enable policy control
        return reply

    monkeypatch.setattr(t, "_rpc", rpc)
    monkeypatch.setattr(transport_mod.time, "sleep", lambda _s: None)
    t.connect()
    t.begin_execution()
    t.disconnect()
    paths = [p for p, _ in fake.calls]
    assert "/command" not in paths
    assert "/stop_motion" in paths[paths.index("/set_commanding") :]


def test_stopping_during_home_all_stops_the_arms(tmp_path, monkeypatch):
    """/home_all runs on the station: the arms keep moving unless the stop is sent."""
    fake = FakeBridge(phase="ready")
    fake.left_grip = fake.right_grip = 0.088  # already open: homing starts straight away
    t = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)

    def rpc(path, body=None, *, timeout_s=None):
        if path == "/home_all":
            fake.calls.append((path, body))
            fake.phase = "homing"
            return {"ok": True}
        return fake.rpc(path, body, timeout_s=timeout_s)

    def ctrl_c(_seconds):
        if fake.phase == "homing":
            t.stop_motion()  # what the signal handlers of --home do
            raise SystemExit(130)

    monkeypatch.setattr(t, "_rpc", rpc)
    monkeypatch.setattr(transport_mod.time, "sleep", ctrl_c)
    with pytest.raises(SystemExit):
        t.home_smooth()
    paths = [p for p, _ in fake.calls]
    assert "/stop_motion" in paths[paths.index("/home_all") :]


def test_a_finished_home_all_is_not_followed_by_a_stop(tmp_path, monkeypatch):
    fake = FakeBridge(phase="ready")
    fake.left_grip = fake.right_grip = 0.088
    t = transport_mod.PiperHardwareTransport(_sample_contract(), tmp_path)

    def rpc(path, body=None, *, timeout_s=None):
        if path == "/home_all":
            return {"ok": True}
        return fake.rpc(path, body, timeout_s=timeout_s)

    monkeypatch.setattr(t, "_rpc", rpc)
    monkeypatch.setattr(transport_mod.time, "sleep", lambda _s: None)
    t.connect()
    t.home_smooth()
    t.disconnect()
    assert "/stop_motion" not in [p for p, _ in fake.calls]  # the station is not left latched


@pytest.mark.parametrize("interrupted_call", [1, 4])
def test_real_worker_sends_nothing_after_a_signal(tmp_path, monkeypatch, interrupted_call):
    """A signal while a chunk is being planned: the planned part must not go to the robot,
    whatever transport is used."""
    import os
    import signal

    from r2s2r.code_policy.contract import sha256_file

    bundle = tmp_path / "bundle"
    (bundle / "policy").mkdir(parents=True)
    contract_path = bundle / "task_contract.yaml"
    contract_path.write_text(yaml.safe_dump(_sample_contract()), encoding="utf-8")
    policy_path = bundle / "policy" / "policy.py"
    policy_path.write_text(
        "from r2s2r.policies.code_policy.interfaces import PolicyBase\n"
        "class P(PolicyBase):\n"
        "    def reset(self, task_info): pass\n"
        "    def act(self, obs): raise NotImplementedError\n",
        encoding="utf-8",
    )
    manifest = {
        "run_id": "signal",
        "project_name": "signal",
        "policy_relpath": "policy/policy.py",
        "policy_sha256": sha256_file(policy_path),
        "contract_sha256": sha256_file(contract_path),
        "control_hz": 50,
        "robot_max_joint_vel_rad_s": 0.28,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    class Transport:
        supports_trajectory_chunks = True

        def __init__(self):
            self.calls = []

        def get_observation(self):
            zeros = {s: np.zeros(6) for s in ("left", "right")}
            return Observation(
                step=0,
                sim_time_s=0.0,
                q_pos=zeros,
                q_vel=zeros,
                gripper_pos={"left": 0.08, "right": 0.08},
                cameras={},
            )

        def __getattr__(self, name):
            if name == "begin_execution":
                raise AttributeError(name)
            return lambda *_args: self.calls.append(name)

    class Policy:
        calls = 0

        def reset(self, _task_info):
            return None

        def close(self):
            return None

        def act(self, _obs):
            self.calls += 1
            if self.calls == interrupted_call:
                os.kill(os.getpid(), signal.SIGINT)
            target = np.full(6, 0.005 * self.calls)
            return Action(
                joint_targets={"left": target, "right": target},
                gripper_targets={},
                metadata={"phase": "move"},
            )

    transport = Transport()
    worker = RealRobotWorker(bundle)
    monkeypatch.setattr(worker, "_load_transport", lambda: transport)
    monkeypatch.setattr(worker, "_load_policy", lambda _info: Policy())
    assert worker.run_execute(max_steps=40) == 130
    assert transport.calls == ["connect", "stop_motion", "disconnect"]
