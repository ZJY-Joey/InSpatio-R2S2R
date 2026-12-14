"""Minimal, battle-tested HardwareTransport for AgileX Piper dual-arm stations.

Design principles (matching proven real-hardware Piper runs):
- Pragmatic and tolerant: clamps outbound gripper commands safely (`<= 0.088 m`)
  without rejecting real full-open encoder readings (`~99.7 mm`), and starts
  smoothly from any safe measured arm pose (`[0,0,0,0,0,0]` or `[0,3,-3,0,0,0]`).
- Fast and simple: wraps RGB-D fetches in `LazyCameraMap` so trajectory-following
  steps do zero HTTP image decodes; uses atomic `/camera/<role>/rgbd` when
  available and falls back cleanly to `/color` + `/depth`.
- One-command bringup: `begin_execution()` automatically handles station
  `motion_stopped` unlatch, `connected`/`ready` -> `/prepare` -> `/set_commanding`,
  and a brief measured-pose hold to join the following loop cleanly.
- Zero coupling to any specific policy file: built-in pure-NumPy Piper 6-DOF FK
  computes wrist-camera `T_world_optical` directly from `camera_rig.json`.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from r2s2r.policies.code_policy.interfaces import (
    Action,
    CameraFrame,
    HardwareTransport,
    LazyCameraMap,
    Observation,
)

SIDES = ("left", "right")
DEFAULT_CAMERAS = ("front", "left_wrist", "right_wrist")
SAFETY_NODE_NAME = "inspatio_piper_adapter"  # the PiPER station's ROS 2 safety node


class UnprotectedHardwareError(PermissionError):
    """Commands would reach real hardware without the PiPER station's ROS 2 safety node."""


# Official AgileX Piper 6-DOF joint limits (rad) and standard link chain (meters, wxyz quats).
PIPER_JOINT_LIMITS_RAD = np.radians(
    np.array(
        [
            [-150.0, 150.0],
            [0.0, 180.0],
            [-170.0, 0.0],
            [-100.0, 100.0],
            [-70.0, 70.0],
            [-120.0, 120.0],
        ],
        dtype=np.float64,
    )
)

_PIPER_LINK_ORIGINS = np.array(
    [
        [0.0, 0.0, 0.123],
        [0.0, 0.0, 0.0],
        [0.28503, 0.0, 0.0],
        [-0.02198, -0.25075, 0.0],
        [0.0, 0.0, 0.0],
        [0.000088259, -0.091, 0.0],
    ],
    dtype=np.float64,
)

_PIPER_LINK_QUATS_WXYZ = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [-0.047971, 0.0479709, 0.705478, 0.705478],
        [0.624016, 0.0, 0.0, -0.781412],
        [0.707107, 0.707107, 0.0, 0.0],
        [0.707107, -0.707107, 0.0, 0.0],
        [0.707107, 0.707107, 0.0, 0.0],
    ],
    dtype=np.float64,
)


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n > 0.0:
        w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


_PIPER_FIXED_ROTS = [_quat_wxyz_to_mat(q) for q in _PIPER_LINK_QUATS_WXYZ]


def piper_link6_fk(world_from_base: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Compute world-to-link6 4x4 homogeneous transform for one AgileX Piper arm."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(6)
    pos = np.asarray(world_from_base[:3, 3], dtype=np.float64).copy()
    rot = np.asarray(world_from_base[:3, :3], dtype=np.float64).copy()
    for d, fixed_r, angle in zip(_PIPER_LINK_ORIGINS, _PIPER_FIXED_ROTS, q_arr):
        pos = pos + rot @ d
        rot = rot @ fixed_r
        c, s = float(np.cos(angle)), float(np.sin(angle))
        rot = rot @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = pos
    return T


def _decode_image_b64(b64_text: str, *, is_depth: bool) -> np.ndarray:
    raw = base64.b64decode(b64_text)
    try:
        import cv2

        arr = np.frombuffer(raw, dtype=np.uint8)
        if is_depth:
            img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError("Failed to decode 16-bit depth PNG")
            return img
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Failed to decode color JPEG")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        try:
            import io

            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Decoding RGB-D frames from piper_ros2_bridge requires opencv-python (cv2) or Pillow (PIL)."
            ) from exc

        pil_img = Image.open(io.BytesIO(raw))
        return np.asarray(pil_img if is_depth else pil_img.convert("RGB"))


class PiperHardwareTransport(HardwareTransport):
    """Pragmatic HTTP HardwareTransport talking to `code_policy_bridge.py` (localhost or SSH tunnel)."""

    supports_trajectory_chunks: bool = True

    def __init__(
        self,
        contract: dict[str, Any],
        bundle_dir: Path | str,
        *,
        base_url: str | None = None,
        site_config: str | Path | None = None,
        timeout_s: float = 4.0,
    ) -> None:
        self.contract = contract or {}
        self.bundle_dir = Path(bundle_dir).resolve()
        self.timeout_s = float(timeout_s)

        cfg = self._load_site_config(site_config)
        b_cfg = cfg.get("bridge", {})
        t_cfg = cfg.get("transport", {})
        hw_cfg = self.contract.get("hardware", {})
        robot_cfg = self.contract.get("robot", {})
        grip_cfg = robot_cfg.get("gripper", {})

        default_url = f"http://{b_cfg.get('host', '127.0.0.1')}:{int(b_cfg.get('port', 18765))}"
        self.base_url = (
            base_url
            or os.environ.get("PIPER_BRIDGE_URL")
            or t_cfg.get("bridge_url")
            or hw_cfg.get("bridge_url")
            or default_url
        ).rstrip("/")

        self.control_hz = float(self.contract.get("policy_io", {}).get("control_hz", 50.0))
        self.dt_s = 1.0 / max(1.0, self.control_hz)
        self.max_joint_vel_rad_s = float(
            t_cfg.get("max_joint_vel_rad_s", robot_cfg.get("max_joint_vel_rad_s", 0.28))
        )
        self.command_max_opening_m = min(
            0.089,
            float(
                t_cfg.get(
                    "command_max_opening_m", min(0.088, float(grip_cfg.get("max_opening_m", 0.088)))
                )
            ),
        )
        self.encoder_max_opening_m = float(
            t_cfg.get("encoder_max_opening_m", grip_cfg.get("encoder_max_opening_m", 0.105))
        )
        self.resume_ramp_threshold_rad = float(t_cfg.get("resume_ramp_threshold_rad", 0.045))
        self.auto_home_on_standby = bool(t_cfg.get("auto_home_on_standby", False))

        self.camera_roles: tuple[str, ...] = (
            tuple(
                cam["role"]
                for cam in self.contract.get("sensors", {}).get("cameras", [])
                if isinstance(cam, dict) and "role" in cam
            )
            or DEFAULT_CAMERAS
        )
        self.camera_rig = self._load_camera_rig(t_cfg.get("camera_rig_path"))

        self._connected = False
        self._executing = False
        self._homing = False  # /home_all runs on the station, outside an execution
        self._stopped = False
        self._stop_confirmed = False
        self._read_only = True
        self._has_ros_station = False
        self._atomic_rgbd_supported: bool | None = None
        self._step = 0
        self._started_m = 0.0
        self._prev_q: dict[str, np.ndarray] | None = None
        self._prev_t: float | None = None
        self._last_q: dict[str, np.ndarray] = {}
        self._last_grip: dict[str, float] = {}
        self._drop_streak: dict[str, int] = dict.fromkeys(SIDES, 0)

    def _load_site_config(self, explicit_path: str | Path | None) -> dict[str, Any]:
        candidates = [
            explicit_path,
            os.environ.get("PIPER_SITE_CONFIG"),
            self.contract.get("hardware", {}).get("site_config"),
            self.bundle_dir / "piper_site_config.yaml",
            Path(__file__).resolve().parents[1] / "assets" / "piper" / "config.yaml",
        ]
        for cand in candidates:
            if not cand:
                continue
            p = Path(cand).expanduser()
            if not p.is_absolute():
                p = (self.bundle_dir / p).resolve()
            if p.is_file():
                import yaml

                data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                if isinstance(data, dict):
                    return data
        return {}

    def _load_camera_rig(self, explicit_path: str | None) -> dict[str, Any]:
        candidates = [
            explicit_path,
            os.environ.get("PIPER_CAMERA_RIG"),
            self.contract.get("sensors", {}).get("calibration_file"),
            self.contract.get("assets", {}).get("camera_calibration"),
            "camera_rig.json",
            "../camera_rig.json",
            "assets/config/camera_rig.json",
            "../assets/config/camera_rig.json",
            "../../assets/config/camera_rig.json",
        ]
        for cand in candidates:
            if not cand:
                continue
            p = Path(cand).expanduser()
            if not p.is_absolute():
                p = (self.bundle_dir / p).resolve()
            if p.is_file():
                try:
                    return json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    continue
        return {}

    def _rpc(
        self, path: str, body: dict[str, Any] | None = None, *, timeout_s: float | None = None
    ) -> dict[str, Any]:
        data = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Bridge {path} returned HTTP {exc.code}: {detail}") from exc
        except OSError as exc:
            raise RuntimeError(f"Bridge unreachable at {self.base_url}{path}: {exc}") from exc

    def connect(self) -> None:
        health = self._rpc("/health")
        if health.get("ok") is False:
            raise RuntimeError(f"Bridge /health not OK: {health}")
        if health.get("station_phase") == "disconnected":
            # Read-only telemetry connect (always permitted, zero arm motion).
            self._rpc("/connect", {})
        # Allow a brief cold-start settle window for ROS 2 arm states if bridge just started.
        deadline = time.monotonic() + 5.0
        while (
            set(health.get("arms_seen", ())) < {"left_follower", "right_follower"}
            and time.monotonic() < deadline
        ):
            if not health.get("has_status") and not health.get("arms_seen"):
                break
            time.sleep(0.1)
            health = self._rpc("/health")
        self._read_only = bool(health.get("read_only", True))
        self._has_ros_station = bool(health.get("has_status", False))
        if "atomic_rgbd" in health:
            self._atomic_rgbd_supported = bool(health["atomic_rgbd"])
        self._connected = True
        self._stopped = False
        self._started_m = time.monotonic()

    def _require_station_guard(self, health: dict[str, Any]) -> None:
        """Raise unless the bridge confirms that commands pass through the station safety node.

        A bridge that does not report ``station_guard`` (an outdated one) is refused too."""
        guard = health.get("station_guard")
        if isinstance(guard, dict) and guard.get("ok") is True:
            return
        reason = (
            guard.get("reason")
            if isinstance(guard, dict)
            else "the bridge does not report station_guard (outdated bridge?)"
        )
        raise UnprotectedHardwareError(
            f"SAFETY: refusing to command real hardware through {self.base_url}: {reason}. "
            f"Code-policy commands must go through the PiPER station's ROS 2 safety node "
            f"({SAFETY_NODE_NAME})."
        )

    def begin_execution(self) -> None:
        """One-command real-hardware bringup (mirrors proven run_pickbin_real._prepare_real_hardware)."""
        health = self._rpc("/health")
        self._read_only = bool(health.get("read_only", True))
        if self._read_only:
            raise PermissionError(
                "Bridge is in READ-ONLY mode. Restart code_policy_bridge.py with --allow-command "
                "after verifying workspace clearance."
            )
        self._require_station_guard(health)
        state = self._rpc("/state")
        status = state.get("station_status")
        self._has_ros_station = isinstance(status, dict)
        if not self._has_ros_station:
            raise UnprotectedHardwareError(
                f"SAFETY: {self.base_url}/state has no station status; refusing to command real "
                f"hardware without the PiPER station's ROS 2 safety node ({SAFETY_NODE_NAME})."
            )
        self._executing = True
        self._stop_confirmed = False

        # 1. Wait briefly if a previous hold transition is settling.
        t_hold = time.monotonic()
        while (status.get("hold") or {}).get(
            "state"
        ) == "requested" and time.monotonic() - t_hold < 3.0:
            time.sleep(0.15)
            state = self._rpc("/state")
            status = state.get("station_status") or {}

        # 2. Unlatch global stop if previously latched.
        if bool(status.get("motion_stopped", False)):
            self._rpc("/prepare", {}, timeout_s=10.0)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 3.0:
                time.sleep(0.15)
                state = self._rpc("/state")
                status = state.get("station_status") or {}
                if not status.get("motion_stopped") and status.get("phase") != "preparing":
                    break

        # 3. Verify follower CAN_CTRL mode (optionally home only if explicitly enabled).
        devices = status.get("devices") or {}
        modes = {f"{s}_follower": (devices.get(f"{s}_follower") or {}).get("mode") for s in SIDES}
        non_can = {k: v for k, v in modes.items() if v is not None and v != "CAN_CTRL"}
        if non_can:
            if not self.auto_home_on_standby:
                raise RuntimeError(
                    f"Followers not in CAN_CTRL ({non_can}). Enable/home the station first "
                    "(or set transport.auto_home_on_standby: true in config.yaml)."
                )
            r_home = self._rpc("/home_all", {}, timeout_s=30.0)
            if not r_home.get("ok"):
                raise RuntimeError(f"/home_all failed: {r_home}")
            t0 = time.monotonic()
            while time.monotonic() - t0 < 25.0:
                time.sleep(0.25)
                state = self._rpc("/state")
                status = state.get("station_status") or {}
                devices = status.get("devices") or {}
                if status.get("phase") != "homing" and all(
                    (devices.get(f"{s}_follower") or {}).get("mode") == "CAN_CTRL" for s in SIDES
                ):
                    break

        # 4. Bring station from connected -> ready (accepts already-ready / following cleanly!).
        phase = status.get("phase")
        if phase not in ("ready", "following"):
            r_prep = self._rpc("/prepare", {}, timeout_s=10.0)
            if not r_prep.get("ok"):
                raise RuntimeError(f"/prepare failed: {r_prep}")
            t0 = time.monotonic()
            while time.monotonic() - t0 < 10.0:
                time.sleep(0.15)
                state = self._rpc("/state")
                status = state.get("station_status") or {}
                phase = status.get("phase")
                if phase in ("ready", "following"):
                    break
            if phase not in ("ready", "following"):
                raise RuntimeError(
                    f"Station did not reach ready phase (phase={phase!r}, reason={status.get('reason')!r})"
                )

        # 5. Enable commanding and hold measured pose briefly so the following loop joins cleanly.
        self._stop_confirmed = False  # a stop sent before this does not cover what follows
        r_cmd = self._rpc("/set_commanding", {"data": True})
        if not r_cmd.get("ok"):
            raise RuntimeError(f"/set_commanding(True) failed: {r_cmd}")
        state = self._rpc("/state")
        q_cur, g_cur = self._parse_joints(state)
        hold_body = {
            f"{s}_follower": {
                "q": q_cur[s].tolist(),
                "gripper_m": float(np.clip(g_cur[s], 0.0, self.command_max_opening_m)),
            }
            for s in SIDES
        }
        for _ in range(8):
            if self._stopped:
                return
            self._rpc("/command", hold_body)
            time.sleep(0.04)

    def _parse_joints(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        q_pos: dict[str, np.ndarray] = {}
        g_pos: dict[str, float] = {}
        for side in SIDES:
            arm = state[f"{side}_follower"]
            q = np.asarray(arm["q"][:6], dtype=np.float64)
            g = float(arm["gripper_m"])
            if q.shape != (6,) or not np.all(np.isfinite(q)):
                raise ValueError(f"Invalid {side} joint reading: {q}")
            if not (-0.005 <= g <= self.encoder_max_opening_m) or not np.isfinite(g):
                raise ValueError(
                    f"Invalid {side} gripper encoder reading {g:.4f} m "
                    f"(allowed [-0.005, {self.encoder_max_opening_m:.3f}] m)"
                )
            q_pos[side] = q
            g_pos[side] = g
        return q_pos, g_pos

    def _camera_extrinsic(self, role: str, q_pos: dict[str, np.ndarray]) -> np.ndarray:
        cams = self.camera_rig.get("cameras", {})
        rig_key = "top" if (role == "front" and "top" in cams and "front" not in cams) else role
        cam_cfg = cams.get(rig_key, {})
        if role == "front":
            if "T_world_optical" in cam_cfg:
                return np.asarray(cam_cfg["T_world_optical"], dtype=np.float64)
            return np.eye(4, dtype=np.float64)
        side = "left" if role.startswith("left") else "right"
        T_link6_opt = np.asarray(cam_cfg.get("T_link6_optical", np.eye(4)), dtype=np.float64)
        bases = self.camera_rig.get("robot_bases", {})
        if side in bases and side in q_pos:
            T_world_base = np.asarray(bases[side], dtype=np.float64)
            return piper_link6_fk(T_world_base, q_pos[side]) @ T_link6_opt
        return T_link6_opt

    def _fetch_camera(self, role: str, q_snapshot: dict[str, np.ndarray]) -> CameraFrame:
        rgb: np.ndarray
        depth_m: np.ndarray
        info: dict[str, Any]
        if self._atomic_rgbd_supported is not False:
            try:
                payload = self._rpc(f"/camera/{role}/rgbd")
                self._atomic_rgbd_supported = True
                rgb = _decode_image_b64(payload["jpeg_b64"], is_depth=False)
                z16 = _decode_image_b64(payload["png16_b64"], is_depth=True)
                depth_m = z16.astype(np.float32) * float(payload.get("depth_scale_m", 0.001))
                info = payload.get("camera_info") or {}
            except RuntimeError as exc:
                if "HTTP 404" not in str(exc):
                    raise
                self._atomic_rgbd_supported = False
                return self._fetch_camera(role, q_snapshot)
        else:
            c_pay = self._rpc(f"/camera/{role}/color")
            d_pay = self._rpc(f"/camera/{role}/depth")
            rgb = _decode_image_b64(c_pay["jpeg_b64"], is_depth=False)
            z16 = _decode_image_b64(d_pay["png16_b64"], is_depth=True)
            depth_m = z16.astype(np.float32) * float(d_pay.get("depth_scale_m", 0.001))
            info = c_pay.get("camera_info") or d_pay.get("camera_info") or {}

        k_raw = info.get("k")
        if k_raw is not None:
            K = np.asarray(k_raw, dtype=np.float64).reshape(3, 3)
        else:
            K = np.array(
                [
                    [600.0, 0.0, rgb.shape[1] / 2.0],
                    [0.0, 600.0, rgb.shape[0] / 2.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        T_world_opt = self._camera_extrinsic(role, q_snapshot)
        return CameraFrame(name=role, rgb=rgb, depth_m=depth_m, K=K, T_world_optical=T_world_opt)

    def get_observation(self) -> Observation:
        state = self._rpc("/state")
        q_pos, g_pos = self._parse_joints(state)
        now_t = float(state.get("timestamp_s", time.time()))
        q_vel: dict[str, np.ndarray] = {}
        if self._prev_q is not None and self._prev_t is not None and (now_t - self._prev_t) > 1e-4:
            dt = now_t - self._prev_t
            for side in SIDES:
                q_vel[side] = (q_pos[side] - self._prev_q[side]) / dt
        else:
            for side in SIDES:
                q_vel[side] = np.zeros(6, dtype=np.float64)

        self._prev_q = {s: q_pos[s].copy() for s in SIDES}
        self._prev_t = now_t
        self._last_q = {s: q_pos[s].copy() for s in SIDES}
        self._last_grip = dict(g_pos)

        q_snap = {s: q_pos[s].copy() for s in SIDES}
        cameras = LazyCameraMap(
            {
                role: (lambda r=role, qs=q_snap: self._fetch_camera(r, qs))
                for role in self.camera_roles
            }
        )
        obs = Observation(
            step=self._step,
            sim_time_s=time.monotonic() - self._started_m,
            q_pos=q_pos,
            q_vel=q_vel,
            gripper_pos=g_pos,
            cameras=cameras,
        )
        self._step += 1
        return obs

    def _validate_target(self, side: str, q_target: np.ndarray) -> np.ndarray:
        arr = np.asarray(q_target, dtype=np.float64)
        if arr.ndim == 1:
            pts = arr.reshape(1, 6)
        elif arr.ndim == 2 and arr.shape[1] == 6:
            pts = arr
        else:
            raise ValueError(f"{side} joint target must have shape (6,) or (N, 6), got {arr.shape}")
        if not np.all(np.isfinite(pts)):
            raise ValueError(f"Non-finite joint target on {side}")
        # Allow 0.025 rad (~1.4 deg) hardware compliance margin at zero stops (e.g. cold J2/J3 zero).
        lo = PIPER_JOINT_LIMITS_RAD[:, 0] - 0.025
        hi = PIPER_JOINT_LIMITS_RAD[:, 1] + 0.025
        if np.any(pts < lo) or np.any(pts > hi):
            raise ValueError(
                f"{side} joint target outside Piper limits: {np.round(np.degrees(pts[-1]), 2).tolist()} deg"
            )
        return pts

    def send_action(self, action: Action) -> None:
        if not self._executing or self._stopped:
            raise PermissionError("Hardware execution is not active (call begin_execution first).")

        # Optional live grip-drop guard on single-step streaming.
        drop_thresh = action.metadata.get("stop_on_grip_drop_m", action.metadata.get("grip_drop_m"))
        drop_arm = action.metadata.get("arm")
        drop_confirm = int(action.metadata.get("drop_confirm_steps", 3))
        if drop_thresh is not None and drop_arm in SIDES and drop_arm in self._last_grip:
            if self._last_grip[drop_arm] < float(drop_thresh):
                self._drop_streak[drop_arm] += 1
                if self._drop_streak[drop_arm] >= drop_confirm:
                    raise RuntimeError(
                        f"Grip drop detected on {drop_arm}: {self._last_grip[drop_arm] * 1000:.1f} mm"
                    )
            else:
                self._drop_streak[drop_arm] = 0

        targets: dict[str, np.ndarray] = {}
        grippers: dict[str, float | list[float]] = {}
        for side in SIDES:
            if side in action.joint_targets:
                targets[side] = self._validate_target(side, action.joint_targets[side])
            if side in action.gripper_targets:
                raw_g = action.gripper_targets[side]
                if isinstance(raw_g, (list, tuple, np.ndarray)) and np.ndim(raw_g) >= 1:
                    g_arr = np.clip(
                        np.asarray(raw_g, dtype=np.float64).reshape(-1),
                        0.0,
                        self.command_max_opening_m,
                    )
                    grippers[side] = [float(v) for v in g_arr]
                else:
                    grippers[side] = float(np.clip(float(raw_g), 0.0, self.command_max_opening_m))
            elif side in self._last_grip:
                grippers[side] = float(
                    np.clip(self._last_grip[side], 0.0, self.command_max_opening_m)
                )
            else:
                grippers[side] = 0.06
        if not targets:
            return

        # Multi-waypoint chunk path -> native 100 Hz local linear-interpolating streamer on robot host.
        is_chunk = any(arr.shape[0] > 1 for arr in targets.values())
        if is_chunk:
            self._dispatch_chunk(
                targets,
                grippers,
                drop_thresh=drop_thresh,
                drop_arm=drop_arm,
                drop_confirm=drop_confirm,
            )
            return

        # Single-step path: auto-ramp only on large jump (> resume_ramp_threshold_rad);
        # normal 50 Hz ticks stream smoothly via /command.
        scalar_grippers = {
            s: (grippers[s][-1] if isinstance(grippers[s], list) else float(grippers[s]))
            for s in targets
        }
        max_jump = max(
            (
                float(np.max(np.abs(targets[s][0] - self._last_q[s])))
                for s in targets
                if s in self._last_q
            ),
            default=0.0,
        )
        if max_jump > self.resume_ramp_threshold_rad:
            step_cap = max(1e-4, self.max_joint_vel_rad_s * self.dt_s)
            n_ramp = max(2, int(np.ceil(max_jump / step_cap)))
            ramp_targets = {
                s: np.linspace(self._last_q.get(s, targets[s][0]), targets[s][0], n_ramp + 1)[1:]
                for s in targets
            }
            self._dispatch_chunk(
                ramp_targets,
                scalar_grippers,
                drop_thresh=drop_thresh,
                drop_arm=drop_arm,
                drop_confirm=drop_confirm,
            )
            return

        body = {
            f"{s}_follower": {"q": targets[s][0].tolist(), "gripper_m": scalar_grippers[s]}
            for s in targets
        }
        self._rpc("/command", body)

    def _dispatch_chunk(
        self,
        targets: dict[str, np.ndarray],
        grippers: dict[str, float | list[float]],
        *,
        drop_thresh: Any = None,
        drop_arm: Any = None,
        drop_confirm: int = 3,
    ) -> None:
        def _grip_moved(side: str) -> bool:
            g_val = grippers[side]
            g_last = min(
                self._last_grip.get(side, g_val[-1] if isinstance(g_val, list) else float(g_val)),
                self.command_max_opening_m,
            )
            if isinstance(g_val, list):
                return max((abs(v - g_last) for v in g_val), default=0.0) > 1e-3
            return abs(float(g_val) - g_last) > 1e-3

        moving = [
            s
            for s, pts in targets.items()
            if s not in self._last_q
            or float(np.max(np.abs(pts - self._last_q[s]))) > 1e-4
            or _grip_moved(s)
        ]
        if not moving:
            return
        if len(moving) == 1:
            s = moving[0]
            wps = targets[s]
            body: dict[str, Any] = {
                "side": f"{s}_follower",
                "waypoints": wps.tolist(),
                "gripper_m": grippers[s],
                "dt_s": self.dt_s,
                "stream_hz": 100.0,
                "drop_confirm_steps": drop_confirm,
            }
            if drop_thresh is not None and (drop_arm is None or drop_arm == s):
                body["stop_on_grip_drop_m"] = float(drop_thresh)
            est_s = wps.shape[0] * self.dt_s + 8.0
            res = self._rpc("/execute_trajectory", body, timeout_s=max(self.timeout_s, est_s))
            if res.get("completed") is False and res.get("aborted_reason") != "grip_drop":
                raise RuntimeError(f"Trajectory aborted on {s}: {res.get('aborted_reason')}")
            return

        n_l, n_r = targets["left"].shape[0], targets["right"].shape[0]
        if n_l != n_r:
            raise ValueError(f"Dual-arm chunk length mismatch: left={n_l}, right={n_r}")
        est_s = n_l * self.dt_s + 8.0
        res = self._rpc(
            "/execute_bimanual_trajectory",
            {
                "left_waypoints": targets["left"].tolist(),
                "right_waypoints": targets["right"].tolist(),
                "left_gripper_m": grippers["left"],
                "right_gripper_m": grippers["right"],
                "dt_s": self.dt_s,
                "stream_hz": 100.0,
            },
            timeout_s=max(self.timeout_s, est_s),
        )
        if res.get("completed") is False:
            raise RuntimeError(f"Bimanual trajectory aborted: {res.get('aborted_reason')}")

    def park(self) -> None:
        if not self._executing:
            return
        if self._has_ros_station:
            try:
                self._rpc("/set_commanding", {"data": False})
            except Exception:
                pass
        self.stop_motion()

    def stop_motion(self) -> None:
        self._stopped = True
        if not (self._executing or self._homing):
            return
        try:
            reply = self._rpc("/stop_motion", {})
            problem = "" if reply.get("ok") else str(reply.get("error") or reply.get("message"))
        except Exception as exc:
            problem = str(exc)
        self._stop_confirmed = not problem
        if problem:
            print(
                f"[SAFETY] stop_motion NOT confirmed by the station: {problem}. "
                "Use the hardware E-stop if the arms still move!",
                file=sys.stderr,
                flush=True,
            )

    def disconnect(self) -> None:
        try:
            # A confirmed stop is not repeated: the station would clear a fault it reported.
            if not (self._stopped and self._stop_confirmed):
                self.stop_motion()
        finally:
            self._executing = False
            self._homing = False
            self._connected = False

    def home_smooth(
        self,
        *,
        max_vel_rad_s: float | None = 0.15,
        open_gripper_first: bool = True,
    ) -> dict[str, list[float]]:
        """Safely open grippers (default) and return both arms to [0,0,0,0,0,0] (<= 0.15 rad/s)."""
        eff_vel = 0.15 if max_vel_rad_s is None else float(max_vel_rad_s)
        was_connected = self._connected
        if not was_connected:
            self.connect()
        try:
            health = self._rpc("/health")
            if health.get("read_only", True):
                raise PermissionError(
                    "Bridge is READ-ONLY; restart code_policy_bridge.py with --allow-command."
                )
            self._require_station_guard(health)
            state = self._rpc("/state")
            status = state.get("station_status") or {}
            ops = set(status.get("operations") or ())
            _q_init, g_init = self._parse_joints(state)

            # 1. Open both grippers to full safe max BEFORE moving joints (unless --keep-gripper).
            need_open = open_gripper_first and any(
                g_init[s] < self.command_max_opening_m - 0.002 for s in SIDES
            )
            if need_open:
                self.begin_execution()
                st = self._rpc("/state")
                q_cur, _ = self._parse_joints(st)
                n_open = max(15, int(round(0.6 / self.dt_s)))
                self._dispatch_chunk(
                    {s: np.repeat(q_cur[s][None, :], n_open, axis=0) for s in SIDES},
                    dict.fromkeys(SIDES, self.command_max_opening_m),
                )
                time.sleep(0.15)

            # 2. Return joints via /home_all if enabled on station, else smooth cosine trajectory.
            if "home_all" in ops or not ops:
                if self._executing:
                    self.park()
                    self._executing = False
                    self._stopped = False
                    time.sleep(0.2)
                st_now = self._rpc("/state")
                status_now = st_now.get("station_status") or {}
                if status_now.get("motion_stopped") or status_now.get("phase") == "fault":
                    self._rpc("/prepare", {}, timeout_s=10.0)
                    time.sleep(0.3)
                self._homing = True  # from here on a stop must reach the station
                self._stop_confirmed = False
                res = self._rpc("/home_all", {}, timeout_s=30.0)
                if res.get("ok"):
                    t0 = time.monotonic()
                    while time.monotonic() - t0 < 25.0:
                        time.sleep(0.25)
                        st = self._rpc("/state")
                        if (st.get("station_status") or {}).get("phase") != "homing":
                            self._homing = False
                            q_done, _ = self._parse_joints(st)
                            return {s: np.round(np.degrees(q_done[s]), 1).tolist() for s in SIDES}

            # Fallback when station disables /home_all (e.g. hardware_home_enabled: false):
            if not self._executing:
                self.begin_execution()
            st = self._rpc("/state")
            q_cur, g_cur = self._parse_joints(st)
            target_grip = {
                s: (
                    self.command_max_opening_m
                    if open_gripper_first
                    else float(np.clip(g_cur[s], 0.0, self.command_max_opening_m))
                )
                for s in SIDES
            }
            max_delta = float(max(np.max(np.abs(q_cur[s])) for s in SIDES))
            if max_delta > 0.003:
                dur = max(1.5, (np.pi / 2.0) * max_delta / max(0.05, eff_vel))
                n = max(10, int(round(dur / self.dt_s)))
                u = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))[:, None]
                n_settle = max(5, int(round(0.2 / self.dt_s)))
                zeros_tail = np.zeros((n_settle, 6), dtype=np.float64)
                self._dispatch_chunk(
                    {s: np.vstack([(1.0 - u) * q_cur[s], zeros_tail]) for s in SIDES},
                    target_grip,
                )
                time.sleep(0.15)
            self.park()
            q_done, _ = self._parse_joints(self._rpc("/state"))
            return {s: np.round(np.degrees(q_done[s]), 1).tolist() for s in SIDES}
        finally:
            if not was_connected:
                self.disconnect()


if __name__ == "__main__":
    import argparse
    import signal
    import sys

    parser = argparse.ArgumentParser(
        description="Piper hardware bridge status / smooth homing utility"
    )
    parser.add_argument("--url", default=None, help="Bridge URL (default: http://127.0.0.1:18765)")
    parser.add_argument(
        "--home",
        action="store_true",
        help="Open grippers to max and smoothly return both arms to [0,0,0,0,0,0]",
    )
    parser.add_argument(
        "--keep-gripper",
        action="store_true",
        help="Keep current gripper opening during --home (do not open first)",
    )
    parser.add_argument(
        "--max-vel", type=float, default=0.15, help="Peak homing speed rad/s (default 0.15)"
    )
    args = parser.parse_args()

    tr = PiperHardwareTransport({}, Path.cwd(), base_url=args.url)
    signal.signal(signal.SIGINT, lambda *_: (tr.stop_motion(), sys.exit(130)))
    signal.signal(signal.SIGTERM, lambda *_: (tr.stop_motion(), sys.exit(143)))
    if args.home:
        final_deg = tr.home_smooth(
            max_vel_rad_s=args.max_vel,
            open_gripper_first=not args.keep_gripper,
        )
        tr.connect()
        obs = tr.get_observation()
        grip_mm = {s: round(obs.gripper_pos[s] * 1000.0, 1) for s in SIDES}
        tr.disconnect()
        print(f"[HOME] Done q_deg={final_deg} grip_mm={grip_mm}")
    else:
        tr.connect()
        obs = tr.get_observation()
        for s in SIDES:
            print(
                f"  {s:5s}: q_deg={np.round(np.degrees(obs.q_pos[s]), 1).tolist()}, grip={obs.gripper_pos[s] * 1000:.1f} mm"
            )
        tr.disconnect()
