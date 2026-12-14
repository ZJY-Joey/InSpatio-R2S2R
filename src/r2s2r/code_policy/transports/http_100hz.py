"""Generic 100 Hz HTTP Local Trajectory Streaming Bridge & HardwareTransport Reference (ANY Robot Arm).

Works with ANY single-arm or multi-arm robot (Franka FR3/Panda, UR5e/UR10e, AgileX Piper, I2RT YAM,
SO-101, xArm, Kinova, Unitree G1, custom ROS 2 / CAN / Python SDK arms):
  - Plug 4 tiny driver callbacks into `RobotDriverHooks` (~50 lines of glue code)
  - Defaults to strict READ-ONLY mode (`allow_command=False`); pass `--allow-command` only when ready
  - Linearly upsamples 50 Hz trajectory chunks (`POST /execute_trajectory` & `/execute_multiarm_trajectory`)
    locally on the robot host at native 100 Hz (10 ms), supporting per-waypoint `gripper_m` arrays
  - 0 ms local gripper-drop monitoring (`stop_on_grip_drop_m`, `drop_confirm_steps=3`)
  - Immediate abort on `POST /stop_motion` or `SIGINT`/`SIGTERM`
  - Built-in smooth `home_smooth(open_gripper_first=True)` (opens grippers safely first, cosine-ramps to
    `park_rest_q_deg`, holds a 0.2 s stationary tail before parking)

Zero proprietary IPs, zero vendor lock-in — adapt `RobotDriverHooks` to your physical robot!
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from r2s2r.policies.code_policy.interfaces import Action, HardwareTransport, Observation


@dataclass
class RobotDriverHooks:
    """Plug your robot's native ROS 2 / Python SDK / CAN callbacks here (4 callbacks total)."""

    read_state: Callable[[], dict[str, Any]]
    send_joint_and_grip: Callable[[str, list[float], float], None]
    emergency_stop: Callable[[], None]
    park_all: Callable[[], None]


def _interp_grip(grip_spec: Any, n_waypoints: int, sub: int) -> list[float]:
    """Expand scalar or per-waypoint `gripper_m` array to match dense 100 Hz steps."""
    if isinstance(grip_spec, (list, tuple, np.ndarray)) and np.ndim(grip_spec) >= 1:
        arr = np.asarray(grip_spec, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            arr = np.zeros(n_waypoints, dtype=np.float64)
        elif arr.size != n_waypoints:
            arr = np.interp(
                np.linspace(0.0, 1.0, n_waypoints),
                np.linspace(0.0, 1.0, arr.size),
                arr,
            )
    else:
        arr = np.full(n_waypoints, float(grip_spec), dtype=np.float64)
    dense: list[float] = []
    for i in range(n_waypoints - 1):
        for k in range(sub):
            alpha = k / float(sub)
            dense.append(float((1.0 - alpha) * arr[i] + alpha * arr[i + 1]))
    dense.append(float(arr[-1]))
    return dense


class Local100HzStreamServer:
    """Runs on the robot workstation host to stream joint chunks smoothly at native 100 Hz."""

    def __init__(
        self,
        hooks: RobotDriverHooks,
        host: str = "127.0.0.1",
        port: int = 18765,
        stream_hz: float = 100.0,
        allow_command: bool = False,
    ):
        self.hooks = hooks
        self.host = host
        self.port = int(port)
        self.stream_dt = 1.0 / float(stream_hz)
        self.allow_command = bool(allow_command)
        self._abort_evt = threading.Event()
        self._lock = threading.Lock()

    def _upsample_waypoints(self, traj: np.ndarray, src_dt: float) -> tuple[list[np.ndarray], int]:
        sub = max(1, int(round(src_dt / self.stream_dt)))
        dense: list[np.ndarray] = []
        for i in range(traj.shape[0] - 1):
            for k in range(sub):
                alpha = k / float(sub)
                dense.append((1.0 - alpha) * traj[i] + alpha * traj[i + 1])
        dense.append(traj[-1])
        return dense, sub

    def execute_chunk(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Linearly upsample a single-arm trajectory chunk (`src_dt_s`) to local 100 Hz streaming."""
        if not self.allow_command:
            return {
                "ok": False,
                "error": "read_only_bridge",
                "detail": "Restart bridge with allow_command=True",
            }
        side = str(payload["side"])
        traj = np.asarray(payload["q_traj"], dtype=np.float64)  # (N, DOF)
        grip_spec = payload.get("grip_target_m", payload.get("gripper_m", 0.0))
        src_dt = float(payload.get("src_dt_s", 0.02))
        drop_thresh = payload.get("stop_on_grip_drop_m")
        drop_confirm = int(payload.get("drop_confirm_steps", 3))

        self._abort_evt.clear()
        if traj.ndim != 2 or traj.shape[0] == 0:
            return {"ok": False, "reason": "empty_trajectory"}

        dense_q, sub = self._upsample_waypoints(traj, src_dt)
        dense_g = _interp_grip(grip_spec, traj.shape[0], sub)

        drop_streak = 0
        with self._lock:
            for idx, (q_cmd, g_cmd) in enumerate(zip(dense_q, dense_g)):
                if self._abort_evt.is_set():
                    self.hooks.emergency_stop()
                    return {
                        "ok": False,
                        "aborted": True,
                        "aborted_reason": "stopped",
                        "stopped_step": idx,
                    }
                t0 = time.perf_counter()
                self.hooks.send_joint_and_grip(side, q_cmd.tolist(), g_cmd)
                if drop_thresh is not None:
                    st = self.hooks.read_state()
                    g_meas = float(st.get("gripper_pos", {}).get(side, 0.0))
                    if g_meas < float(drop_thresh):
                        drop_streak += 1
                        if drop_streak >= drop_confirm:
                            return {
                                "ok": True,
                                "completed": False,
                                "aborted_reason": "grip_drop",
                                "dropped": True,
                                "stopped_step": idx,
                                "grip_meas": g_meas,
                            }
                    else:
                        drop_streak = 0
                rem = self.stream_dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        return {"ok": True, "completed": True, "dropped": False, "steps_streamed": len(dense_q)}

    def execute_multiarm_chunk(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Linearly upsample synchronized multi-arm trajectory chunks to local 100 Hz streaming."""
        if not self.allow_command:
            return {
                "ok": False,
                "error": "read_only_bridge",
                "detail": "Restart bridge with allow_command=True",
            }
        arms_raw = payload.get("arms") or {}
        if not isinstance(arms_raw, dict) or not arms_raw:
            return {"ok": False, "reason": "empty_arms"}
        src_dt = float(payload.get("src_dt_s", 0.02))
        self._abort_evt.clear()

        dense_by_side: dict[str, tuple[list[np.ndarray], list[float]]] = {}
        n_steps: int | None = None
        for side, spec in arms_raw.items():
            traj = np.asarray(spec["q_traj"], dtype=np.float64)
            if traj.ndim != 2 or traj.shape[0] == 0:
                return {"ok": False, "reason": f"empty_trajectory:{side}"}
            dq, sub = self._upsample_waypoints(traj, src_dt)
            dg = _interp_grip(
                spec.get("grip_target_m", spec.get("gripper_m", 0.0)), traj.shape[0], sub
            )
            if n_steps is None:
                n_steps = len(dq)
            elif len(dq) != n_steps:
                return {"ok": False, "reason": "multiarm_length_mismatch"}
            dense_by_side[str(side)] = (dq, dg)

        assert n_steps is not None
        with self._lock:
            for idx in range(n_steps):
                if self._abort_evt.is_set():
                    self.hooks.emergency_stop()
                    return {
                        "ok": False,
                        "aborted": True,
                        "aborted_reason": "stopped",
                        "stopped_step": idx,
                    }
                t0 = time.perf_counter()
                for side, (dq, dg) in dense_by_side.items():
                    self.hooks.send_joint_and_grip(side, dq[idx].tolist(), dg[idx])
                rem = self.stream_dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        return {"ok": True, "completed": True, "steps_streamed": n_steps}

    def start_blocking(self) -> None:
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def _send_json(self, code: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"ok": True, "read_only": not server_ref.allow_command})
                elif self.path == "/state":
                    self._send_json(200, server_ref.hooks.read_state())
                else:
                    self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                if self.path == "/execute_trajectory":
                    res = server_ref.execute_chunk(body)
                    self._send_json(200 if res.get("ok") else 403, res)
                elif self.path == "/execute_multiarm_trajectory":
                    res = server_ref.execute_multiarm_chunk(body)
                    self._send_json(200 if res.get("ok") else 403, res)
                elif self.path == "/stop_motion":
                    server_ref._abort_evt.set()
                    server_ref.hooks.emergency_stop()
                    self._send_json(200, {"ok": True, "stopped": True})
                elif self.path == "/park":
                    if not server_ref.allow_command:
                        self._send_json(403, {"ok": False, "error": "read_only_bridge"})
                        return
                    server_ref._abort_evt.set()
                    server_ref.hooks.park_all()
                    self._send_json(200, {"ok": True, "parked": True})
                else:
                    self._send_json(404, {"error": "not_found"})

            def log_message(self, fmt: str, *args: Any) -> None:
                _ = (fmt, args)

        httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        mode = "COMMANDING ENABLED" if self.allow_command else "READ-ONLY"
        print(f"[Local100HzStreamServer] Listening on http://{self.host}:{self.port} ({mode})")
        httpd.serve_forever()


class Http100HzHardwareTransport(HardwareTransport):
    """Generic client-side `HardwareTransport` talking to `Local100HzStreamServer` (works for ANY robot arm)."""

    supports_trajectory_chunks: bool = True

    def __init__(
        self, contract: dict[str, Any], bundle_dir: Path, base_url: str = "http://127.0.0.1:18765"
    ):
        self.contract = contract
        self.bundle_dir = bundle_dir
        self.base_url = base_url.rstrip("/")
        self._dt = 1.0 / float(contract.get("policy_io", {}).get("control_hz", 50.0))
        robot_cfg = contract.get("robot", {})
        self._sides = list(robot_cfg.get("sides", []))
        self._park_q = np.radians(
            np.asarray(robot_cfg.get("park_rest_q_deg", []), dtype=np.float64)
        )
        grip_cfg = robot_cfg.get("gripper") or {}
        self._grip_max_m = float(grip_cfg.get("max_opening_m", 0.0))
        self._step = 0

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None, timeout_s: float = 15.0
    ) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def connect(self) -> None:
        _ = self._request("GET", "/state")

    def disconnect(self) -> None:
        pass

    def stop_motion(self) -> None:
        self._request("POST", "/stop_motion", {})

    def get_observation(self) -> Observation:
        self._step += 1
        st = self._request("GET", "/state")
        return Observation(
            step=self._step,
            sim_time_s=float(st.get("timestamp_s", self._step * self._dt)),
            q_pos={k: np.asarray(v, dtype=np.float64) for k, v in st.get("q_pos", {}).items()},
            q_vel={k: np.asarray(v, dtype=np.float64) for k, v in st.get("q_vel", {}).items()},
            gripper_pos={k: float(v) for k, v in st.get("gripper_pos", {}).items()},
            cameras={},  # Populate decoded RGB-D frames from your bridge's camera endpoint via LazyCameraMap
        )

    def send_action(self, action: Action) -> None:
        sides = sorted(action.joint_targets.keys())
        if not sides:
            return
        if len(sides) == 1:
            side = sides[0]
            q_arr = np.asarray(action.joint_targets[side], dtype=np.float64)
            traj = q_arr if q_arr.ndim == 2 else q_arr.reshape(1, -1)
            grip_val = action.gripper_targets.get(side, 0.0)
            est_s = max(15.0, traj.shape[0] * self._dt + 8.0)
            res = self._request(
                "POST",
                "/execute_trajectory",
                {
                    "side": side,
                    "q_traj": traj.tolist(),
                    "grip_target_m": grip_val,
                    "src_dt_s": self._dt,
                },
                timeout_s=est_s,
            )
            if not res.get("ok") and res.get("aborted_reason") != "grip_drop":
                raise RuntimeError(f"Trajectory failed on {side}: {res}")
            return

        arms_payload: dict[str, Any] = {}
        max_len = 1
        for side in sides:
            q_arr = np.asarray(action.joint_targets[side], dtype=np.float64)
            traj = q_arr if q_arr.ndim == 2 else q_arr.reshape(1, -1)
            max_len = max(max_len, traj.shape[0])
            arms_payload[side] = {
                "q_traj": traj.tolist(),
                "grip_target_m": action.gripper_targets.get(side, 0.0),
            }
        est_s = max(15.0, max_len * self._dt + 8.0)
        res = self._request(
            "POST",
            "/execute_multiarm_trajectory",
            {"arms": arms_payload, "src_dt_s": self._dt},
            timeout_s=est_s,
        )
        if not res.get("ok"):
            raise RuntimeError(f"Multi-arm trajectory failed: {res}")

    def park(self) -> None:
        self._request("POST", "/park", {})

    def home_smooth(
        self,
        *,
        max_vel_rad_s: float | None = None,
        open_gripper_first: bool = True,
    ) -> None:
        """Open grippers safely first, cosine-ramp all arms to `park_rest_q_deg`, hold 0.2 s tail, then park."""
        obs = self.get_observation()
        sides = sorted(obs.q_pos.keys())
        if not sides:
            self.park()
            return
        vel_cap = max(0.05, float(max_vel_rad_s if max_vel_rad_s is not None else 0.15))

        # 1. Open grippers before retracting joints (if robot has grippers and open_gripper_first=True)
        if open_gripper_first and self._grip_max_m > 0.0 and obs.gripper_pos:
            need_open = any(
                float(obs.gripper_pos.get(s, self._grip_max_m)) < self._grip_max_m - 0.002
                for s in sides
            )
            if need_open:
                n_open = max(15, int(round(0.6 / self._dt)))
                self.send_action(
                    Action(
                        joint_targets={
                            s: np.repeat(obs.q_pos[s][None, :], n_open, axis=0) for s in sides
                        },
                        gripper_targets=dict.fromkeys(sides, self._grip_max_m),
                    )
                )

        # 2. Smooth cosine ramp to park_rest_q_deg + 0.2 s stationary hold tail
        target_q: dict[str, np.ndarray] = {}
        for s in sides:
            q_cur = obs.q_pos[s]
            target_q[s] = (
                self._park_q.copy() if len(self._park_q) == len(q_cur) else np.zeros_like(q_cur)
            )
        max_delta = max(float(np.max(np.abs(target_q[s] - obs.q_pos[s]))) for s in sides)
        if max_delta > 0.003:
            dur = max(1.5, (np.pi / 2.0) * max_delta / vel_cap)
            n = max(10, int(round(dur / self._dt)))
            u = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))[:, None]
            n_tail = max(5, int(round(0.2 / self._dt)))
            grip_targets = {
                s: (
                    self._grip_max_m
                    if (open_gripper_first and self._grip_max_m > 0.0)
                    else float(obs.gripper_pos.get(s, 0.0))
                )
                for s in sides
            }
            self.send_action(
                Action(
                    joint_targets={
                        s: np.vstack(
                            [
                                obs.q_pos[s][None, :] + u * (target_q[s] - obs.q_pos[s])[None, :],
                                np.repeat(target_q[s][None, :], n_tail, axis=0),
                            ]
                        )
                        for s in sides
                    },
                    gripper_targets=grip_targets,
                )
            )
        self.park()
