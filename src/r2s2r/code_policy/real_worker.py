"""Real-robot runtime worker executing the exact frozen/trial policy bundle safely on ANY robot arm."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import signal
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from r2s2r.code_policy.contract import sha256_file
from r2s2r.policies.code_policy.interfaces import Action, HardwareTransport, Observation, PolicyBase


class _TrackingCameraProxy(Mapping):
    """Lightweight read-only camera mapping wrapper that flags any camera access during chunk rollout."""

    def __init__(self, inner: Mapping):
        self._inner = inner
        self.accessed = False

    def __getitem__(self, key: str):
        self.accessed = True
        return self._inner[key]

    def __iter__(self):
        return iter(self._inner)

    def __len__(self) -> int:
        return len(self._inner)

    def __contains__(self, key: object) -> bool:
        return key in self._inner

    def get(self, key: str, default: Any = None):
        if key in self._inner:
            self.accessed = True
            return self._inner[key]
        return default


def _load_symbol(file_path: Path, symbol: str | None = None):
    file_path = file_path.resolve()
    if str(file_path.parent) not in sys.path:
        sys.path.insert(0, str(file_path.parent))
    mod_name = f"s2r_frozen_{hashlib.md5(str(file_path).encode()).hexdigest()[:10]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    if symbol:
        return getattr(mod, symbol)
    return mod


def _narrows_gripper(gripper_targets: dict, prev_g: dict) -> bool:
    """Whether a tick closes a gripper. Closing waits on the real jaw (the encoder stalls on the
    object and holds the preload), so the ticks after it cannot be rolled forward into a chunk on
    a frozen gripper reading: a gripper gate would see no motion and report a clamp at once."""
    return any(float(g) < prev_g[s] - 2e-4 for s, g in gripper_targets.items() if s in prev_g)


class RealRobotWorker:
    """Executes a frozen or trial deliverable bundle with integrity verification, Day-0 `--check-only`, `--home`, and 100 Hz chunking."""

    def __init__(self, bundle_dir: Path, transport_override: str | None = None):
        self.bundle_dir = bundle_dir.resolve()
        manifest_path = self.bundle_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {self.bundle_dir}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.contract = yaml.safe_load(
            (self.bundle_dir / "task_contract.yaml").read_text(encoding="utf-8")
        )
        self._transport_override = transport_override
        self.transport_spec = transport_override or self.manifest.get("hardware_transport", "")
        self._verify_bundle_integrity()

    def _verify_bundle_integrity(self) -> None:
        p_path = self.bundle_dir / self.manifest["policy_relpath"]
        if not p_path.is_file() or sha256_file(p_path) != self.manifest["policy_sha256"]:
            raise PermissionError("Frozen bundle integrity failed: policy SHA-256 mismatch!")
        c_path = self.bundle_dir / "task_contract.yaml"
        if not c_path.is_file() or sha256_file(c_path) != self.manifest["contract_sha256"]:
            raise PermissionError(
                "Frozen bundle integrity failed: task_contract.yaml SHA-256 mismatch!"
            )

    def _build_task_info(self) -> dict[str, Any]:
        robot_info = dict(self.contract["robot"])
        for key, abs_key in (
            ("kinematics_model_path", "kinematics_model_abspath"),
            ("model_path", "model_abspath"),
        ):
            raw = str(robot_info.get(key) or "").strip()
            if raw:
                cand = (self.bundle_dir / raw).resolve()
                if cand.is_file():
                    robot_info[abs_key] = str(cand)
        return {
            "project_name": self.manifest["project_name"],
            "bundle_dir": str(self.bundle_dir),
            "robot": robot_info,
            "sensors": self.contract["sensors"],
            "policy_io": self.contract["policy_io"],
            "task": self.contract["task"],
            "assets": self.contract["assets"],
        }

    def _load_policy(self, task_info: dict[str, Any]) -> PolicyBase:
        p_path = self.bundle_dir / self.manifest["policy_relpath"]
        mod = _load_symbol(p_path)
        if hasattr(mod, "build_policy"):
            return mod.build_policy(task_info)
        classes = [
            obj
            for obj in vars(mod).values()
            if isinstance(obj, type) and issubclass(obj, PolicyBase) and obj is not PolicyBase
        ]
        if len(classes) == 1:
            return classes[0](task_info)
        raise ValueError(f"Could not locate PolicyBase in frozen policy {p_path}")

    def _load_transport(self) -> HardwareTransport:
        if not self.transport_spec or ":" not in self.transport_spec:
            raise ValueError(
                "No hardware transport configured. Set `hardware.transport: file.py:TransportClass` (or `package.module:TransportClass`) "
                "or pass `--transport file.py:TransportClass`."
            )
        file_part, cls_name = self.transport_spec.split(":", 1)
        if not file_part.endswith(".py") and "/" not in file_part and "\\" not in file_part:
            # Built-in adapter given as an importable module, e.g.
            # `r2s2r.code_policy.transports.piper:PiperHardwareTransport`.
            cls = getattr(importlib.import_module(file_part), cls_name)
            return cls(contract=self.contract, bundle_dir=self.bundle_dir)
        t_path = Path(file_part)
        if not t_path.is_absolute():
            t_path = (self.bundle_dir / t_path).resolve()
        expected_sha = self.manifest.get("transport_sha256")
        if self._transport_override is None and expected_sha:
            if not t_path.is_file() or sha256_file(t_path) != expected_sha:
                raise PermissionError(
                    "Frozen bundle integrity failed: hardware transport SHA-256 mismatch!"
                )
        cls = _load_symbol(t_path, cls_name)
        return cls(contract=self.contract, bundle_dir=self.bundle_dir)

    def _clamp_action(
        self,
        obs: Observation,
        action: Action,
        dt: float,
        *,
        vel_scale: float = 1.0,
        prev_cmd: dict[str, np.ndarray] | None = None,
    ) -> Action:
        """Rate-limit commanded joint targets smoothly without starving closed-loop PD servo lag."""
        if action.hold:
            if prev_cmd is not None:
                for side, q_meas in obs.q_pos.items():
                    prev_cmd[side] = np.asarray(q_meas, dtype=np.float64).copy()
            return action
        scale = float(np.clip(vel_scale, 0.05, 1.0))
        max_vel = float(self.manifest["robot_max_joint_vel_rad_s"]) * scale
        max_step = max_vel * dt
        # Bound lead ahead of measured encoders (~4 deg) so real PD servos get normal
        # tracking torque without stalling at 0.3 deg, while preventing windup if blocked.
        max_lead = max(0.07, 4.0 * max_step)
        clamped_targets: dict[str, np.ndarray] = {}
        for side, q_cmd in action.joint_targets.items():
            q_arr = np.asarray(q_cmd, dtype=np.float64)
            if q_arr.ndim == 2:
                clamped_targets[side] = q_arr
                if prev_cmd is not None:
                    prev_cmd[side] = q_arr[-1].copy()
                continue
            if side in obs.q_pos:
                q_meas = np.asarray(obs.q_pos[side], dtype=np.float64)
                q_prev = prev_cmd.get(side, q_meas) if prev_cmd is not None else q_meas
                q_rate = q_prev + np.clip(q_arr - q_prev, -max_step, max_step)
                q_safe = q_meas + np.clip(q_rate - q_meas, -max_lead, max_lead)
                clamped_targets[side] = q_safe
                if prev_cmd is not None:
                    prev_cmd[side] = q_safe.copy()
            else:
                clamped_targets[side] = q_arr
        return Action(
            joint_targets=clamped_targets,
            gripper_targets=dict(action.gripper_targets),
            hold=action.hold,
            done=action.done,
            metadata=dict(action.metadata),
        )

    def _print_bundle_tier_banner(self, eff_vel_scale: float | None = None) -> None:
        if self.manifest.get("bundle_tier") == "intermediate_trial":
            s = self.manifest.get("summary", {})
            regimes = ", ".join(self.manifest.get("tested_regimes", [])) or "unknown"
            stage_s = f", stage={self.manifest['stage']}" if self.manifest.get("stage") else ""
            scale_info = f", vel_scale={eff_vel_scale:.2f}x" if eff_vel_scale is not None else ""
            print(
                f"[INTERMEDIATE TRIAL BUNDLE — UNSEALED] run_id={self.manifest['run_id']} "
                f"(dev_pass={s.get('episode_pass_rate', 0.0) * 100:.1f}%, "
                f"safety={s.get('safety_rate', 0.0) * 100:.1f}%, tested=[{regimes}]{stage_s}{scale_info}). "
                "Keep E-stop ready; not a sealed production release!"
            )

    def run_check_only(self) -> int:
        """Read-only Day-0 commissioning & hardware-profile check: zero motion issued."""
        task_info = self._build_task_info()
        policy = self._load_policy(task_info)
        transport = self._load_transport()
        self._print_bundle_tier_banner()
        print(f"[CHECK-ONLY] Verified bundle integrity: {self.manifest['run_id']}")
        transport.connect()
        try:
            t_obs0 = time.perf_counter()
            obs = transport.get_observation()
            obs_rtt_ms = (time.perf_counter() - t_obs0) * 1000.0
            supports_chunks = bool(getattr(transport, "supports_trajectory_chunks", False))
            policy.reset(task_info)
            t0 = time.perf_counter()
            action = policy.act(obs)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            print(
                f"[CHECK-ONLY] Connected successfully. obs_rtt={obs_rtt_ms:.1f} ms, "
                f"trajectory_chunks={supports_chunks}, cameras={sorted(obs.cameras.keys())}"
            )
            if obs_rtt_ms > 25.0 and not supports_chunks:
                print(
                    f"[CHECK-ONLY][WARN] High observation RTT ({obs_rtt_ms:.1f} ms) without trajectory chunking! "
                    "Set `supports_trajectory_chunks = True` on your HardwareTransport (see r2s2r/code_policy/transports/http_100hz.py) "
                    "to avoid ~6-18 Hz network stutter."
                )

            robot_cfg = self.contract.get("robot", {})
            park_q_deg = np.asarray(robot_cfg.get("park_rest_q_deg", []), dtype=np.float64)
            startup_q_deg = np.asarray(robot_cfg.get("startup_q_deg", park_q_deg), dtype=np.float64)
            grip_cfg = robot_cfg.get("gripper") or {}
            grip_cmd_max_m = float(grip_cfg.get("max_opening_m", 0.0))
            grip_enc_max_m = float(grip_cfg.get("encoder_max_opening_m", grip_cmd_max_m))

            for side, q in sorted(obs.q_pos.items()):
                q_deg = np.degrees(np.asarray(q, dtype=np.float64))
                pose_note = ""
                if len(park_q_deg) == len(q_deg) and len(q_deg) > 0:
                    err_park = float(np.max(np.abs(q_deg - park_q_deg)))
                    err_start = float(np.max(np.abs(q_deg - startup_q_deg)))
                    pose_note = f", err_vs_start/park={min(err_park, err_start):.1f}deg"
                if side in obs.gripper_pos:
                    g_m = float(obs.gripper_pos[side])
                    grip_str = f", grip={g_m * 1000.0:.1f} mm"
                    if grip_cmd_max_m > 0.0 and (
                        g_m < grip_cmd_max_m - 0.002 or g_m > grip_cmd_max_m + 0.002
                    ):
                        grip_str += f" (contract cmd_max={grip_cmd_max_m * 1000.0:.1f} mm, enc_max={grip_enc_max_m * 1000.0:.1f} mm)"
                else:
                    grip_str = ""
                print(f"  - {side} q_deg={np.round(q_deg, 2).tolist()}{pose_note}{grip_str}")

            for cam_role in sorted(obs.cameras.keys()):
                try:
                    frame = obs.cameras[cam_role]
                    depth = np.asarray(frame.depth_m, dtype=np.float32)
                    valid_pct = (
                        float(np.mean(np.isfinite(depth) & (depth > 0.05))) * 100.0
                        if depth.size
                        else 0.0
                    )
                    print(
                        f"  - camera[{cam_role}] shape={tuple(frame.rgb.shape)}, valid_depth={valid_pct:.1f}%"
                    )
                except Exception as exc:
                    print(f"  - camera[{cam_role}] [WARN] read check failed: {exc}")

            print(
                f"[CHECK-ONLY] Dry-run policy act(): {dt_ms:.2f} ms, hold={action.hold}, done={action.done}, meta={action.metadata}"
            )
            if hasattr(transport, "record_check"):
                transport.record_check(action)
            print("[CHECK-ONLY] PASS — zero robot motion issued. Safe to review before --execute.")
            return 0
        finally:
            policy.close()
            transport.disconnect()

    def run_home(
        self,
        *,
        vel_scale: float | None = None,
        open_gripper_first: bool = True,
    ) -> int:
        """Safely open grippers (unless disabled) and smoothly home all robot arms to parked rest pose."""
        transport = self._load_transport()
        eff_vel_scale = float(vel_scale if vel_scale is not None else 0.25)
        if not (0.05 <= eff_vel_scale <= 1.0):
            raise ValueError(f"vel_scale must be in [0.05, 1.0], got {eff_vel_scale}")
        max_vel = float(self.manifest["robot_max_joint_vel_rad_s"]) * eff_vel_scale

        def _handle_signal(signum, _frame):
            print(
                f"\n[SAFETY] Signal {signum} received during --home — halting robot immediately!",
                file=sys.stderr,
            )
            try:
                transport.stop_motion()
            except Exception:
                pass
            raise SystemExit(130)

        prev_int = signal.signal(signal.SIGINT, _handle_signal)
        prev_term = signal.signal(signal.SIGTERM, _handle_signal)
        transport.connect()
        try:
            print(
                f"[HOME] Homing smoothly (max_vel={max_vel:.3f} rad/s, open_gripper_first={open_gripper_first})..."
            )
            transport.home_smooth(max_vel_rad_s=max_vel, open_gripper_first=open_gripper_first)
            obs = transport.get_observation()
            for side, q in sorted(obs.q_pos.items()):
                g_str = (
                    f", grip={obs.gripper_pos[side] * 1000.0:.1f} mm"
                    if side in obs.gripper_pos
                    else ""
                )
                print(f"  - {side} q_deg={np.round(np.degrees(q), 2).tolist()}{g_str}")
            print("[HOME] DONE — robot parked safely.")
            return 0
        except BaseException:
            try:
                transport.stop_motion()
            except Exception:
                pass
            raise
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)
            transport.disconnect()

    def run_execute(
        self,
        *,
        max_steps: int | None = None,
        vel_scale: float | None = None,
        chunk_steps: int | None = None,
    ) -> int:
        """Execute frozen/trial policy on hardware with SIGINT/SIGTERM stop, exception E-stop, and safe folded parking.

        When the hardware transport advertises `supports_trajectory_chunks = True` (e.g. a remote HTTP bridge
        capable of local 100 Hz linear-interpolated trajectory streaming), consecutive pure-motion policy ticks
        are rolled forward and dispatched as smooth hardware chunks — eliminating network RTT stutter while
        immediately syncing with real encoders/cameras on every phase change, deceleration, camera access,
        or gripper closing (closing ticks are sent one at a time against the real jaw reading).
        """
        task_info = self._build_task_info()
        policy = self._load_policy(task_info)
        transport = self._load_transport()
        prev_cmd: dict[str, np.ndarray] = {}
        prev_g_cmd: dict[str, float] = {}
        dt = 1.0 / float(self.manifest["control_hz"])
        eff_vel_scale = float(
            vel_scale if vel_scale is not None else self.manifest.get("default_vel_scale", 1.0)
        )
        if not (0.05 < eff_vel_scale <= 1.0):
            raise ValueError(f"vel_scale must be in (0.05, 1.0], got {eff_vel_scale}")
        self._print_bundle_tier_banner(eff_vel_scale)
        effective_max_steps = (
            int(max_steps)
            if max_steps is not None
            else int(self.contract.get("evaluation", {}).get("max_episode_steps", 1000))
        )
        # A tick counts as free-space cruise once it moves half of what the speed cap allows per tick
        # (at most 0.012 rad). A fixed 0.012 rad is 0.6 rad/s at 50 Hz: an arm capped below that
        # never reached it, so every chunk stayed at 15 ticks and the arm paused 3 times a second.
        cruise_step = min(
            0.012, 0.5 * float(self.manifest["robot_max_joint_vel_rad_s"]) * eff_vel_scale * dt
        )
        if chunk_steps is not None:
            max_chunk_steps = max(1, int(chunk_steps))
        elif getattr(transport, "supports_trajectory_chunks", False):
            max_chunk_steps = 50  # Up to 1.0 s smooth 100 Hz locally-interpolated chunk per segment
        else:
            max_chunk_steps = 1
        aborted = False

        def _handle_signal(signum, _frame):
            nonlocal aborted
            aborted = True
            print(
                f"\n[SAFETY] Signal {signum} received — halting robot motion immediately!",
                file=sys.stderr,
            )
            try:
                transport.stop_motion()
            except Exception:
                pass

        prev_int = signal.signal(signal.SIGINT, _handle_signal)
        prev_term = signal.signal(signal.SIGTERM, _handle_signal)

        transport.connect()
        try:
            policy.reset(task_info)
            if hasattr(transport, "begin_execution"):
                transport.begin_execution()
            last_phase = None
            last_log_bucket = -1
            clock_floor_s = 0.0
            step = 0
            while step < effective_max_steps:
                if aborted:
                    break
                t0 = time.perf_counter()
                obs = transport.get_observation()
                if obs.sim_time_s < clock_floor_s:
                    obs.sim_time_s = clock_floor_s
                clock_floor_s = obs.sim_time_s
                prev_q_ref = {
                    s: prev_cmd.get(s, np.asarray(obs.q_pos[s], dtype=np.float64)).copy()
                    for s in obs.q_pos
                }
                prev_g_ref = {s: prev_g_cmd.get(s, float(g)) for s, g in obs.gripper_pos.items()}

                action = policy.act(obs)
                if aborted:
                    break
                if action.metadata.get("fault"):
                    raise RuntimeError(f"Policy safety hold: {action.metadata['fault']}")
                phase = action.metadata.get("phase")
                log_bucket = step // 150
                if phase != last_phase or (step > 0 and log_bucket > last_log_bucket):
                    q_summary = {
                        s: np.round(np.degrees(q), 1).tolist() for s, q in sorted(obs.q_pos.items())
                    }
                    grip_summary = {
                        s: round(float(g) * 1000.0, 1) for s, g in sorted(obs.gripper_pos.items())
                    }
                    note = action.metadata.get("status")
                    suffix = f" note={note}" if note else ""
                    print(
                        f"[EXECUTE] step={step} phase={phase} arm={action.metadata.get('arm')} "
                        f"grip_mm={grip_summary} q_deg={q_summary}{suffix}",
                        flush=True,
                    )
                    last_phase = phase
                    last_log_bucket = log_bucket

                safe_0 = self._clamp_action(
                    obs, action, dt, vel_scale=eff_vel_scale, prev_cmd=prev_cmd
                )
                if safe_0.hold:
                    step += 1
                    if safe_0.done:
                        print(f"[EXECUTE] Policy signaled done at step {step}.")
                        break
                    sleep_s = dt - (time.perf_counter() - t0)
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    continue

                # Optionally roll pure-motion ticks into a smooth locally-interpolated 100 Hz hardware chunk.
                sides = sorted(safe_0.joint_targets.keys())
                can_chunk = (
                    max_chunk_steps > 1
                    and not safe_0.done
                    and bool(sides)
                    and all(np.asarray(safe_0.joint_targets[s]).ndim == 1 for s in sides)
                    and (effective_max_steps - step) > 1
                    and not _narrows_gripper(safe_0.gripper_targets, prev_g_ref)
                )
                j_delta_0 = max(
                    (
                        float(np.max(np.abs(np.asarray(safe_0.joint_targets[s]) - prev_q_ref[s])))
                        for s in sides
                        if s in prev_q_ref
                    ),
                    default=0.0,
                )
                g_delta_0 = max(
                    (
                        abs(float(safe_0.gripper_targets[s]) - prev_g_ref[s])
                        for s in safe_0.gripper_targets
                        if s in prev_g_ref
                    ),
                    default=0.0,
                )

                if can_chunk and (j_delta_0 >= 4e-4 or g_delta_0 >= 2e-4):
                    q_hist: dict[str, list[np.ndarray]] = {
                        s: [np.asarray(safe_0.joint_targets[s], dtype=np.float64).copy()]
                        for s in sides
                    }
                    g_sides = sorted(set(safe_0.gripper_targets.keys()) | set(prev_g_ref.keys()))
                    g_hist: dict[str, list[float]] = {
                        s: [float(safe_0.gripper_targets.get(s, prev_g_ref.get(s, 0.0)))]
                        for s in g_sides
                    }
                    # Use commanded reference prev_q_ref (not raw obs.q_pos) so steady-state gravity droop
                    # never injects a fake velocity spike (e.g. 0.6 deg / 0.02s = 0.52 rad/s) on k=1!
                    q_prev_prev = {s: prev_q_ref[s].copy() for s in obs.q_pos}
                    q_prev = {
                        s: np.asarray(
                            safe_0.joint_targets.get(s, prev_q_ref[s]), dtype=np.float64
                        ).copy()
                        for s in obs.q_pos
                    }
                    g_prev = {s: g_hist[s][-1] for s in g_sides}
                    j_delta_prev = j_delta_0
                    pure_grip = j_delta_0 < 4e-4
                    # Fast free-space glides up to max_chunk_steps (1.0 s); slow near-contact stays <= 0.30 s;
                    # pure gripper (opening) strokes ramp cleanly in one chunk (<= 0.50 s) then verify real
                    # jaw settle. Closing strokes never chunk (see _narrows_gripper).
                    cap = (
                        25
                        if pure_grip
                        else (
                            max_chunk_steps
                            if j_delta_0 >= cruise_step
                            else min(15, max_chunk_steps)
                        )
                    )
                    cap = min(cap, effective_max_steps - step)
                    last_safe = safe_0

                    k = 1
                    while k < cap:
                        if aborted:
                            break
                        cam_proxy = _TrackingCameraProxy(obs.cameras)
                        obs_k = Observation(
                            step=obs.step + k,
                            sim_time_s=obs.sim_time_s + k * dt,
                            q_pos={s: q_prev_prev[s].copy() for s in q_prev_prev},
                            q_vel={s: (q_prev[s] - q_prev_prev[s]) / dt for s in q_prev},
                            gripper_pos=dict(obs.gripper_pos),
                            cameras=cam_proxy,
                        )
                        act_k = policy.act(obs_k)
                        if act_k.metadata.get("fault"):
                            raise RuntimeError(f"Policy safety hold: {act_k.metadata['fault']}")
                        safe_k = self._clamp_action(
                            obs_k, act_k, dt, vel_scale=eff_vel_scale, prev_cmd=prev_cmd
                        )
                        if safe_k.hold or not all(
                            s in safe_k.joint_targets
                            and np.asarray(safe_k.joint_targets[s]).ndim == 1
                            for s in sides
                        ):
                            last_safe = safe_k
                            break
                        j_delta_k = max(
                            float(np.max(np.abs(np.asarray(safe_k.joint_targets[s]) - q_prev[s])))
                            for s in sides
                        )
                        g_delta_k = max(
                            (
                                abs(float(safe_k.gripper_targets.get(s, g_prev[s])) - g_prev[s])
                                for s in g_sides
                            ),
                            default=0.0,
                        )
                        closing_k = _narrows_gripper(safe_k.gripper_targets, g_prev)
                        for s in sides:
                            q_s = np.asarray(safe_k.joint_targets[s], dtype=np.float64).copy()
                            q_hist[s].append(q_s)
                        for s in g_sides:
                            g_s = float(safe_k.gripper_targets.get(s, g_prev[s]))
                            g_hist[s].append(g_s)
                        q_prev_prev = q_prev
                        q_prev = {
                            s: np.asarray(
                                safe_k.joint_targets.get(s, q_prev[s]), dtype=np.float64
                            ).copy()
                            for s in q_prev
                        }
                        g_prev = {s: g_hist[s][-1] for s in g_sides}
                        last_safe = safe_k

                        # Promote cap automatically once initial acceleration reaches free-space cruise speed.
                        if not pure_grip and j_delta_k >= cruise_step:
                            cap = min(max_chunk_steps, effective_max_steps - step)

                        if (
                            cam_proxy.accessed
                            or closing_k
                            or safe_k.done
                            or safe_k.metadata.get("phase") != phase
                            or (pure_grip and g_delta_k < 2e-4)
                            or (
                                not pure_grip
                                and j_delta_k < 0.0012
                                and j_delta_k <= j_delta_prev
                                and g_delta_k < 2e-4
                            )
                        ):
                            break
                        j_delta_prev = j_delta_k
                        k += 1

                    if aborted:
                        break  # A signal came while the chunk was planned: do not send it.
                    chunk_len = len(q_hist[sides[0]])
                    for s in g_sides:
                        prev_g_cmd[s] = g_hist[s][-1]
                    if chunk_len > 1:
                        clock_floor_s = max(clock_floor_s, obs.sim_time_s + (chunk_len - 1) * dt)
                        chunk_action = Action(
                            joint_targets={s: np.stack(q_hist[s], axis=0) for s in sides},
                            gripper_targets={s: g_hist[s] for s in g_sides},
                            hold=False,
                            done=last_safe.done,
                            metadata=dict(last_safe.metadata),
                        )
                        transport.send_action(chunk_action)
                    else:
                        transport.send_action(safe_0)
                    step += chunk_len
                    if last_safe.done:
                        print(f"[EXECUTE] Policy signaled done at step {step}.")
                        break
                    continue

                if aborted:
                    break
                for s, g_val in safe_0.gripper_targets.items():
                    prev_g_cmd[s] = float(g_val)
                transport.send_action(safe_0)
                step += 1
                if safe_0.done:
                    print(f"[EXECUTE] Policy signaled done at step {step}.")
                    break
                sleep_s = dt - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
            if not aborted:
                transport.park()
            return 130 if aborted else 0
        except BaseException:
            try:
                transport.stop_motion()
            except Exception:
                pass
            raise
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)
            policy.close()
            transport.disconnect()
