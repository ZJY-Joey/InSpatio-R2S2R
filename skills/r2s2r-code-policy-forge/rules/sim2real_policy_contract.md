---
name: sim2real-policy-contract
trigger: always_on
description: >-
  Mandatory 100% sim-real policy identity, zero privileged state, read-only vendor
  boundaries, and human-in-the-loop --check-only hardware safety rules.
---

# Sim2Real Policy Contract & Hardware Safety Rules

Follow these mandatory rules for every task developed in `the r2s2r code-policy harness`.

## 1. 100% Sim-to-Real Policy Identity
- **Zero simulation-only forks or real-hardware hotfixes**: perception, task dispatch, grasp/motion planning, failure recovery, and placement MUST run the exact same `PolicyBase` code path in MuJoCo simulation and on real hardware.
- **Zero privileged simulation state inside any policy**: policies may ONLY consume the declared `Observation` fields (calibrated RGB-D frames, joint/gripper encoders, optional tactile/wrench sensors, and static robot kinematics/FK/IK from the contract). Never read `MjData` object poses, names, contact flags, or hidden judge values inside policy code.
- **Sim-first root-cause fixes**: whenever a physical hardware test exposes a failure (stereo bleed, flat/glossy miss, crowded-container collision, empty-table false grasp, servo jitter), reproduce that exact failure regime in MuJoCo first, fix the shared policy once, pass all dev + sealed gates, and ONLY then re-freeze and deploy.

## 2. Read-Only Vendor & Platform Hardware Boundaries (Reuse Adapters First!)
- **Never modify** vendor driver repositories, firmware configs, calibration repositories, or shared asset stores declared under `hardware.read_only_repos` in `task_contract.yaml`.
- **Platform-owned hardware layer**: reuse built-in reference adapters under `src/r2s2r/code_policy/transports/` (e.g. `src/r2s2r/code_policy/transports/piper.py` for AgileX Piper) or the generic 4-callback 100 Hz template (`src/r2s2r/code_policy/transports/http_100hz.py`) for any other robot arm (Franka, UR, YAM, SO-101, xArm, G1, etc.). **Policy agents MUST NOT modify `src/r2s2r/code_policy/transports/` or `src/r2s2r/code_policy/real_worker.py`**, and MUST NOT reinvent multi-terminal ceremonies, receipt lockouts, or raw hardware scripts bypassing `RealRobotWorker`.

## 3. Physical Hardware Modes (`sim_only` / `protocol_doc_readonly` / `agent_readonly_discovery`) & Safety Gate
- **Hardware communication specs are optional, never mandatory**:
  - `sim_only` (default when no hardware protocol is supplied): stay strictly in MuJoCo simulation and never attempt physical hardware connections or execution.
  - `protocol_doc_readonly`: read `hardware.protocol_doc`, `read_only_repos`, and actuator/calibration JSONs up front so control rate, firmware velocity caps, gripper units, folded startup pose, and streaming chunk format match real hardware 1:1 from Day 1.
  - `agent_readonly_discovery` (ONLY when the user explicitly sets `hardware.allow_agent_readonly_probe: true`): the agent may connect to the hardware bridge/host in **strict passive read-only mode** (`GET /health`, `GET /state`, `ros2 topic list/info`, inspecting SDK docs) to author `docs/hardware_protocol.md` and `HardwareTransport` itself.
- **STRICTLY FORBIDDEN in all modes**: never send motion, prepare, home, or commanding-enable requests to physical hardware while developing or debugging a policy, and **never write ad-hoc raw scripts that bypass `RealRobotWorker`**.
- **Two-Tier Sanctioned Hardware Handoff** (both enforce zero-privilege AST auditing, SHA-256 policy & transport integrity, `RealRobotWorker` 100 Hz trajectory chunking & velocity caps, `SIGINT`/exception `stop_motion`, and human-operated `--check-only` -> `--execute` / `--home`):
  1. **Production Release (`r2s2r code-policy freeze` -> `deliverables/<run_id>/`)**: requires passing 100% of `r2s2r code-policy gate --split sealed`.
  2. **Stage-1 / Supervised Intermediate Hardware Trial (`r2s2r code-policy export-trial [--stage stage1] --allow-unsealed-trial` -> `trials/<run_id>_trial/`)**: enables rapid Stage-1 real-robot validation without mutating `task_contract.yaml` or `binding.json`. Still requires intact `binding.json`/ledger, zero-privilege AST pass, and **`safety_rate == 100%`** on the evaluated `dev` stage/scope; defaults to conservative `--vel-scale 0.75` and never writes into `deliverables/`.
- Always hand the operator explicit three-command runbooks:
  1. `python deploy_real.py --check-only` (arms remain parked; Day-0 telemetry check for RTT, `q_deg`, physical gripper ceiling, and cameras).
  2. `python deploy_real.py --execute` (capped below hardware speed limits, automatic 100 Hz chunking when supported, `SIGINT`/`SIGTERM` immediate `stop_motion`).
  3. `python deploy_real.py --home` (safe recovery homing: opens grippers safely first, cosine-ramps smoothly to `park_rest_q_deg` with a `0.2 s` stationary tail).
- **Separate gripper command vs. encoder feedback ceilings & closed-loop jaw gating**: clamp outbound commands to `gripper.max_opening_m` (e.g. `0.088–0.090 m`), validate inbound encoder readings against `gripper.encoder_max_opening_m`, and wait for **physical encoder completion** on close, release (after slow unwind), and final park (`PhysicalGripperGate`).
- Enforce `q_meas` resume ramping (`max(|q_cmd[0] - q_meas|) > 0.008 rad`) after any camera/compute pause so servo lag never triggers firmware velocity faults.

## 4. Simulation-Reality Fidelity Prerequisites
- **Audit all visual STL meshes** via `r2s2r code-policy audit-assets` before trusting simulated depth cameras (prevents USD `doubleSided=True` inward-normal backface culling).
- **1:1 power-on (`startup_q_deg`) & folded park (`park_rest_q_deg`) parity**: if physical hardware powers on at a mechanical zero pose (e.g. `[0, 0, 0, 0, 0, 0]°`) distinct from a limit-padded park pose (e.g. `[0, 3, -3, 0, 0, 0]°`), declare both `startup_q_deg` and `park_rest_q_deg`, initialize simulation from `startup_q_deg`, and accept both poses in hardware startup checks. Never lift an idle arm unnecessarily.
- **Calibrate sensor & actuator perturbations**: every serious policy must pass realistic depth noise/bleed, dropout, lighting/color shift, extrinsic jitter, finite gripper rate/ceiling, static gravity droop, and friction/mass perturbation regimes (`sim_helpers.py`) before hardware handoff.
