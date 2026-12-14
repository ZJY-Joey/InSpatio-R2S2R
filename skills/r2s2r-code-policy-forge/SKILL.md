---
name: r2s2r-code-policy-forge
description: >-
  Master autonomous Sim2Real policy development workflow for the r2s2r code-policy harness.
  Use whenever a user provides a task_contract.yaml (robot URDF/MJCF, assets, cameras, task
  specification, acceptance criteria) and wants an AI agent CLI to validate inputs, build or
  iteratively optimize a zero-privilege MuJoCo policy until all dev and sealed acceptance gates
  pass, and freeze a deployable real-robot handover bundle.
---

# Sim2Real Policy Forge — Autonomous 7-Phase Development Loop

You are operating inside **the r2s2r code-policy harness**, a task-independent Sim2Real policy station. Your mission is to take a user's standardized task directory (`<task_dir>/task_contract.yaml` + assets) and autonomously iterate in MuJoCo simulation until the candidate policy passes **all development regimes AND the sealed held-out acceptance gate**, then freeze a ready-to-deploy hardware bundle.

> **Where things are in this repository**
> - Commands: `r2s2r code-policy <command>` (`pip install -e ".[mujoco]"`). Engine: `src/r2s2r/code_policy/`. Policy interfaces and primitives: `src/r2s2r/policies/code_policy/`.
> - A task directory (`<task_dir>`) is the user's own folder **outside this repository**; create one with `r2s2r code-policy init <task_dir>`. Never commit task directories, `runs/`, `deliverables/` or `trials/` here.
> - Know-how cards: `r2s2r code-policy cards <keyword>`. Input specification: `docs/code_policy/INPUT_SPEC.md`. Worked example: `examples/01_desktop_quickstart/code_policy_6dof/`.
> - Changing files of this repository itself also follows `AGENTS.md` and the directory conventions; writing a policy in a task directory does not touch them.
> - Staged release on hardware (AGENTS.md rule 20) maps to: `--check-only` = shadow (compute only), `export-trial` with a reduced `--vel-scale` = low-speed supervised, a frozen bundle's `--execute` = normal. A person runs each step.

> **Before starting**, obey both mandatory rules:
> - `rules/sim2real_policy_contract.md` (100% sim-real identity, zero privileged state, hardware safety)
> - `rules/anti_reward_hacking.md` (contract immutability, dev/sealed separation, hash-linked ledger)

---

## Phase 1: Contract Intake, Hardware Protocol Study & Asset Fidelity Validation
1. Inspect `<task_dir>/task_contract.yaml` and confirm all required sections exist: `robot`, `assets`, `sensors`, `task`, `policy_io`, `acceptance_criteria`, and `hardware` (see `docs/code_policy/INPUT_SPEC.md`).
   - **Recommended staged progression (`evaluation.stages`)**: define a `stage1` milestone (e.g., core nominal + key perception regime, `required_safety_rate: 1.0`, `min_episode_pass_rate: 0.85–0.90`) inside the SAME `task_contract.yaml` so you can qualify a fast Stage-1 hardware trial via `--stage stage1` **without ever editing acceptance criteria or rebinding `binding.json`**.
2. **Handle Real-Hardware Mode & Reuse Standard Adapters First (ANY Robot Arm)**:
   - **Reuse Built-in / Generic Adapters First**: check `src/r2s2r/code_policy/transports/` (e.g., `src/r2s2r/code_policy/transports/piper.py` for AgileX Piper) or wire only **4 callbacks** into `src/r2s2r/code_policy/transports/http_100hz.py` (`RobotDriverHooks` + `Http100HzHardwareTransport`, works for Franka/UR/YAM/SO-101/xArm/G1) or subclass `HardwareTransport` directly for local USB/CAN SDK arms. **Never modify `src/r2s2r/code_policy/transports/` or `real_worker.py`**, and never reinvent custom bridges or multi-terminal ceremonies.
   - **`sim_only`** (no hardware protocol provided): proceed cleanly in simulation only; skip real-robot execution steps at the end.
   - **`protocol_doc_readonly`**: read `hardware.protocol_doc` and any read-only bridge/SDK reference up front to align control Hz, streaming vs. RPC transport, firmware joint speed caps, gripper opening convention, folded startup pose (`startup_q_deg` / `park_rest_q_deg`), camera optical frame, and E-stop endpoints BEFORE designing the simulation or policy.
   - **`agent_readonly_discovery`** (only if user explicitly set `allow_agent_readonly_probe: true`): passively probe read-only telemetry/topics/SDK docs (zero motion/enable commands!) to draft `docs/hardware_protocol.md` and verify actual startup pose and full-open gripper encoder reading.
   - **Hard Safety Rule (`read_only_until_frozen`)**: in ALL modes, do **NOT** send any motion, prepare, home, or commanding-enable request to physical hardware before Phase 5.5 (`export-trial`) or Phase 6 (`freeze`) finishes and the human explicitly approves live testing!
3. **Phase 1.5 — Auto-Build MuJoCo Scene & `backend.py` (when the user only supplied raw URDF + meshes + calibration + task description)**:
   - If `evaluation.backend` still points to the unimplemented `backend_template.py` (`NotImplementedError` in `grade()`), FIRST assemble `<task_dir>/assets/scene.xml` and `<task_dir>/backend.py` from the user's raw URDF/MJCF, meshes, `items_catalog.json`, `camera_calibration.json`, and `task_contract.yaml` (following [asset fidelity and calibration](references/asset-audit.md)).
   - **Reuse `r2s2r.code_policy.sim_helpers` (Avoid Classic MuJoCo Sim2Real Traps!)**:
     - `ActuatorFidelitySimulator` (`HardwareFidelityConfig`): simulate finite gripper close/open rate (e.g. `40–60 mm/s`), physical jaw ceiling slightly below command max (e.g. `0.97 * max_open`), and static unloaded/loaded joint droop (`1°–2.5°`) in `sim2real` stress regimes so real-hardware timing & droop bugs surface IN SIMULATION!
     - `inject_oblique_wall_bleed()`: inject realistic front+back container inner-wall depth bleed in stress regimes.
     - `scale_effective_friction()`: scale both `geom_friction` AND explicit `pair_friction` so friction randomization actually takes effect.
     - `is_cleanly_inside_container()`, `check_container_safety()`, and `check_end_of_episode_park()`: prevent dual-rim straddling false positives, avoid micro-contact noise traps, and verify end-of-episode arm homing + gripper-open parking.
   - **Mandatory Backend Performance Standard (`LazyCameraMap`)**:
     - ALWAYS wrap camera rendering in `r2s2r.policies.code_policy.interfaces.LazyCameraMap({role: render_fn})` inside `Observation(cameras=...)` so RGB-D frames render **on demand** only on the steps when the policy actually reads `obs.cameras[role]` / `obs.get_camera(role)`.
     - NEVER eagerly render all RGB-D cameras at 640×480 on every 50 Hz physics step (that causes 180–300 s/episode stalls when trajectory-chunk policies read <1% of steps!). Target `< 10 s/episode` wall time on CPU+EGL.
   - **Physically Grounded Safety Grading Rubric (`grade()`) — Avoid Over-Strict Microscope Traps**:
     - Grade **post-settle** physical outcome (after final release + settle window) and strictly disjoint `dev_regimes` vs. `sealed_regimes`.
     - **CRITICAL LESSON**: Auto-generated judges often fail even proven real-robot policies (`0%` pass rate!) when they mark normal physical manipulation contacts as fatal safety violations. Follow this exact physical calibration table:
       - **Real Safety Violations (MUST enforce at 100%)**:
         - Container tipped (`tilt > 15°`) or violently shifted/dragged (`> 35–40 mm` outside scripted dynamic moves),
         - Hard destructive impact (`robot-container > 12–15 N` or `robot-table crush > 12 N`),
         - Self-collision / inter-arm collision, item knocked off table, empty-table container grasp, or firmware overspeed/invalid commands.
       - **Normal Manipulation Physics (DO NOT mark as fatal safety violation!)**:
         - `< 0.01 N` solver contact-margin noise or finger-bevel / non-pad grazing (`non_pad_item_contact`) during grasp alignment,
         - Light fingertip/pad brush on the tabletop (`< 10 N`) when picking ultra-flat (`15–20 mm`) objects,
         - Gentle inside-bin release (`40–95 mm` above bin floor while clearly inside the bin opening — NEVER fail at `35 mm`!),
         - Normal parallel-jaw self-centering (`8–25 mm` lateral slide) when closing jaws on a lightweight tabletop box,
         - Slight jostling (`< 35 mm`, still upright & inside bin) of pre-filled items, or a placed item resting gently against an inner bin wall after settling inside the bin.
   - **Realistic Episode Step Budget (`max_episode_steps`)**:
     - Size `max_episode_steps` from actual `control_hz` and `max_joint_vel_rad_s` with `>= 1.5×` safety margin (e.g., for 2-item pick-and-place or drop-recovery/cross-relay at 50 Hz under `0.28 rad/s`, allocate **`4000–5000` steps** = `80–100 s`, NOT a tight `2500` steps = `50 s`!).
   - **Human sign-off before binding**: present a concise **Judge Threshold Table** (exact success predicate, every safety violation trigger & numeric threshold, regimes, and `max_episode_steps`) so the user verifies the judge matches physical reality BEFORE running `r2s2r code-policy validate` to lock `binding.json`. Once bound, NEVER weaken `backend.py`, weaken `task_contract.yaml`, or silently fork `epochs/` / derivative task directories with relaxed judges!
4. Set `TASK_DIR` to the absolute path of the task directory and run both checks after approval.
   ```bash
   r2s2r code-policy validate "$TASK_DIR"
   r2s2r code-policy audit-assets "$TASK_DIR"
   ```
5. If any required asset is missing, uncalibrated, or fails STL outward-normal checks (`signed_vol <= 0` or `outward_frac < 0.75` on solid meshes), resolve it first following the playbook on [asset fidelity and calibration](references/asset-audit.md) and card `src/r2s2r/code_policy/assets/cards/stl_inverted_normals.md`.
6. Confirm `binding.json` was generated with the SHA-256 contract & backend digests. Do **not** alter acceptance thresholds or the judge afterward.

## Phase 2: Strategy Selection (Multi-Paradigm Contract)
Inspect `task_contract.yaml` (`policy_io`, `task.paradigm_preference`, `acceptance_criteria.max_step_latency_ms`):
- **Default for structured tabletop manipulation (pick/place/bin/sorting/kitting with calibrated RGB-D)**: start with **Zero-Token Classical RGB-D + Kinematics (`r2s2r.policies.code_policy.classical`)**. It delivers deterministic real-time latency, zero API cost, explicit obstacle geometry, and zero-shot Sim2Real transfer.
  - Load [RGB-D perception](references/perception-rgbd.md) and [bimanual control](references/bimanual-control.md) before writing code.
- **Tasks that need learned control** (contact-rich, dexterous, deformable, demonstration-driven): outside this harness. Point the user to the [StarVLA training guide](../../src/r2s2r/train/starvla/README.md) and stop.
- Every policy MUST subclass `r2s2r.policies.code_policy.interfaces.PolicyBase` and touch ONLY `Observation` fields — never MuJoCo internals.

## Phase 3: Implement Clean Zero-Privilege Stage-1 Baseline (Reuse Articulated Primitives!)
1. Place candidate policies in `<task_dir>/policies/<candidate_name>.py`.
2. **Start from the Real 6-DOF Reference Blueprint** (`examples/01_desktop_quickstart/code_policy_6dof/policies/articulated_classical.py`) and **reuse `r2s2r.policies.code_policy.classical` building blocks** instead of rewriting fragile state-machine glue from scratch:
   - **`MuJoCoArmKinematics`** (robot-only MJCF): call `verify_tool_geometry(q_ref)` at startup to verify exact tool axes & pinch offset (zero frame guesswork!), use `solve_ik_with_radial_tilt()` for wrist-limit fallback, `link_positions()` for FK point masking, and `check_trajectory_collision()` for collision sweeps.
   - **`JointArrivalMonitor`** + **`payload_carry_speed()`**: 3-tier deadlock-proof arrival tolerant to real PD gravity droop + continuous via-point blending + height-aware anti-swing carry speed.
   - **`PhysicalGripperGate`** (`GripperGateConfig.from_contract(robot)`): physical encoder close-stall wait, `release` command-snap + slow-unwind full-open wait, and open-jaw final park verification (auto-skips on gripless arms).
   - **`sample_diverse_bin_slots()`** + **`verify_release_clears_container()`** + **`BinWaitTracker`**: oblique front/back wall-bleed filtering, spatially diverse slots, 3D wall clearance, and deadlock-proof `wait_bin`.
   - **`EmptyTableGuard`**: suppresses empty-table count while retiring arm(s) occlude the scene camera.
   - Always populate `Action.metadata = {"phase": ..., "arm": ..., "status": ...}` so `r2s2r code-policy diagnose` and `RealRobotWorker` render clean live phase timelines!
3. Set `POLICY` to the absolute path of the candidate file in `"$TASK_DIR/policies"`. Diagnose one seed before running the Stage 1 evaluation.
   ```bash
   r2s2r code-policy diagnose "$TASK_DIR" --policy "$POLICY" --split dev --seed 101
   r2s2r code-policy eval "$TASK_DIR" --policy "$POLICY" --split dev --stage stage1 --workers 4
   ```

## Phase 4: Staged Development Evaluation (`--stage stage1` -> full `--split dev`)
Run the deterministic Common Random Numbers (CRN) development suite using parallel workers:
```bash
# Fast Stage-1 qualification (core baseline regimes, no contract edits needed!):
r2s2r code-policy eval "$TASK_DIR" --policy "$POLICY" --split dev --stage stage1 --workers 4

# Instant 1-seed forensic diagnosis on ANY failure (eliminates throwaway debug scripts!):
r2s2r code-policy diagnose "$TASK_DIR" --policy "$POLICY" --split dev --seed 102

# Full dev regression suite across CPU cores (spawn-safe, deterministic CRN order, with timeout watchdog):
# IMPORTANT: Run only ONE `--workers` pool at a time (`workers <= cpu_count // 2`) to avoid CPU/EGL thrashing!
r2s2r code-policy eval "$TASK_DIR" --policy "$POLICY" --split dev --workers 4 --episode-timeout 120
```
Every run automatically:
- Streams live per-episode progress (`[k/N] regime seed=S PASS/FAIL ... (wall_s)`) and prints Top failure reasons & safety violations,
- Profiles wall-clock latency (`mean_ms`, `p95_ms`, **`max_step_ms`**) and emits `[SLOW ACT WARN]` immediately if any single `act()` call exceeds `3 s` (protecting against real-hardware 100 Hz heartbeat timeouts!),
- Warns (`[PERF WARN]`) if mean episode wall time exceeds `15 s` (usually eager per-step camera rendering — switch to `LazyCameraMap`!),
- Enforces single-thread BLAS inside spawned workers (`OPENBLAS_NUM_THREADS=1`),
- Appends an immutable hash-linked record to `<task_dir>/runs/campaign_ledger.jsonl`,
- Saves per-episode failure diagnostics and scorecards.

## Phase 5: Root-Cause Diagnosis & Know-How-Driven Iteration Loop
Repeat until Stage-1 qualifies (then iterate through Stage-2 until **100% of full `dev` acceptance criteria pass with safety margin**):
1. Run **`r2s2r code-policy diagnose <task_dir> --policy <candidate>.py --split dev --seed <failing_seed>`** FIRST (never write ad-hoc throwaway probe scripts when `diagnose` already gives phase timeline, longest stall, gripper trajectory, end-of-episode park check, and auto-matched Experience Cards!).
   - **Text-only models**: rely directly on `r2s2r code-policy diagnose` (or `--json`), structured JSON scorecards, and `r2s2r code-policy cards <keyword>` — visual image inspection is optional, never required.
   - **Multimodal models**: optionally also inspect rendered RGB-D frames or rollout videos for subtle grazing contacts.
2. Match the failure mode against [`src/r2s2r/code_policy/assets/cards/INDEX.md`](../../src/r2s2r/code_policy/assets/cards/INDEX.md) (14 battle-tested cards) before guessing patches:
   - Missing flat/glossy item → `src/r2s2r/code_policy/assets/cards/flat_glossy_rgb_depth.md`
   - Lying box appears stretched/offset → `src/r2s2r/code_policy/assets/cards/d435_top_slice_bleed.md`
   - Reaching behind container hits wall or jams wrist → `src/r2s2r/code_policy/assets/cards/lying_long_behind_bin_45deg.md`
   - Gripper scrapes container or neighbor object → `src/r2s2r/code_policy/assets/cards/obb_no_scrape_grasp.md`
   - Placing into pre-filled / crowded container overflows → `src/r2s2r/code_policy/assets/cards/crowded_bin_2d_slot_height.md`
   - Robot grasps container after table is empty → `src/r2s2r/code_policy/assets/cards/empty_table_bin_grasp_lock.md`
   - Dual arms wait serially instead of overlapping → `src/r2s2r/code_policy/assets/cards/bimanual_zero_wait_overlap.md`
   - Moving container mid-transit/lowering or mid-air drop → `src/r2s2r/code_policy/assets/cards/dynamic_disturbance_preopen_gate.md`
   - Real hardware jerky / `[MAX_VEL]` fault → `src/r2s2r/code_policy/assets/cards/stream_100hz_smooth_control.md`
   - Real PD gravity droop hangs `wait_arrived` / phantom chunk / tall swing → `src/r2s2r/code_policy/assets/cards/real_servo_droop_arrived_and_phantom_chunk.md`
   - Gripper lifts early / drags item during slow unwind / parks half-closed → `src/r2s2r/code_policy/assets/cards/physical_gripper_encoder_close_release_wait.md`
   - Oblique D435 front/back wall bleed / wall hit / false `relay` / `wait_bin` hang → `src/r2s2r/code_policy/assets/cards/bin_interior_bleed_3d_wall_guard_and_wait_bin.md`
   - Stops after 1 item (retiring occlusion) or skips transverse box at wrist stop → `src/r2s2r/code_policy/assets/cards/multi_item_retiring_occlusion_and_j5_tilt.md`
3. Fix the **root geometric/algorithmic cause** in the shared policy (never tune seed-specific hacks).
4. Re-run `r2s2r code-policy eval --split dev` on both the targeted failure regime AND the full regression suite, verifying paired CRN improvement via `r2s2r code-policy ledger <task_dir>`.
5. If a genuinely new Sim2Real edge case surfaces (e.g., an unhandled object geometry or disturbance), add a dedicated stress test in `dev` and distill the fix back into `src/r2s2r/code_policy/assets/cards/`.

## Phase 5.5: Stage-1 Fast Real-Hardware First Flight (`export-trial`) & Stage-1.5 Sim Feedback
Once **Stage-1** clears its milestone (`safety_rate == 100%`, core pass rate `>= 85–90%`), validate on real hardware EARLY before investing days on rare corner cases:
1. Do **NOT** write raw scripts bypassing `RealRobotWorker`, and do **NOT** weaken `task_contract.yaml` or touch `deliverables/`.
2. Verify Stage-1 passes (`r2s2r code-policy eval <task_dir> --policy <candidate>.py --split dev --stage stage1 --workers 4`).
3. Export an isolated, conservatively speed-capped Stage-1 trial bundle into `trials/<run_id>_trial/`:
   ```bash
   r2s2r code-policy export-trial "$TASK_DIR" --policy "$POLICY" --stage stage1 --allow-unsealed-trial --vel-scale 0.75
   ```
4. Hand the operator `trials/<run_id>_trial/TRIAL_HANDOFF_REPORT.md` (`--check-only` Day-0 profile first, then supervised `--execute`, plus `--home` recovery if needed).
5. **Stage-1.5 Reality Feedback**: fold real hardware observations from `--check-only` & Stage-1 trial (actual RTT, physical jaw ceiling, jaw unwind speed, gravity droop, lighting/wall bleed) into `sim_helpers.py` / `task_contract.yaml` config so simulation catches those issues permanently, then proceed to **Stage-2** (unlock remaining regimes without regressing Stage-1 -> Phase 6 `sealed gate` + `freeze`).

## Phase 6: Sealed Held-Out Gate & Policy Freeze
Only after `--split dev` clears all criteria:
1. Run the independent sealed held-out evaluation and hard acceptance gate:
   ```bash
   r2s2r code-policy gate "$TASK_DIR" --policy "$POLICY" --split sealed --workers 4
   ```
2. If `gate` fails, inspect only the aggregate failure category / regime gap, generalize the underlying policy mechanism (never overfit to sealed seeds), re-verify on `dev`, and re-run `gate`.
3. Once `gate` returns exit code `0`, freeze an immutable deployment bundle:
   ```bash
   r2s2r code-policy freeze "$TASK_DIR" --policy "$POLICY"
   ```
   This exports `deliverables/<run_id>/` containing:
   - `manifest.json` (SHA-256 of contract, policy, and sealed scorecard),
   - `policy/` (frozen runtime module with zero simulator dependencies),
   - `deploy_real.py` (wired to `RealRobotWorker` + user's `HardwareTransport`),
   - `HANDOFF_REPORT.md` (verification scorecard + staged safety runbook).

## Phase 7: Staged Real-Hardware Handoff (Human-Operated)
Present the operator with exact, copy-pasteable commands from `HANDOFF_REPORT.md`:
1. Start hardware driver/bridge (reusing `src/r2s2r/code_policy/transports/` or `src/r2s2r/code_policy/transports/http_100hz.py`, keeping vendor repos untouched).
2. Run `python deliverables/<run_id>/deploy_real.py --check-only` (arms stay parked; confirm Day-0 RTT, `trajectory_chunks`, startup pose, physical gripper ceiling, and detections).
3. Run `python deliverables/<run_id>/deploy_real.py --execute` starting from conservative `--vel-scale` if desired, escalating after visual confirmation.
4. Keep `python deliverables/<run_id>/deploy_real.py --home` handy for safe recovery homing (opens grippers safely first, then cosine-ramps to parked pose).
5. Report clearly what was verified in MuJoCo simulation vs. pending physical validation.
