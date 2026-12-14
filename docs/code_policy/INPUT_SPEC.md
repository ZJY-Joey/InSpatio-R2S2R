# User Input Specification (`docs/code_policy/INPUT_SPEC.md`)

Prepare the five input categories below in `<task_dir>/`. Open the repository root in any coding agent that can read files and run shell commands. Ask it to read [`AGENTS.md`](../../AGENTS.md) and the [code-policy skill](../../skills/r2s2r-code-policy-forge/SKILL.md) before building the MuJoCo simulation and developing the policy. Freeze the policy only after it passes the sealed gate.

> **Quick scaffold**: run `r2s2r code-policy init <task_dir> --name <my_task>` to generate the starter folder layout.

---

## Required User Input Directory Layout

```text
<task_dir>/
├── task_contract.yaml                # [REQUIRED] Master contract: robot, assets, sensors, task, acceptance criteria, hardware
├── assets/
│   ├── robot.urdf  (or robot.xml)    # [REQUIRED] Robot kinematic & collision model + meshes
│   ├── meshes/                       # [REQUIRED] Container & object visual/collision STLs or OBJs (or USD sources)
│   ├── camera_calibration.json       # [REQUIRED] Fixed & wrist camera intrinsics K + extrinsics T_world_optical / T_link_optical
│   └── items_catalog.json            # [RECOMMENDED] Per-object mass, friction, dimensions, difficulty tags
├── backend.py                        # [OPTIONAL*] MuJoCo TaskBackend + hidden post-settle judge (the agent can generate these in Phase 1.5)
├── hardware_bridge.py                # [OPTIONAL] HardwareTransport connecting frozen policy to your real robot (see src/r2s2r/code_policy/transports/)
└── policies/                         # [AGENT-MANAGED] Candidate zero-privilege policies
```

\* **If you have no `backend.py` yet**, supply `task_contract.yaml`, the robot URDF/MJCF, meshes with `items_catalog.json`, and `camera_calibration.json`. Ask the agent to follow Phase 1.5 of the skill to build `scene.xml` and `backend.py`. Review and approve the physical checks in `grade()` and the test regimes before the agent runs `r2s2r code-policy validate` to write the SHA-256 binding in `binding.json`. Policy optimization starts after binding.

---

## 1. Robot Model (`robot.urdf` or `robot.xml`)

- **Formats supported**: MuJoCo MJCF (`.xml`, preferred) or URDF (`.urdf` with local mesh paths).
- **Mandatory parameters in `task_contract.yaml -> robot`**:
  - `sides`: `["right"]` (single-arm) or `["left", "right"]` (dual-arm).
  - `dof_per_arm`: integer joint DOF per arm (e.g., `6` or `7`).
  - `startup_q_deg` *(optional)* & `park_rest_q_deg`: **exact** physical power-on pose (`startup_q_deg`, e.g. `[0, 0, 0, 0, 0, 0]` mechanical fold) and end-of-cycle parked pose (`park_rest_q_deg`, e.g. `[0, 3, -3, 0, 0, 0]` padded off joint limits). If omitted, `startup_q_deg` defaults to `park_rest_q_deg`; simulation resets and hardware bridge checks should accept both poses. In this example, the 3° offsets in the parked pose must not cause the bridge to reject a valid cold start.
  - `max_joint_vel_rad_s`: software cap set slightly below firmware speed limit (e.g., `0.28` for a `0.30 rad/s` firmware cap).
  - `gripper.min_opening_m`, `gripper.max_opening_m` *(command ceiling)*, `gripper.encoder_max_opening_m` *(physical sensor feedback ceiling — e.g. `0.105 m` for a `100 mm` jaw that naturally reads `99.6–99.7 mm` when fully open; never reject valid open-jaw encoders using the command ceiling!)*, and `gripper.jaw_tip_offset_from_flange_m`.
  - `base_poses_world_m`: calibrated base `(x, y, z)` per arm in the shared world frame.

---

## 2. Scene, Container & Object Assets (`assets/meshes/` + `items_catalog.json`)

- **Mesh hygiene rules**:
  - Export visual meshes as binary STL/OBJ with bottom-center local origin (`z = 0`).
  - Every solid object mesh MUST pass `r2s2r code-policy audit-assets` (`signed_vol_cm3 > 0`, `outward_frac >= 0.75`, `top_up_frac >= 0.50`) to prevent MuJoCo backface culling on `doubleSided=True` USD exports.
  - Hollow containers (bins/baskets/trays) MUST be matched in `assets.hollow_mesh_patterns` and modeled physically with 5 collision slabs (1 floor + 4 walls), never a single convex hull.
- **Recommended `assets/items_catalog.json` schema** (see [items_catalog.example.json](../../src/r2s2r/code_policy/assets/new_task/items_catalog.example.json)). Use tags such as `ultra_flat_or_glossy` and `extra_tall` to identify objects for which the agent should generate stress cases.
  ```json
  {
    "items": [
      {
        "name": "snack_bar",
        "mesh": "meshes/snack_bar_vis.stl",
        "mass_kg": 0.055,
        "friction": [1.3, 0.01, 0.002],
        "dimensions_m": [0.135, 0.036, 0.020],
        "tags": ["ultra_flat_or_glossy"]
      }
    ]
  }
  ```

---

## 3. Camera Calibration (`assets/camera_calibration.json`)

- **Strict frame convention**: OpenCV optical frame (`+X right`, `+Y down`, `+Z forward`) for all cameras. Supply a 3×3 intrinsic matrix `K` and a 4×4 transform. Use `T_world_optical` for a fixed camera and `T_link_optical` relative to `parent_link` for a wrist camera.
- **Schema** (see [camera_calibration.example.json](../../src/r2s2r/code_policy/assets/new_task/camera_calibration.example.json)).
  ```json
  {
    "convention": "opencv_optical_x_right_y_down_z_forward",
    "cameras": {
      "front": {
        "resolution": [640, 480],
        "sensor_model": "RealSense_D435",
        "K": [[605.0, 0.0, 320.0], [0.0, 605.0, 240.0], [0.0, 0.0, 1.0]],
        "T_world_optical": [
          [1.0, 0.0, 0.0, 0.0],
          [0.0, -0.766, 0.643, -0.55],
          [0.0, -0.643, -0.766, 0.78],
          [0.0, 0.0, 0.0, 1.0]
        ]
      },
      "right_wrist": {
        "resolution": [640, 480],
        "sensor_model": "RealSense_D435",
        "K": [[605.0, 0.0, 320.0], [0.0, 605.0, 240.0], [0.0, 0.0, 1.0]],
        "parent_link": "link6",
        "T_link_optical": [
          [1.0, 0.0, 0.0, 0.0],
          [0.0, 1.0, 0.0, -0.04],
          [0.0, 0.0, 1.0, 0.05],
          [0.0, 0.0, 0.0, 1.0]
        ]
      }
    }
  }
  ```

---

## 4. Task Description & Hard Acceptance Criteria (`task_contract.yaml`)

- **`task`**: Plain-language description, tabletop/workspace ROI bounds, and explicit **`forbidden_behaviors`** (e.g., container tip-over `>15°`, container knocked `>30 mm`, destructive collision impulse `>12–15 N`, grasping empty table/bin after clearing — avoid flagging `<0.01 N` solver contact noise as fatal).
- **`evaluation`**:
  - `dev_regimes`: Open seeds & stress regimes (nominal, Sim2Real noise/extrinsics jitter, crowded container, moving the container or objects, drop recovery) used freely during agent iteration.
  - `sealed_regimes`: **Strictly disjoint** held-out seeds. `r2s2r code-policy validate` checks that the development and sealed sets do not overlap and records the hash binding. Reserve the sealed set for the final `r2s2r code-policy gate --split sealed`.
  - `max_episode_steps`: Size from `control_hz` and `robot.max_joint_vel_rad_s` with `>= 1.5×` margin (e.g. `3500–5000` steps at 50 Hz under a `0.28 rad/s` cap for multi-item pick-and-place with recovery).
  - **Backend Performance Tip**: Always wrap camera render callbacks in `r2s2r.policies.code_policy.interfaces.LazyCameraMap` inside `backend.py` so RGB-D frames render on demand only when the policy reads them (avoiding 100× slowdown from unread per-step rendering), and run evaluations with `--workers 4` / `--seeds <list>` for fast iteration.
- **`acceptance_criteria`**: Quantitative hard thresholds (`min_episode_pass_rate`, `min_regime_pass_rate`, `min_subgoal_rate`, `required_safety_rate: 1.0`, `max_step_latency_ms`, optional `regime_min_pass_rates`, and `metric_bounds`).

---

## 5. Real-Hardware Communication Protocol & Dynamics (Optional — 3 Flexible Modes)

Supplying hardware communication specs is **NOT mandatory** — choose whichever mode matches your situation in `task_contract.yaml -> hardware.mode`:

| `hardware.mode` | When to Use | What the AI Agent Does |
| :--- | :--- | :--- |
| **`sim_only`** *(default if omitted)* | You only want to develop and verify a policy in simulation (no hardware attached or protocol not ready yet) | Runs the entire MuJoCo iteration, sealed gate, and freeze purely in simulation; **does not execute on physical hardware**. |
| **`protocol_doc_readonly`** *(recommended for minimal Sim2Real gap)* | You already have hardware bridge/ROS 2/SDK docs and want the sim & policy aligned 1:1 from Day 1 | Reads `hardware.protocol_doc` & `read_only_repos` (control Hz, streaming vs. RPC, firmware speed caps, gripper units, folded pose, E-stop) to close the Sim2Real gap; **zero physical motion** until `freeze` passes. |
| **`agent_readonly_discovery`** | You don't have a written protocol doc yet, and explicitly allow the AI agent to inspect your live hardware/host in **strict read-only mode** | With `allow_agent_readonly_probe: true`, the agent passively inspects read-only telemetry/topics/SDKs (e.g. `GET /health`, `GET /state`, `ros2 topic list/info` — **zero motion/enable commands**) to author `docs/hardware_protocol.md` and `HardwareTransport` itself. |

> **MANDATORY SAFETY RED LINE (applies to ALL modes)**:
> - **ZERO physical robot motion or command-mode enablement** is permitted before `r2s2r code-policy gate --split sealed` AND `r2s2r code-policy freeze` both succeed!
> - Real-robot testing happens **only when a hardware interface is configured AND after `freeze` completes**, strictly via human-operated `deploy_real.py --check-only` -> `--execute`.

When using `protocol_doc_readonly` (or authored via `agent_readonly_discovery`), recommended files are:
- **Standard 2-File Robot Hardware Adapter (ANY Robot Arm — see [`src/r2s2r/code_policy/transports/README.md`](../../src/r2s2r/code_policy/transports/README.md))**:
  - **AgileX PiPER users** can reuse `src/r2s2r/deploy/robots/piper/code_policy_bridge.py` + `src/r2s2r/code_policy/transports/piper.py:PiperHardwareTransport` without writing a custom bridge. In `src/r2s2r/code_policy/assets/piper/`, copy `config.example.yaml` to `config.yaml` and fill in the local values. Git ignores the local file.
  - **Other robots (Franka / UR / YAM / SO-101 / xArm / Kinova / G1)**: wire only **4 callbacks** into `src/r2s2r/code_policy/transports/http_100hz.py:RobotDriverHooks` (or subclass `HardwareTransport` directly for local USB/CAN SDK arms) to automatically inherit `supports_trajectory_chunks = True` (100 Hz streaming) and `deploy_real.py --check-only` / `--home` / `--execute`.
- `docs/hardware_protocol.md` (and/or `hardware.read_only_repos`): transport protocol (ROS 2 / 100 Hz HTTP streaming / SDK), command Hz, firmware velocity/accel caps, gripper units, heartbeat and E-stop endpoints. See the [100 Hz HTTP transport example](../../src/r2s2r/code_policy/transports/http_100hz.py).
- Optional `assets/config/actuator_response.json`, `robot_constraints.json`, `tool_frames.json` for 1:1 MuJoCo dynamics & kinematics parity.
- Optional `evaluation.stages` inside `task_contract.yaml` (e.g. `stage1: {regimes: [...], min_episode_pass_rate: 0.85, required_safety_rate: 1.0}`) so teams can qualify Stage-1 hardware trials (`r2s2r code-policy eval --stage stage1` -> `export-trial --stage stage1 --allow-unsealed-trial`) without editing acceptance criteria or rebinding `binding.json`.
