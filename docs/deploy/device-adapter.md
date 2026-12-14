# Device adapter contract and troubleshooting

This guide describes how the InSpatio runtime communicates with a hardware node, how to locate a fault and what a new adapter must implement. The four-arm PiPER station is currently the only hardware implementation of this contract. Its ROS 2 driver lives in `src/r2s2r/hardware/piper/ros2/`.

## 1. Responsibilities

```text
Browser ──HTTP──> InSpatio runtime ──ROS 2 services and topics──> Adapter node ──CAN/SDK──> Arms
                  r2s2r.deploy.runtime                            r2s2r.deploy.robots.<hardware>
```

- The **adapter node** has exclusive access to the hardware. It enforces joint limits, checks feedback freshness and manages motor enablement and position holds.
- The **InSpatio runtime** reads one status topic and calls the adapter's services. Only the adapter communicates directly with the hardware.
- To isolate a problem, inspect the adapter's status first. If the report is correct but the console displays something different, check the runtime. If the report itself is wrong, check the adapter and hardware.

## 2. Contract

The authoritative definition is [`device_contract.py`](../../src/r2s2r/deploy/runtime/transport/device_contract.py).

### Configuration

See the `transport` section of [`station.py`](../../src/r2s2r/deploy/runtime/configs/piper/station.py).

| Setting | Meaning |
| --- | --- |
| `device_status_topic` | Topic carrying JSON status reports. Setting it makes the Device tab visible. |
| `device_service_namespace` | Namespace for adapter services. Configuring it enables STOP & HOLD and the Device controls. |
| `device_hardware_operations` | The adapter can always offer `connect`, `disconnect`, `check_home` and `stop_motion`. Other operations on physical hardware require both an entry in this list and an available `stop_motion` service. The simulated backend does not use this restriction. |
| `device_cycle` | When enabled, all motion goes through the adapter. On Collect, MOTION starts leader following and END or CANCEL triggers HOME ALL. REAL runs on DEBUG and EVAL require `start_command` (POLICY CONTROL). Switching to Collect or Manual revokes policy control. |
| `device_labels` | Display names for `robot`, `teleop` and `cameras` on Device. |
| `real_commands_disabled_reason` | A nonempty reason blocks direct REAL commands from the runtime for manual control, replay and evaluation. The console displays the reason. |

### Services

The full service name is `<namespace>/<service>`.

| Runtime operation | Service | Type | Can initiate motion? |
| --- | --- | --- | --- |
| `connect` / `disconnect` | `connect` / `disconnect` | `Trigger` | No |
| `check_home` | `check_home` | `Trigger` | No |
| `stop_motion` | `stop_motion` | `Trigger` | No. Stop and hold position. |
| `prepare` | `prepare` | `Trigger` | No. Run read-only checks. |
| `stop` | `stop` | `Trigger` | No. Cancel following and hold position. |
| `start` | `set_following` | `SetBool(true)` | Yes. Follow the leader arms. |
| `start_command` | `set_commanding` | `SetBool(true)` | Yes. Follow the policy targets published by InSpatio on each group's `command_topic`. |
| `home_all` | `home_all` | `Trigger` | Yes. Return the arms to the home pose. |

A response with `success=true` acknowledges the request. The `message` field contains JSON with at least `phase`. Check subsequent status reports for the outcome.

### Status reports

The adapter publishes JSON in a `std_msgs/String` message.

| Field | Meaning |
| --- | --- |
| `backend` | `sim` or the name of the hardware backend |
| `phase` | `disconnected`, `connected`, `preparing`, `ready`, `not_ready`, `following`, `homing` or `fault` |
| `reason` | Human-readable explanation of the current phase |
| `operations` | Operations the adapter accepts in this phase |
| `devices` | Connection and health by role. The runtime drops reports that lack this field. |
| `states` / `targets` | Latest measured joint positions by role and latest accepted follower target per side |
| `teaching_holds` | Origin of the current teaching hold label for each side |
| `hold` | The `state` is `inactive`, `requested`, `feedback_stable` or `failed`. |
| `home` | Homing job `id` and `state`. Possible states are `homing`, `confirmed`, `completed`, `stopped` and `failed`. |
| `last_follow_fault` | Most recent reason for revoking following |
| `source` | What drives the followers, either `leader` (leader arms) or `command` (policy targets) |
| `command_clipped` | Count per side of policy targets clamped to the joint range |
| `monotonic_ns` | Adapter timestamp used by the runtime to detect a fresh report |

After 2.5 seconds without a new report, the runtime marks the status stale and disables every control except stop.

### Optional training label provenance

On the action topic, an adapter can end `JointState.header.frame_id` with `label.<origin>`. The runtime uses `collection_label_origin` to parse the suffix and records the origin in `action_source_runs` in each episode's `alignment.json`.

PiPER reports the following origins.

| Origin | Meaning |
| --- | --- |
| `accepted` | Target successfully written to the hardware |
| `initial_hold`, `paused_hold` | Position held at startup or during a pause |
| `retained_goal` | Hold reference while the leader is stationary |
| `saturated_limit` | The leader exceeded a follower's joint limit. |
| `saturated_tracking` | The follower was more than 10° from its target. |
| `unverified_*` | The adapter could not verify the action label. |

Origins starting with `unverified` trigger a red quality flag. Origins starting with `saturated` indicate that a follower could not track the operator and trigger a yellow `follower_saturated` warning.

## 3. Runtime state and logs

[`device.py`](../../src/r2s2r/deploy/runtime/app/handlers/device.py) handles device operations. It tracks these fields on `RuntimeState`.

| Field | Meaning |
| --- | --- |
| `device_stop_latched` | A global stop is active. Select PREPARE on Device to clear it. |
| `device_stop_generation` | Increments on each global stop to invalidate requests queued before it. |
| `device_follow_pending` | MOTION is on. The runtime waits up to 8 seconds for `ready` before requesting `start`. |
| `device_home_cycle` | Progress through `stopping` → `homing` → `confirmed`, `completed`, `failed` or `stopped`. |
| `device_stop_lock` | Allows only one stop request at a time. |

Each state transition, adapter request and refusal produces a log line prefixed with `[DEVICE]`. Set `SESSION_DIR` to the session directory shown at startup.

```bash
grep -F '[DEVICE]' "$SESSION_DIR/inspatio.log"
```

```text
[DEVICE] follow startup pending: MOTION on, adapter phase=connected
[DEVICE] request prepare
[DEVICE] request prepare acknowledged: phase=preparing
[DEVICE] request start acknowledged: phase=following
[DEVICE] refused: Complete HOME ALL before starting a recording
[DEVICE] home idle -> homing: ...
[DEVICE] global stop latched (generation 3)
```

## 4. Troubleshooting

| Symptom | Check first | Likely causes and next steps |
| --- | --- | --- |
| Missing or stale status on Device | `ros2 topic echo <status_topic> --field data` | The adapter is down or the two processes use different `ROS_DOMAIN_ID` values or discovery ranges. |
| Disabled button or "operation unavailable" | `operations` in the status report | The current phase disallows the operation, hardware writes are disabled or the operation is missing from `device_hardware_operations`. |
| MOTION has no effect | Find `[DEVICE] refused:`, then check `phase` and `reason`. | HOME ALL is incomplete, the global stop is latched or the followers' mode or pose keeps the adapter in `not_ready`. |
| "Global stop is latched" | Check whether STOP & HOLD was pressed. | Select PREPARE on Device. |
| MOTION turns off after a few seconds | `[DEVICE] Could not start following:` | The adapter did not reach `ready` within 8 seconds. Check `reason` and `last_follow_fault`. |
| Arms stay still during deployment | Check that `source` is `command`, inspect `reason`, then use `ros2 topic hz <command_topic>` to check target publication. | POLICY CONTROL is off, the first target differs from the measured pose by more than 5° (`initial joint mismatch`), REAL mode is off or the policy server is disconnected. |
| Following stops mid-run | `last_follow_fault` and the adapter log | Stale leader input, missing feedback, excessive tracking error or failed CAN writes |
| Homing fails | `[DEVICE] home ... -> failed:`, then `home.reason` | A 45-second timeout, an adapter `fault` or a global stop interrupted homing. |
| START RECORD is disabled | `device_collection_block_reason` in `/api/status` | Following is inactive, homing is incomplete or the global stop is latched. |
| Episode save rejected | Alignment errors in the runtime log | A stream is missing or its timestamps exceed the tolerance. See [Recording](recording.md). |

**STOP & HOLD** acknowledges the stop request first. Wait for `hold.state` to reach `feedback_stable` to confirm from feedback that the arms have stopped.

## 5. Add hardware

1. Place the **adapter node** in `src/r2s2r/deploy/robots/<hardware>/` and its environment and launch scripts in `stations/<station>/`. Implement the services and status topic in section 2. Provide a simulated backend that supports the entire workflow without hardware.
2. Define the **robot model**, joint groups and cameras in `src/r2s2r/deploy/robots/models/zoo/<hardware>/`. Follow the [directory conventions](../../skills/r2s2r-directory-conventions/SKILL.md) for robot description assets.
3. Add the **configuration** in `src/r2s2r/deploy/runtime/configs/02_collection/<hardware>.py`. Fill in the settings and topic names from section 2.
4. Write **tests** under `tests/unit/deploy/hardware/test_<hardware>*.py`. Use only the simulated backend and fake buses. Never open a physical device in these tests.
5. Keep an **acceptance checklist** in the adapter directory. For each check, record whether it has hardware evidence or has only been verified in simulation. Hardware writes must default to off and require explicit opt-in in the local station configuration.

Keep hardware-specific names out of `src/r2s2r/deploy/runtime/`. If an adapter needs a new capability, extend the contract in section 2 before implementing it.
