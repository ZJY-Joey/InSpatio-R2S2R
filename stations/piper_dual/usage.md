# PiPER station operator's guide

The station has two leader arms and two follower arms. This guide covers startup, demonstration recording, task setup, fault recovery, recovery of unsaved episodes, policy deployment, inference strategies, rate changes, new models and troubleshooting.

Read [Setup and safety](setup.md) before connecting hardware. Unless a step specifies the GPU host, run commands from the repository root on the station PC connected to the arms.

- `collection.storage.log_dir` in `station.local.py` sets the recording directory. The default is `work_dirs/collection/piper`.
- The launcher prints the session directory after `run dir`. Set `PIPER_RUN_ROOT` to choose its parent directory.

## 1. Start and stop the station

```bash
# Record demonstrations only
bash stations/piper_dual/start_station_ros2.sh

# Record demonstrations and deploy a policy. Start the policy server first (section 4).
bash stations/piper_dual/start_station_ros2.sh --model=pi05_qpos
```

| Option | Effect |
| --- | --- |
| `--model=NAME` | Load `src/r2s2r/deploy/runtime/configs/piper/models/NAME.py`. Send one request to the policy server and check its output before startup. |
| `--fps=N` | Override the station's recording rate (the alignment grid) for this session. |
| `--check` | Run all startup checks and exit without starting the station. |

The launcher checks the following conditions in order. If a check fails, it prints the reason and exits.

- No other program is using the arms or cameras.
- The station configuration exists.
- The recording volume is writable and has at least 50 GB free.
- The recording rate is valid and matches the rate of every existing dataset in the configuration.
- With `--model`, the policy server returns actions of the expected shape.

On success, the terminal prints a summary like this one. Values in angle brackets vary by session.

```text
model=pi05_qpos follow=True hold=True home=True high_follow=True leader=1.5 rad/s policy=0.3 rad/s
data <log_dir> (<free_space> GB free) | saved grid 20 Hz | cameras 30 Hz
[POLICY] self-check starvla 127.0.0.1:10093: 50x14 in <latency> ms
console: http://127.0.0.1:8090/   run dir: <run_dir>
```

Open `http://<station-host>:8090/` in a browser. Starting the station alone neither connects to the arms nor moves them.

**To stop**, wait for the save queue on the Collect page to empty. Press Ctrl+C **once** in the launch terminal and wait for `logs: <run_dir>`. Shutdown usually takes a few seconds and can take up to 10 seconds per process. The motors stay enabled to hold the arms in place.

If a previous session left an InSpatio console process on port 8090, the next launch stops it and prints a message. This happens only when the hardware node is down. If another application owns the port, startup fails.

## 2. Prepare the arms on the Device page

Before each session, follow these steps in order.

1. Select **CONNECT**. Both followers should show fresh feedback.
2. Select **HOME ALL**. All four arms return home. Wait for one of the following results before continuing.
   - `confirmed` means all four arms reported their positions and all four are at home.
   - `completed` means both followers are at home but the station could not verify the leaders. In teaching mode, the leaders often do not report their positions. If a leader reports a position away from home, the station reports an error instead of `completed`.
3. Select **PREPARE** and wait for `ready`.

Use the Device status line (`backend · phase · reason`) to check the current hardware state. It refreshes from the hardware node every second.

## 3. Record demonstrations on the Collect page

| Step | Action | Expected result |
| --- | --- | --- |
| 1 | Choose a dataset and task. See section 3.3 to add a task. | The selected task appears. |
| 2 | Turn on **MOTION**. | The followers track the leaders. |
| 3 | Select **START RECORD**, perform the task, then select **END / SAVE**. | The station queues the episode for saving and homes all four arms. |
| 4 | Turn **MOTION** back on and repeat step 3. | Recording can resume once homing finishes. |

**Saving runs in the background.** A 90-second episode takes about 40 seconds to save. You can turn MOTION back on as soon as the arms return home. The previous episode's tile may take a little longer to show its color. Wait for the queue to empty before shutting down with Ctrl+C.

- To discard a bad recording, select **CANCEL**. All four arms return home.
- If a follower joint stops tracking or an arm stops mid-recording, see section 3.4.
- A **green** tile means the episode is usable.
- A **yellow** tile means the episode was saved with a warning and is usable. Open the replay and select **PASS** or **FAIL** to override the automatic quality check. Two common warnings are
  - `frame_rate_slip`. A camera running just below 30 Hz can supply the same frame to two adjacent rows about once every 45 seconds. This differs from a dropped frame (section 3.1).
  - `follower_saturated`. A follower reached a joint limit or could not keep up with the leader (section 3.4).
- A **red** tile means saving failed or the episode was rejected. If you see `Unaligned raw capture saved`, the raw samples are still available (section 3.5).
- Recording is disabled during **POLICY CONTROL**. The console prompts you to stop policy control on the Device page first.
- The **Manual** page supports SIM previews only. The PiPER hardware node does not yet support manual joint control. It rejects physical commands and displays the reason. Once hardware support is in place, clearing `console.manual_unavailable_reason` in `src/r2s2r/deploy/runtime/configs/piper/station.py` restores the controls.

### 3.1 Recording rate and alignment

At N Hz, the station saves one row every 1/N seconds. Each row contains an image, a state and an action from actual samples, with no interpolation. The default is 20 Hz. A D435 can run slightly below its nominal 30 Hz, so saving at 30 Hz may reuse a frame and trigger a yellow warning.

**To switch from 20 Hz to 15 Hz**

1. Edit `src/r2s2r/deploy/runtime/configs/piper/station.local.py`.
   - Set `fps` to `15`.
   - Add a new dataset name such as `stack_blocks_15hz` to `tasks`.
   - Comment out the dataset names for the old rate. Startup checks every listed dataset, and each dataset can have only one recording rate.
2. Stop the station with Ctrl+C and restart it. Check the startup summary for `saved grid 15 Hz`.

For a single session, use `--fps=15` at launch. You still need a different dataset name.

**To downsample existing recordings**, export them to a new directory. Substitute your own recording directory and dataset names below.

```bash
LOG_DIR=work_dirs/collection/piper
python -m r2s2r.deploy.runtime.conversion.resample "$LOG_DIR/stack_blocks_20hz/raw" "$LOG_DIR/stack_blocks_10hz" \
  --fps 10 --config src/r2s2r/deploy/runtime/configs/piper/station.py
```

The export skips episodes marked FAIL and red episodes without a PASS unless you add `--include-rejected`. The output rate cannot exceed the recording rate.

### 3.2 Recording and export directories

Raw data lives under `<log_dir>/<dataset>/raw/`. Paths below are relative to that directory except for `unaligned/`.

| Path | Contents |
| --- | --- |
| `meta/info.json` | Dataset metadata, including `fps` |
| `meta/episodes.jsonl` | One entry per episode with task, frame count, `quality` (green/yellow/red), `quality_issues` and manual `qc_verdict` |
| `data/chunk-000/episode_*.parquet` | Aligned states, actions and timestamps |
| `videos/chunk-000/<camera>/episode_*.mp4` | Aligned RGB video |
| `rgbd/chunk-000/episode_*/alignment.json` | Source timestamps for each modality in every row, thresholds and action provenance |
| `rgbd/chunk-000/episode_*/<camera>_depth.npy` | Lossless uint16 depth maps with the same row indices as the Parquet file |
| `rgbd/chunk-000/episode_*/vectors.npz` | All raw state and action samples (about 150–200 Hz) for downsampling |
| `../unaligned/<id>/` | Raw capture when no rows aligned. This directory sits alongside `raw/`. See `manifest.json` for the reason and section 3.5 for recovery. |

**Export by quality** with the export button on the Collect page. Results appear in `<log_dir>/<dataset>/export/<format>/`. The `accepted` directory contains green and yellow episodes unless marked FAIL, plus red episodes marked PASS. The `rejected` directory contains all episodes marked FAIL and any red episodes without a PASS.

- On the same filesystem, LeRobot v2.1 exports hard-link depth files and videos to the originals in `raw/`. This takes seconds and uses no extra space for the linked data. Removing either link leaves the other intact.
- Across filesystems, the exporter copies the files. Reserve enough space and pause collection while it copies. A full disk can interrupt camera streams and stop the station.
- The final directories appear only after the entire export finishes. While temporary directories such as `.accepted.xxxx` are visible, do not start another export.

### 3.3 Add a task

Recording tasks live in the station configuration. Deployment tasks live in the model configuration. These lists are independent. After changing either, restart the station with Ctrl+C and the launch command. The page refreshes automatically.

**For recording**, add a dataset to `collection.tasks` in `src/r2s2r/deploy/runtime/configs/piper/station.local.py`. The dataset and task menus on the Collect page use these entries.

```python
collection = dict(
    storage=dict(log_dir="work_dirs/collection/piper", fps=20),
    tasks=dict(
        _delete_=True,
        stack_blocks_20hz=[("Stack the blocks", -1)],
        # New entry: dataset_name = [(task text, target count)]
        pour_water_20hz=[("Pour water into the cup", -1)],
    ),
)
```

- **Dataset name**. The name `pour_water_20hz` becomes the directory name in `<log_dir>/<dataset>/raw/`. Use a valid Python keyword argument name with letters, digits and underscores. Include the rate to distinguish datasets recorded at different frequencies.
- **Task text**. Each episode stores this string as the language instruction for training. Use exactly the same wording at deployment.
- **Target count**. Use `-1` for no limit or a positive integer such as `50` to display progress.
- To offer multiple tasks in one dataset, use `[("Task A", -1), ("Task B", -1)]`. Select one on the Collect page.
- Each prompt may appear in only one dataset. Otherwise startup fails with `collection prompt must belong to one dataset`. This is why you comment out the previous dataset when changing rates.
- Keep `_delete_=True` so only the datasets listed here are active.

Check the configuration without starting the station.

```bash
bash stations/piper_dual/start_station_ros2.sh --check
```

**For deployment**, add the exact training prompt to `inference_cfg.debug_tasks` in `src/r2s2r/deploy/runtime/configs/piper/models/<model>.py`. This list populates the **TASK** menu on the DEBUG page.

```python
inference_cfg = dict(
    debug_tasks=[
        "Stack the blocks",
        "Pour water into the cup",  # Match the training prompt exactly
    ],
)
```

Adding a prompt makes it selectable. A model that never trained on the task may perform it incorrectly.

### 3.4 Joint limits and fault recovery

**Moving a leader beyond a follower's joint limit does not end a recording.** The follower firmware enforces its joint limits (joint 4 at ±100°, joint 5 at ±70°, joint 6 configured at ±120°). You can manually move the leader beyond them.

- The affected follower joint waits at its limit. Other joints keep tracking and recording continues.
- The Collect status line shows `saturated limit`. The Device status line identifies the joint.
- Tracking resumes as soon as you bring the leader back within range. No button press is necessary.
- The tile turns yellow with `follower_saturated`. The episode remains usable. The recorded action is the target actually sent, clamped to the limit. See `action_source_runs` in `alignment.json` for the start and end times.

**If an obstruction leaves a follower more than 10° from its target during teaching**, the status shows `saturated tracking` and the tile turns yellow. The follower continues to exert force toward its target. Bring the leader back to the follower's position. For an immediate stop, press **STOP & HOLD** in the top bar. During policy control, a tracking error above 10° triggers a fault stop.

**Fault stops** occur on lost follower feedback, failed CAN writes, missing or invalid leader input, or a disabled or faulty follower motor. The hardware node stops following and requests a position hold without disabling the motors. The Device status line shows `fault` and the cause.

You can recover without disconnecting, refreshing the page or restarting the station.

| Step | Action | Expected result |
| --- | --- | --- |
| 1 | Select **CANCEL** on Collect. | The episode is discarded. A message says automatic homing did not start, as expected after a fault. |
| 2 | Take both hands off the leaders. | The leaders are stationary. |
| 3 | Select **PREPARE** on Device. | The status shows `ready` or `not_ready` with a reason. In either case, continue to the next step. |
| 4 | Select **HOME ALL** on Device. | All four arms return home and the status shows `completed`. |
| 5 | Turn on **MOTION** on Collect. | The followers resume tracking and recording can continue. |

- **PREPARE must come before HOME ALL** after a fault. The station rejects homing until PREPARE clears the fault.
- If you see `pose changed during takeover`, an arm was still moving, often because someone was holding a leader. Release the leaders, then repeat PREPARE → HOME ALL.
- To find the cause of the stop, run `grep fault <run_dir>/adapter.log` with your session directory.

### 3.5 Recover an episode after a failed save

If no rows align, the station reports `Unaligned raw capture saved`. It keeps the raw samples in the indicated `unaligned/<id>/` directory and leaves the episode out of the dataset.

Resolve the problem described by `reason` in `manifest.json`. Set `CAPTURE_DIR` to the directory in the error message and `SESSION_DIR` to the `run dir` printed during recording.

```bash
# Stop the station with Ctrl+C first. Only one writer may assign episode IDs at a time.
stations/piper_dual/.venv-ros2/bin/python -m r2s2r.deploy.runtime.conversion.recover \
  "${CAPTURE_DIR:?Set CAPTURE_DIR to the unaligned capture directory}" \
  --config "${SESSION_DIR:?Set SESSION_DIR to the recording session directory}/session_config.py"
```

On success, the command prints the new episode ID. The episode metadata includes `recovered_from`. Each directory can be recovered only once. After verifying the recovered episode, you can remove the unaligned directory to free space.

## 4. Deploy a policy

**Step 1. Start the policy server on the GPU host.** For the V1.0 `piper_dual_qpos_20hz_h30` recipe, the server loads an exported policy package. Set `RUN_DIR` to the training run directory. Export the checkpoint, then serve the resulting package. Export usually takes a few seconds because the weights are hard-linked without an extra copy.

```bash
RUN_NAME=$(basename "$RUN_DIR")
r2s2r train starvla export "$RUN_DIR" --steps 4398 --model-id pi05-basket-s4398
r2s2r serve starvla "${RUN_DIR%/}.packages/$RUN_NAME-s4398" --port 10093
```

Omit `--steps` to export the final model. Before copying a package to another machine or registering it for release, add `--hash` to record the SHA-256 digest of the weights in the policy card. The server checks the digest at startup. If the card has no digest, the server prints a warning and serves the package without that check. See [Export and serve](../../src/r2s2r/train/starvla/README.md#export-and-serve) for details.

**Step 2. Match the station's model configuration to the weights.** Set `policy.host` and `policy.port` to the server endpoint. Choose a file under `src/r2s2r/deploy/runtime/configs/piper/models/` based on the training rate and action chunk length.

| Policy package | Model configuration | Launch option |
| --- | --- | --- |
| Standard `piper_dual_qpos_20hz_h30` recipe (20 Hz, 30 steps) | `pi05_basket_20hz.py` | `--model=pi05_basket_20hz` |
| Legacy weights trained at 17 Hz with 30 steps | `pi05_basket_17hz.py` | `--model=pi05_basket_17hz` |
| Existing h50 weights | `pi05_qpos.py` | `--model=pi05_qpos` |

Use `pi05_basket_17hz.py` only to retest legacy weights with their original validated server and station settings. Use `pi05_basket_20hz.py` for new exports of the standard recipe. The station's `starvla` client also supports other rates and chunk lengths. For those, create a model configuration as described in section 4.1.

**The client rejects a rate mismatch.** During the handshake, `r2s2r serve starvla` reports the training rate (`control_hz`). If the configuration sets `backend_options.expected_control_hz` (20 in `pi05_basket_20hz.py`), a difference greater than 0.01 Hz causes the station to refuse the connection. The message reads `starVLA server on ... serves a package trained at ... Hz; this model file expects ... Hz`. Choose a matching model configuration or serve the matching package. Older servers that omit the rate from the handshake cannot be checked this way.

Set `MODEL_CONFIG` to the configuration name without the `.py` extension, for example `pi05_basket_20hz`.

```bash
bash stations/piper_dual/start_station_ros2.sh --model="$MODEL_CONFIG" --check
bash stations/piper_dual/start_station_ros2.sh --model="$MODEL_CONFIG"
```

**Step 3. Use the console.** Follow the [station safety procedures](setup.md) before operating the arms.

| Step | Page | Action |
| --- | --- | --- |
| 1 | Device | Select CONNECT → HOME ALL → PREPARE → **POLICY CONTROL**. The arms hold position when policy control starts. |
| 2 | DEBUG | Select a task under **TASK**. Check the mode (default **REAL**) and strategy (default **async**, section 4.2), then select Setup. |
| 3 | DEBUG | Start the run. You can press **STOP & HOLD** in the top bar at any time. |

- **Enable POLICY CONTROL before starting a run.** Otherwise the console refuses the run and displays "Press POLICY CONTROL in Device".
- **Switching to Collect or Manual revokes POLICY CONTROL** because those pages use different control modes. Switching between DEBUG, EVAL and Device preserves policy control, so you can monitor the Device status line during a run.
- **STOP & HOLD** ends the current run automatically. To recover, select PREPARE on Device to clear the stop latch, then HOME ALL. Start again at step 1.

To resume recording, select **STOP POLICY** on Device, then turn on MOTION on Collect. No restart is required.

### 4.1 Add a model

For servers that use `openpi`, `openpi_rtc` or `starvla`, first check the table in step 2 of section 4. Reuse an existing configuration when its rate and chunk length match the package. For example, a π0.5 package with 30 steps at 20 Hz uses `pi05_basket_20hz.py`. See section 4.2 for parameter selection.

1. In `src/r2s2r/deploy/runtime/configs/piper/models/`, copy `pi05_qpos.py` to `<new_name>.py` and edit the following settings.
   - `policy.type` selects the protocol.
   - `policy.host` and `policy.port` identify the server.
   - Set `inference_cfg.publish_rate` to the training step rate. For `starvla`, also set `backend_options.expected_control_hz` so the client can reject mismatched servers.
   - List `backend_options.camera_keys` in training order.
   - Set `inference_cfg.debug_tasks` to the exact training prompts for the **TASK** menu on DEBUG.
   - Configure `inference_strategies` as described in section 4.2.
2. Start the policy server. Set `MODEL_CONFIG` to the new name without `.py` and run the check.

   ```bash
   bash stations/piper_dual/start_station_ros2.sh --model="$MODEL_CONFIG" --check
   ```

   A line such as `[POLICY] self-check ... 50x14 in ... ms` confirms that the server responded.

**Policy server interface**

| Direction | Data |
| --- | --- |
| Input | Three 640×480 RGB streams, HWC layout, uint8, RGB channel order |
| Input | A 14-element state vector in this order — six left joints (rad), left gripper (m), six right joints (rad), right gripper (m) |
| Input | Task prompt (string) |
| Output | **Absolute** joint and gripper targets of shape `[steps, 14]` or `[1, steps, 14]`, in the same order and units |

For other protocols, add a client under `src/r2s2r/deploy/runtime/policy_client/` (section 4.3).

After changing models, stop the station with Ctrl+C and restart it with the new `--model`. The console refreshes automatically.

### 4.2 Choose an inference strategy on DEBUG

The **Strategy** setting determines how the runtime turns action chunks into individual targets. Implementations live under `src/r2s2r/deploy/runtime/strategy/`. The model's `inference_strategies` determines which choices appear. **The first entry is the default.**

| Strategy and class | How it works | Status on this station |
| --- | --- | --- |
| `async` (`AsyncLinearOverlapInferStrategy`) | Run inference in the background at `inference_rate` (default 3 Hz). Blend the overlapping portions of the current and incoming chunks linearly. | **Recommended**. Tested on hardware with continuous motion. |
| `sync` (`BaseInferStrategy`) | Execute `execute_horizon` steps, wait for the arms to reach their targets, then request another chunk. | Tested on hardware. The arms can oscillate vertically at chunk boundaries. Use for comparison and diagnosis. |
| `naive` (`NaiveAsyncInferStrategy`) | Run inference in the background and replace the current chunk without blending. Skip `latency_k` stale steps at the start of the new chunk. | Untested on this station. |
| `act` (`ActEnsembleInferStrategy`) | Run inference in the background and average overlapping predictions with weights `exp(-exp_weight_m·i)` (ACT temporal ensembling). | Untested on this station. |
| `rtc` (`RtcInferStrategy`) | Run inference in the background and pass the previous chunk back to the server for guidance (real-time chunking). | Requires an `openpi_rtc` server. The StarVLA server does not support it. |

Set these parameters in each strategy's `args`. Omitted parameters use their defaults.

| Parameter | Strategies | Meaning |
| --- | --- | --- |
| `execute_horizon` | All | Use the first N steps of each chunk. The default uses the whole chunk. |
| `inference_rate` | async, naive, act, rtc | Background inference rate in Hz, default 3 |
| `latency_k` | async, naive, rtc | Discard the first k steps to compensate for inference latency. |
| `exp_weight_m` | act | Weight decay coefficient, default 0.01 |
| `sync_wait_ignore_gripper` | sync | Ignore the gripper when checking arrival. An object can keep it from reaching the commanded position. |
| `sync_wait_max_ticks` | sync | Maximum wait per step, default 100 ticks. Set `0` for fixed-rate commands without waiting for arrival. |

**Choose parameters for a new model.** The model sets the chunk length H. The runtime can only shorten it. First determine the training step duration dt, inference latency L (the `infer X ms` value in the `[POLICY]` log) and the highest joint speed the actions require. Use seconds for both dt and L in the formulas below.

| Parameter | Where to set it | How to choose it | Station example |
| --- | --- | --- | --- |
| `publish_rate` | Model file, `inference_cfg` | Match the training rate `1/dt`. Fractional values are allowed (60 ms → `1 / 0.06`). This is also the runtime's main loop rate. | `pi05_qpos` uses 30 Hz, the standard basket recipe uses 20 Hz and the legacy recipe uses 17 Hz. |
| `command_joint_speed_rad_s` | `four_arm.local.yaml` | Check that the policy fits the configured speed limit. If the arms fall more than 10° behind, policy control stops with a fault. Startup prints `test chunk ... needs up to X rad/s` and logs `[POLICY] WARN` if the required speed exceeds the limit. The default is 0.3 rad/s and the upper bound is 1.5 rad/s, as for leader following. | For π0.5, check the default of 0.3 against the startup check and SIM logs. |
| `gripper_open_max_m` | `four_arm.local.yaml` | Match the gripper opening at the start of training episodes. HOME ALL, Setup and OPEN use this value. A different opening puts the first observation outside the training distribution. | Use 0.09 for 90 mm or 0.1 for 100 mm. |
| Strategy | Model file, `inference_strategies` | Use `sync` for a stateful server designed to predict N steps and execute M. Otherwise use `async`. | π0.5 defaults to `async`. |
| `execute_horizon` | Strategy `args` | For `sync`, follow the model design (typically ≤ H/2). For `async`, omit it to use the full chunk. | For the standard π0.5 basket recipe (H = 30), `sync` uses 15 steps and `async` uses all 30. |
| `inference_rate` (async) | Strategy `args` or `inference_cfg` | Leave enough overlap when a new chunk arrives. Estimate overlap in steps as `H − (1/rate + L)/dt`. Aim for at least 8 steps and a rate no greater than about `1/(2L)`. | For the 50-step π0.5 configuration, 3 Hz gives about 36 steps of overlap. |
| `latency_k` (async, optional) | Strategy `args` | Use approximately `L/dt` to discard stale steps. | Unused on this station. |

After editing the model file, run `--check` and review the required speed and inference latency. Run once in SIM and check `step-to-step max` in the `[POLICY]` log. The required speed is approximately that value times `publish_rate`. Complete these checks before hardware trials.

**Tune a running session on DEBUG.** Change inference rate, publish rate, exec steps (`execute_horizon`) or latency k and apply the changes. They take effect immediately.

- Changes last until the station restarts. Reset does not revert them.
- Clear a field and apply to restore the strategy default. Clearing exec steps selects the full chunk.
- With `async`, fewer exec steps shorten the overlap and can make transitions more abrupt.
- To keep a setting across restarts, write it to `args` in the model file.

To add another choice such as `naive`, update the model file and restart the station.

```python
inference_strategies = {
    "_delete_": True,
    "async": dict(type="AsyncLinearOverlapInferStrategy", args={}),
    "sync": dict(
        type="BaseInferStrategy", args=dict(execute_horizon=20, sync_wait_ignore_gripper=True)
    ),
    "naive": dict(type="NaiveAsyncInferStrategy", args=dict(latency_k=4)),
}
```

`"_delete_": True` replaces the inherited strategy list so only the entries above appear in the console.

### 4.3 Add an inference protocol

For an unsupported protocol, add a file such as `myproto.py` under `src/r2s2r/deploy/runtime/policy_client/`. Replace the placeholders in this skeleton with the server's request and response formats.

```python
from r2s2r.deploy.runtime.policy_client._ws import WebSocketPolicyClient
from r2s2r.deploy.runtime.policy_client.base import PolicyRequestError
from r2s2r.deploy.runtime.registry import POLICY_REGISTRY


@POLICY_REGISTRY.register_client("myproto")
class MyProtoClient(WebSocketPolicyClient):
    @classmethod
    def from_config(cls, config, ctx):
        return cls(
            config.host,
            config.port,
            retry_until_connected=ctx.retry_until_connected,
            max_retries=ctx.max_retries,
            server_label="myproto server",
        )

    def infer(self, observation, prev_action=None, rtc_params=None):
        # observation = {"images": {cam_key: HxWx3 uint8 RGB}, "state": float32[14], "prompt": str}
        request = ...  # Build the request in the server format
        try:
            self._ws.send(self._packer.pack(request))
            actions = ...  # Read the reply and extract the action array
        except Exception as error:
            raise PolicyRequestError("myproto request failed") from error
        return {"actions": actions}  # float32 [steps, 14], absolute targets
```

The `policy_client` package loads the files in this directory automatically. Set `policy.type` to `"myproto"` in the model configuration. See `starvla.py` for a complete example.

## 5. Read logs and troubleshoot

Find `run dir` in the launch terminal or the `logs` line printed at shutdown. The session directory contains the following files.

| File | Contents |
| --- | --- |
| `station.log` | **Start here.** Key lines from each process, prefixed with `[adapter]`, `[cameras]` or `[inspatio]` |
| `inspatio.log` | Full InSpatio runtime log |
| `adapter.log` | Full hardware node log |
| `cameras.log` | Camera log |
| `session_config.py` | Configuration loaded for this session |
| `joints/` | ROS bag with targets issued by InSpatio, targets actually sent, measured joints and hardware node status |
| `cameras/published.jsonl` | Source timestamps and frame numbers for detecting dropped camera frames |

| Log prefix or keyword | What to look for |
| --- | --- |
| `[DEVICE]` | Requests to the hardware node, replies and reasons for refusals |
| `[POLICY]` | Server connection, inference latency, output shape and request failures |
| `[CMD]` | Console button presses |
| `fault` | Why the hardware node stopped following |

Set `SESSION_DIR` to the session directory you want to inspect.

```bash
R="${SESSION_DIR:?Set SESSION_DIR to the session directory}"
grep -F '[POLICY]' "$R/station.log"    # Inference status and latency
grep -F '[DEVICE]' "$R/station.log"    # Refusals and hardware node replies
grep fault "$R/adapter.log"            # Why following stopped
source /opt/ros/jazzy/setup.bash && ros2 bag info "$R/joints"
```

| Symptom | Check first | Likely cause or next step |
| --- | --- | --- |
| Startup reports another program running | Processes listed in the error | Another controller owns the hardware. Ask its operator to shut it down normally. |
| `port 8090 is in use` | `ss -ltnp 'sport = :8090'` | Another application owns the port. Use a different port, for example `INSPATIO_WEB_PORT=8091 bash stations/piper_dual/start_station_ros2.sh`. |
| `[POLICY] no inference server` | Policy server terminal | The server is down or still loading the model. |
| `returned shape` at startup | Server output | Expected absolute targets of shape `[steps, 14]` after removing any batch dimension. |
| Dataset already uses a different rate | Startup error | Choose a new dataset name (section 3.1). |
| `not_ready` after PREPARE | Reason on Device | If the followers are outside CAN control mode, select HOME ALL. |
| MOTION has no effect | `grep -F '[DEVICE] refused'` | HOME ALL has not finished, the stop latch is set or POLICY CONTROL is active. |
| DEBUG refuses a run | Console message | POLICY CONTROL is off, PREPARE was missed after STOP & HOLD, or switching to Collect or Manual revoked control. |
| Task missing from the TASK menu | Launch option `--model` | The model's `debug_tasks` supplies the list (section 3.3). It is empty without `--model`. |
| Arms stay still after starting a run | Device status line | The first target differs from the measured pose by more than 5° (`initial joint mismatch`). Use HOME ALL and retry. |
| Jerky motion | Check inference intervals with `grep -F '[POLICY]'` and the horizon with `grep 'Using async' inspatio.log` | Try `async` if using `sync`. If exec steps was reduced, clear the field and apply (section 4.2). |
| Following stops mid-run | `grep fault adapter.log` | Lost feedback, failed CAN writes or interrupted leader input. See section 3.4. |
| One follower joint stops tracking | `saturated limit` on Collect | Bring the leader back within the follower's joint range (section 3.4). |
| Yellow `follower_saturated` | `action_source_runs` in `alignment.json` | A follower reached a limit or fell more than 10° behind. The episode is usable. |
| Red `reused_image_sample` or image outside tolerance | Look for gaps in `cameras/published.jsonl`. Check that `lsusb -t` shows `5000M` for all three cameras. | RGB frames were dropped or missing depth frames affected more than three rows from one stream in an episode. Connect each camera directly to a USB 3 port on the host without a hub. |
| Yellow `reused_image_sample` (depth) | `quality_issues` identifies the depth stream | One or two dropped frames left some rows with depth one frame (33 ms) old. RGB, state and action are unaffected. The episode is usable. This often happens while the previous episode is saving. |
| Red `unverified_idle_motion` | Time of `unverified_drift` in `alignment.json` under `action_source_runs` | A follower moved more than 1° from its hold position while the leader was still, possibly after contact. Review the replay before marking PASS. |
| `WARN ... dropped a frame stamped` in `station.log` | `cameras.log` | A frame with an invalid timestamp was discarded. The station keeps running unless it receives no valid frame for one second. |
| `Unaligned raw capture saved` | Error message and `unaligned/<id>/manifest.json` | No rows aligned. A fault may have interrupted following, or a stream started more than one second late. Fix the cause and recover the raw capture (section 3.5). |
| Yellow `frame_rate_slip` | Recording rate | A camera ran slightly below 30 Hz while the recording rate was near 30 Hz. The episode is usable. Recording at 20 Hz avoids this warning. |

## 6. Local station files

Keep these files on the station PC and out of version control.

| File | Contents |
| --- | --- |
| `src/r2s2r/deploy/runtime/configs/piper/station.local.py` | Recording directory, datasets, tasks and recording rate |
| `src/r2s2r/hardware/piper/ros2/four_arm.local.yaml` | Hardware write controls, tracking speeds and gripper settings. Begin the file with `extends: four_arm.yaml`. |
| `src/r2s2r/hardware/piper/ros2/camera_bindings.local.yaml` | Required for hardware. Copy `camera_bindings.yaml` and enter the actual serial numbers of the three RealSense D435 cameras. The camera publisher rejects placeholders. You can also adjust frame rate and exposure here. |

| Setting | Location and effect |
| --- | --- |
| Leader following speed limit | `follow_joint_speed_rad_s` in `four_arm.local.yaml` (maximum 1.5 rad/s) |
| Policy speed limit | `command_joint_speed_rad_s` in `four_arm.local.yaml` (default 0.3 rad/s, maximum 1.5 rad/s). See section 4.2. |
| High-follow mode | `follow_high_follow` in `four_arm.local.yaml` (on by default) |
| Direct gripper commands without rate limiting | `follow_gripper_direct` in `four_arm.local.yaml` |
| Maximum gripper opening | `gripper_open_max_m` in `four_arm.local.yaml`. The default and maximum are 0.1 m (fully open). Use 0.09 for models trained with a 90 mm initial opening. The old key `home_gripper_open_m` raises an error. The value sets the HOME ALL opening, the opening at full leader handle travel, the policy command ceiling and the initial Setup pose. Restart after editing it. The change affects the range in subsequent recordings, so use a new dataset name when changing it. |
| Exposure | `color_controls.exposure` in `camera_bindings.local.yaml`, in units of 0.1 ms. For light sources flickering at 100 Hz, use a multiple of 10 ms. |

See `src/r2s2r/hardware/piper/ros2/config.py` for the meaning and default value of each setting.
