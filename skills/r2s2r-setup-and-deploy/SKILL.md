---
name: r2s2r-setup-and-deploy
description: Set up an R2S2R machine for its chosen workload, verify the installed CLI, and guide an on-site operator through staged PiPER station acceptance.
---

# Set up a machine and hand off a PiPER station

Use this playbook from the repository root. Finish software-only requests at the role's
success check. Physical acceptance starts separately with an operator at the station.

## Discover the host before choosing a role

Run read-only inventory on the machine named by the user. If multiple hosts are involved,
keep a separate interpreter, disk and verification record for each one.

- Identify the OS and architecture with `uname -sm`. Read `/etc/os-release` on Linux
  or use `sw_vers` on macOS. Record whether this is the host or a container.
- Locate `uv`, `python` or `python3`, and record their versions. Inspect the active
  interpreter's `sys.executable` and `sys.prefix` before choosing an install destination.
- Use `df -h .` and check the proposed environment, cache and data volumes as well.
  Collection needs room for assets, intermediate trajectories, rendered video and export.
- If available, use `nvidia-smi` to inspect GPU, driver, free VRAM and existing jobs.
  Check `nvcc --version` when a toolkit is installed. The CUDA version in the driver
  report is a compatibility ceiling. Record the toolkit and framework versions separately.
- Check for `ros2`, the sourced `ROS_DISTRO`, and a Jazzy installation. On Linux,
  `ip -details link show type can` lists SocketCAN interfaces without sending frames.
  Check their TX counters in sysfs and look for existing control processes.
- Record missing tools as unavailable. CPU-only desktop use is supported. Leave an active
  robot or GPU workload with its owner. Hardware serial discovery belongs to station setup.

Present the inventory, then ask which workload the user wants on this host. A GPU or a
CAN adapter alone does not select a role. Use the [machine matrix](../../docs/architecture.md#runtime-workflow)
to map these six choices to the four machine types.

| Requested role | What this machine will do |
|---|---|
| `desktop quickstart` | Evaluate the bundled six-joint task in MuJoCo on CPU. |
| `real2sim` | Build or check world assets and calibration offline. |
| `collect` | Run Isaac Lab on the licensed simulator host and export episodes. |
| `train` | Prepare a dataset view, train with StarVLA and export a policy package. |
| `serve` | Load a compatible policy package on the model host for inference. |
| `station` | Run the torch-free station, bind devices and check its configuration. |

Confirm the role, environment location and any missing prerequisites before installing.
Multiple roles on one host may need separate environments. Preserve any known-working
station environment and model service so the operator can return to them.

## Install and probe the selected role

Use native uv and the [role constraints](../../requirements/README.md). Follow the
linked install recipe for that role in its own environment. Record the interpreter path
and run `r2s2r --help` using its installed executable. Help checks verify routing only.

### Desktop quickstart

Follow the [desktop quickstart](../../README.md#desktop-quickstart) in a fresh environment.
Use its temporary task copy because validation writes a binding into the task directory.
Run `r2s2r code-policy --help`, then the documented validation and stage1 evaluation.
Check the binding and the development scorecard for successes, attempts and safety.

### Real2Sim

Use the [world-building installation command](../../README.md#choose-your-machine-role)
for tools that run outside Isaac Sim. Use `r2s2r world --help` and `r2s2r piper --help` to probe
the installation. For actual inputs, follow the [world-building workflow](../r2s2r-world-building/SKILL.md)
or the [calibration workflow](../r2s2r-station-calibration/SKILL.md). Live capture needs
separate station authorization. Recorded captures can be processed offline.

### Collect

Install the host simulator following the [official Isaac Lab guide](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html)
and the [collector setup](../../docs/collect/getting_started.md). The reference pair is
Isaac Sim 6.2 and Isaac Lab 3.0 on Python 3.12. In that environment install the listed
collector dependencies, then attach this checkout with `uv pip install --no-deps -e .`.
Probe with `r2s2r collect --help` and `r2s2r dataset validate --help`. Check authorized
assets against the supplied manifest before running a requested collection job.

### Train and serve

For StarVLA, use its separate Python 3.10 environment with the upstream prerequisites.
Follow the [StarVLA installation and package guide](../../src/r2s2r/train/starvla/README.md).
From the repository root in that environment, run `python tools/upstreams.py install starvla`
and `uv pip install --no-deps -e .`. Verify the installed CLI with `PYTHONPATH` unset.
Run `r2s2r train starvla --help` or `r2s2r serve starvla --help`, as applicable.
The built-in eager recipe is `piper_dual_qpos_20hz_h30` (20 Hz, 30 actions).
Training jobs and inference services start only when included in the user's request.

### Station

Use the [native Jazzy setup](../../stations/piper_dual/setup.md) on the reference station
(Python 3.12), or the optional [station container](../../tools/image/README.md)
with `--target station`. Check device visibility in the selected runtime.
Verify that `rclpy` imports and that `importlib.util.find_spec("torch") is None`
in the station interpreter. Keep model dependencies in their model environment.
Probe `r2s2r deploy check --help`. A configured station also needs the actual check below.

## Bind the station locally

Use this section only on the confirmed station. Read the [station files and setup guide](../../stations/piper_dual/setup.md)
and the [operating procedure](../../stations/piper_dual/usage.md) before preparing files.

1. With writes disabled, enumerate the USB-CAN adapters using the read-only udev query
   in [four_arm.yaml](../../src/r2s2r/hardware/piper/ros2/four_arm.yaml). Enumerate RealSense
   devices with `rs-enumerate-devices` or read their labels. Have the operator match
   each physical connection to its arm or camera role. USB order and `can0` are not identities.
2. For each destination below, check `git ls-files -- <path>` returns no entry and
   `git check-ignore -v -- <path>` identifies the repository ignore rule. Check the
   resolved destination and refuse symlinks. Use a new regular file for each binding;
   when updating, preserve existing settings and replace only the approved local file.
3. Write `four_arm.local.yaml` beside the tracked arm template. Set `extends: four_arm.yaml`
   and supply the full adapter map for the confirmed topology. Use `followers_only`
   only on a follower-only station. Keep follow, hold and home write switches off at L0.
4. Copy [camera_bindings.yaml](../../src/r2s2r/hardware/piper/ros2/camera_bindings.yaml)
   to its sibling `camera_bindings.local.yaml` for a new station. Bind the confirmed
   serials to `front`, `left_wrist` and `right_wrist`; preserve the stream settings.
   Keep serials inside ignored local files. Never edit a tracked template or stage a binding.
5. Prepare the ignored `station.local.py` with the site's absolute storage path, tasks
   and recording rate as documented. Use a new temporary directory for the generated
   session config. The checker writes this file, so it must never point to a tracked file.

Run the station CLI from the checkout root in the Jazzy environment. With `scratch`
set to the new temporary directory, run the no-model check first:

```sh
driver=src/r2s2r/hardware/piper/ros2
r2s2r deploy check "$scratch/session.py" \
  --settings "$driver/four_arm.local.yaml" --bindings "$driver/camera_bindings.local.yaml"
```

Require exit zero and inspect the reported write switches, ABI, storage and recording rate.
If bindings or the station overlay are missing, report the check as pending. A passing
software check establishes neither physical wiring nor permission to move.

## Physical acceptance with the on-site operator

**Never enable motors or send a motion command automatically without both on-site
confirmation of a reachable, working emergency stop and explicit authorization for
the specific physical action.** A setup request, a passing probe, or authorization
for a previous level does not grant that permission.

- **L0 — read-only wiring.** With the operator present, check mapped roles, feedback
  freshness, camera views, the ROS namespace and TX counters. Keep one controller owner.
  Unexpected TX or an ambiguous binding stops progression.
- **L1 — stop and lock.** Use simulation or a no-motion check to verify CAN exclusivity,
  disconnect handling and stop latching. Have the operator confirm the physical E-stop
  and recovery procedure. Record the result before requesting any movement.
- **L2 — one low-speed step.** After explicit authorization, have the operator supervise
  one bounded jog in a clear workspace. Check direction, measured travel, stopping and
  limits. Stop on stale feedback, clipping or a fault and keep the receipt.
- **L3 — supervised closed loop.** Match endpoint, camera order, units, control rate and
  chunk length to the validated checkpoint. Check the approved `r2s2r serve` endpoint
  without motion first. Obtain separate authorization for a short supervised trial.
  For an older checkpoint, its validated existing service can be used with the station
  client. Keep the previous environment and checkpoint available for rollback.

## If a probe fails

| Symptom | Check before retrying |
|---|---|
| Mesh or Parquet contains a Git LFS pointer | Fetch the authorized LFS content and verify its digest before loading it. |
| A GPU import reports CUDA or library conflicts | Inspect the selected interpreter, driver and framework build; follow that family’s install guide in its own environment. |
| `REPLACE_ME_` or a duplicate serial appears | Recheck the physical mapping and the ignored overlay selected by the checker. |
| No feedback on `/inspatio/piper` | Inspect the ROS domain, resolved namespace and topic names on both ends without publishing. |
| CAN counters change unexpectedly | Identify the existing owner with the operator and leave motion inhibited. |

Hand back the role, interpreter, commands actually run, exit codes, and the highest
level the operator verified. Advance only after the operator clears the next physical gate.
