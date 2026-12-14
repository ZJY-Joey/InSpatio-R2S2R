# Card: Closed-Loop Physical Gripper Close, Release Unwind & Open-Jaw Homing

- **Tags**: `gripper`, `close`, `release`, `unwind`, `preload`, `lift-early`, `drag`, `park`, `home`, `encoder`, `open-first`
- **Symptom**:
  1. Arm lifts before jaws finish closing on the object -> air grasp or slip.
  2. After lowering into the container, arm retracts while jaws are still partially closed -> drags/lifts the item back out of the container!
  3. After episode finishes (or during `--home` recovery), grippers remain half-closed, or homing triggers a station `joint hold not confirmed` fault.
- **Root Cause**:
  1. **Finite physical jaw speed & preload unwind delay**: Real grippers and ROS safety layers rate-limit jaw motion (e.g., `~40–60 mm/s` on Piper). During `close`, commanding deep preload (e.g. `5 mm`) drives the internal setpoint down to `5 mm` while the object stops the fingers at `42 mm`. On `release`, starting the command ramp from `5 mm` wastes `0.4 s` and unwinding `5 mm -> 42 mm -> full_open` takes `~2.3 s` — tripping naive `1.5–2.2 s` timeouts right as the fingers barely clear the item!
  2. **Command vs. physical ceiling mismatch**: Physical full-open encoder readings may sit slightly below the command ceiling (e.g., `87.6 mm` vs `90.0 mm` on Piper; calibrate for your robot via `--check-only`). Waiting for exact `>= max_opening_m` hangs forever.
  3. **Missing stationary tail before `park()`**: Disabling commanding immediately on the final moving waypoint leaves residual joint velocity, faulting strict station hold checks.
- **Verified Fix (Robot-Agnostic)**:
  1. **Use `PhysicalGripperGate`** (`r2s2r.policies.code_policy.classical.execution`, initialized via `GripperGateConfig.from_contract(robot)` for ANY gripper stroke or gripless arm):
     - **`close`**: use brisk speed for standard objects (`~0.24 m/s`) and gentle speed (`~0.14 m/s`) for ultra-flat (`< 35 mm`) objects to avoid tabletop crush; pin stability reference `_ref_meas` at window start so slow finite-rate closing never false-triggers early, and confirm grasp ONLY after physical `obs.gripper_pos` truly stalls + holds firm preload (`0.22 s`).
     - **`release`**: on entry (`begin_release`), immediately snap `cmd_m = max(cmd_m, obs.gripper_pos)` to eliminate dead preload ramp; wait up to `release_timeout_s` (`>= 4.5 s`) until physical `obs.gripper_pos >= goal - max(4 mm, 5.5% * stroke)` AND settles for `0.15 s` before retracting!
     - **`clear` / `final_park`**: check `is_physically_open(obs.gripper_pos)` before signaling `done=True`.
  2. **Safe Recovery Homing (`--home`)**: always open grippers to safe max BEFORE moving joints, cosine-ramp smoothly to `park_rest_q_deg`, and append a `0.2 s` stationary hold tail before calling `park()` (built into `Http100HzHardwareTransport.home_smooth`, `PiperHardwareTransport.home_smooth`, and `deploy_real.py --home`).
- **Regression Gate**:
  - Enable `HardwareFidelityConfig(grip_speed_m_s=0.045..0.055, physical_max_opening_m=0.97*max_open)` in MuJoCo `sim2real_perturbed` regimes and verify `grip_open_ok == True` in `r2s2r code-policy diagnose` and `sim_helpers.check_end_of_episode_park()`.
