# Card: Smooth 50 Hz PCHIP+C2 S-Curve Planning & 100 Hz Remote Streaming

- **Tags**: `control`, `trajectory`, `streaming`, `100hz`, `max-vel`, `smoothness`
- **Symptom**: Real-robot motion stutters visibly (`~18 Hz` step-stop-step) over SSH/HTTP RPCs, or firmware aborts with `[MAX_VEL]` immediately after pausing to read a camera frame.
- **Root Cause**:
  1. Sending one joint setpoint per HTTP round-trip injects network jitter into the servo loop.
  2. Linear waypoint stitching creates velocity kinks; resuming a planned chunk after a camera pause starts from planned `seg[0]` rather than servo-lagged `q_meas`, creating an instantaneous step jump.
- **Verified Fix**:
  1. Discretize trajectories at `50 Hz` using shape-preserving `scipy.interpolate.PchipInterpolator` time-parameterized with a **C2 cosine-blended trapezoidal S-curve** strictly clamped to `v_max` (just below firmware limit, e.g. `0.28 rad/s` for `0.30 rad/s` cap).
  2. Before executing any chunk after a pause, inspect `q_meas`: if `max(|seg[0] - q_meas|) > 0.008 rad`, prepend a smooth measured-state resume ramp (`resample_from_measured`).
  3. Send trajectory chunks (`~0.5–1.0 s`) to a local `100 Hz` robot-host streamer (`/execute_trajectory` / `/execute_multiarm_trajectory`) that linearly upsamples locally at `10 ms` with `0 ms` local drop-stop monitoring and instant abort on `/stop_motion` or `SIGINT`. Set `supports_trajectory_chunks = True` on your `HardwareTransport` (or reuse `r2s2r/code_policy/transports/http_100hz.py` / `robots/piper/`) so `RealRobotWorker` batches pure-motion ticks automatically (`8–10x` fewer network round-trips).
  4. See also `real_servo_droop_arrived_and_phantom_chunk.md` for PD lead clamping (`prev_cmd`), anti-phantom chunking (`prev_g_cmd`/`prev_q_ref`), and deadlock-proof gravity-droop arrival.
- **Regression Gate**: Check max commanded joint velocity `<= v_max`, step-to-step smoothness, and verify `obs_rtt_ms` + `trajectory_chunks=True` in `deploy_real.py --check-only`.
