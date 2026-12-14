# Card: Zero-Wait Bimanual Overlap Concurrency

- **Tags**: `dual-arm`, `scheduling`, `concurrency`, `throughput`, `bimanual`
- **Symptom**: After Arm A releases an item into the container, Arm B sits idle until Arm A finishes retracting all the way back to its folded park pose — doubling total cycle time and making the system look sluggish.
- **Root Cause**: Blocking single-threaded arm execution (`pick_place_and_park(arm_a)` completes sequentially before dispatching `arm_b`).
- **Verified Fix**:
  1. Keep unused arms folded flat at `park_rest_q_deg` (never lift an arm unless it has a verified target).
  2. Split each arm's cycle into **Active Zone** (approach → grasp → transit → release → lift-clear-of-container) and **Background Retract-to-Park** (`homing` trajectory).
  3. As soon as Arm A lifts clear of the container/shared central zone and enters `homing`, **advance Arm A's homing steps concurrently in lockstep with Arm B's next approach/grasp trajectory** (`step_dual(q_left, q_right)`).
  4. Guard the shared central corridor with a lightweight minimum inter-arm EE/link distance check (`min_sep >= 0.14 m`) so concurrent motion never risks self-collision.
- **Regression Gate**: Verify measurable overlap steps (`overlap_steps > 0`) on dual-arm split tasks with `0` inter-arm collisions.
