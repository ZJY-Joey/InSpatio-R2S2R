# Card: Real PD Servo Gravity Droop, Deadlock-Proof Arrival & Anti-Phantom Chunking

- **Tags**: `control`, `wait_arrived`, `droop`, `gravity`, `pd-servo`, `deadlock`, `phantom_chunk`, `chunking`, `via-point`, `carry-speed`, `smoothness`
- **Symptom**:
  1. Policy passes 100% in MuJoCo simulation, then hangs indefinitely on real hardware in `lift`, `descend`, or `park` with `wait_arrived(err=0.6..2.5deg, vel=0.00)`.
  2. Trajectory chunking over remote HTTP/SSH bridges stalls on `k=1` with a fake high velocity spike (`~0.5 rad/s`) even when the arm is completely stationary.
  3. Carrying extra-tall items (`> 16 cm`) at full unloaded speed causes payload swing and knocks over or shifts the container.
- **Root Cause**:
  1. **Gravity & payload PD steady-state droop**: Real position/PD servos exhibit `0.6°–3.5°` steady-state droop (especially wrist/shoulder pitch joints carrying a payload — e.g. `+2.14°` measured on Piper J5). Tight simulation arrival tolerances (`< 1.0°–1.5°`) are physically unreachable.
  2. **Phantom chunking from encoder ceilings**: Comparing commanded gripper target (e.g. `90 mm`) against a physically capped encoder reading (`87.6 mm`) creates a permanent `2.4 mm` phantom delta that launches a trajectory chunk on every step; seeding `q_prev_prev` from drooped `obs.q_pos` instead of `prev_q_ref` injects a fake `droop / dt` velocity spike on step `k=1`, continually resetting arrival timers!
  3. **Stop-and-go via-points & uniform carry speed**: Stopping to zero velocity at every intermediate waypoint creates jerky motion; carrying tall objects at unloaded velocity excites pendulum swing.
- **Verified Fix (Robot-Agnostic)**:
  1. **Use `JointArrivalMonitor`** (`r2s2r.policies.code_policy.classical.execution`):
     - **Via-point blending**: pass intermediate waypoints continuously within `~3.5°` without braking to zero velocity.
     - **3-tier deadlock-proof arrival**: Tier 1 instant pass (`<= 0.8°`, `vel <= 0.065`); Tier 2 crisp steady-state (`<= 1.2°`, `vel <= 0.025` for `0.04 s`); Tier 3 gravity-droop band (`<= 2.0°` unloaded / `<= 4.6°` loaded for `0.10 s`) with a **hard anti-deadlock ceiling (`0.35 s`)** once inside the droop band.
  2. **Runtime PD lead & anti-phantom chunking** (built into `RealRobotWorker` automatically):
     - `_clamp_action` rate-limits from `prev_cmd` with bounded lead (`max_lead ~ 4°`) so real PD servos receive normal torque without starving at `0.3°`;
     - Chunk rollout tracks commanded `prev_g_cmd` & `prev_q_ref` (never raw drooped `obs.q_pos` or capped `obs.gripper_pos`).
  3. **Payload-aware velocity scaling**: use `payload_carry_speed(base_vel, carrying=..., item_height_m=..., near_contact=...)` (`~0.80x` normal carry, `~0.55x` extra-tall `>= 16 cm`, `~0.38x` near-contact touchdown).
- **Regression Gate**:
  - Inject static unloaded/loaded droop (`1°–2.5°`) and physical gripper ceiling `< max_opening_m` via `sim_helpers.ActuatorFidelitySimulator` in MuJoCo `sim2real_perturbed` regimes; verify `0` hangs and `park_ok == True` via `r2s2r code-policy diagnose`.
