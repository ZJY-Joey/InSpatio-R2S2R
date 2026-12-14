# Sim2Real Bimanual Control, Obstacle-Free Grasp & Recovery Playbook

Battle-tested Sim2Real manipulation control playbook covering OBB obstacle-free grasp angle selection, 45-degree behind-container approach with FK-verified 180-degree wrist alignment, live 2D crowded-bin slot and height placement, 50/100Hz smooth PCHIP+C2 S-curve streaming, zero-wait bimanual overlap concurrency, and dynamic disturbance/drop recovery. Use when engineering or optimizing classical or hybrid robot manipulation policies.

## 1. Obstacle-Aware Optimal Grasp Selection (No Scraping / No Colliding)
Never rely on "scraping/nudging" objects with fingers when an object sits near a container or neighbor. Instead, solve collision-free grasp geometry directly from the live scene OBBs:
1. Build 2D/3D oriented bounding boxes (OBBs) for the container (`expanded +10..15 mm`) and every other detected tabletop object.
2. Score candidate grasp angles around the target's pinch axis (`yaw`, `yaw + pi`, plus bounded tilted/angled offsets when adjacent to walls) for:
   - **Finger-pad & wrist-flange clearance** against container walls and neighbor OBBs at both `pre_grasp` and `grasp` depths.
   - **Joint-limit & manipulability margin** (avoiding wrist singularities).
   - **Real-Time Budget Guard (NO Brute-Force IK Grids!)**: NEVER write 4–5 nested loops calling `solve_ik()` 500–800 times inside `act()` (a single unreachable search spike can stall `act()` for minutes and break real-hardware 100 Hz heartbeats!). Score candidates geometrically in O(1) using 2D/3D OBB clearance FIRST, then run `MuJoCoArmKinematics.solve_ik()` ONLY on the Top 6–12 ranked candidates!
3. **Behind-Container Lying Long Objects (45° Sideways-Blended Approach + FK-Verified 180° Wrist Alignment)**:
   - When a long lying object (e.g., lying Oreo/carton) sits behind a tall/filled container along the arm's reach ray, pure top-down descent collides with the container rim or hits wrist limits.
   - Blend a `~35°–45°` sideways/angled approach vector tilted away from the container wall while shifting the pre-grasp entry away from the rim.
   - **Critical `joint6` parity check**: verify jaw-opening direction via exact forward kinematics (`R_ee`) for BOTH `yaw` and `yaw + pi` and choose the branch closest to current `q[5]` with confirmed pad normal perpendicular to the object's short axis! Never blindly flip `±pi` without checking FK jaw orientation and joint limits.

## 2. Live 2D Crowded-Bin Interior Slot & Height-Aware Placement
Never drop every item at bin center or rely on blind fixed offsets — pre-filled or multi-item containers will stack, straddle the rim, or tip over.
1. Always run live depth scanning inside the bin interior (masking robot link points within `75 mm`), even for the first item (the bin may already be pre-filled!).
2. Compute item-footprint-aware safe interior bounds `[-max_lx, +max_lx] × [-max_ly, +max_ly]` (larger wall padding for extra-tall items; narrower lengthwise shift for long flat items).
3. Score a dense 2D grid (e.g. `9 × 5`) combining:
   - Local footprint height (`p90(h)` and high-point fraction inside `item_radius + 14 mm`),
   - Standing-obstacle repulsion (`>= 105 mm` clearance from existing upright items),
   - Recent-drop soft memory (auto-cleared whenever the container moves `> 25 mm`),
   - Empty-bin half split on multi-item tasks (first item takes the acting arm's nearer half, leaving the opposite half completely open).
4. **Height-Aware Release Z**: adjust release height above the local measured floor/obstacle profile (`max(floor_z, local_p85_z) + clearance`) while keeping approach transit strictly above `max(rim_z, max_interior_item_top_z) + safety_margin` so carried items never clip tall objects already standing in the bin!

## 3. Smooth 50 Hz Planning + 100 Hz Streaming + Zero-Wait Bimanual Concurrency
- **Zero-jerk motion**: interpolate joint waypoints via C1 shape-preserving `PchipInterpolator`, time-parameterized with a C2 cosine-blended trapezoidal S-curve strictly clamped to `v_max`.
- **Resume ramp**: whenever resuming after any camera/compute pause where `max(|q_cmd[0] - q_meas|) > 0.008 rad`, prepend a smooth ramp from `q_meas`.
- **Remote 100 Hz streaming**: send validated chunks (`~0.5 s`) to the robot-host streamer rather than 18 Hz per-frame RPCs.
- **Zero-Wait Bimanual Overlap Concurrency**:
  - Keep truly idle arms folded flat at `park_rest_q_deg`.
  - As soon as Arm A finishes releasing an item and clears the shared/container zone on its return-to-park trajectory, **immediately dispatch Arm B to pick the next item concurrently** in the same step loop (no waiting for Arm A to finish homing first!), while maintaining a workspace collision guard on the shared central zone.

## 4. Closed-Loop Real-Hardware Execution Primitives & Disturbance Recovery
Always reuse the contract-driven primitives in `r2s2r.policies.code_policy.classical.execution` & `placement.py` instead of hand-coding brittle timeout loops:
- **Deadlock-proof arrival under PD gravity droop (`JointArrivalMonitor`)**: blend intermediate via-points without stopping (`~3.5°`), and apply 3-tier arrival (exact fast-pass / `0.04 s` steady-state / `0.10 s` droop band with `0.35 s` anti-deadlock ceiling) + `payload_carry_speed()` for tall-item swing damping.
- **Physical encoder gripper gating (`PhysicalGripperGate`)**: wait until physical `obs.gripper_pos` truly stalls on the item + holds preload (`0.22 s`) before lifting; on `release`, snap command immediately to `obs.gripper_pos` (eliminates dead preload ramp) and wait up to `4.5 s` until physical encoder reaches full open + `0.15 s` settle before retracting; confirm `is_physically_open()` before parking/done.
- **Oblique wall-bleed & 3D clearance (`sample_diverse_bin_slots` + `verify_release_clears_container`)**: trim both front (`-Y`) and back (`+Y`) inner-wall depth bleed, thin candidates spatially (`>= 8 mm`) across the entire container, verify 3D palm shell + opened pads + 4 parcel corners, and never fall back to tabletop `relay` when the container is reachable!
- **Deadlock-proof moving-container tracking (`BinWaitTracker`) & Final Pre-Open Gate**: require 2 consecutive unobstructed full-4-wall frames shifted `> 28 mm`, widen settle tolerance to `12 mm`, and exit cleanly on `1.0 s` occlusion / `1.8 s` total timeout so arm occlusion never hangs execution.
- **Multi-item clearing (`EmptyTableGuard`) & wrist-limit radial tilt (`solve_ik_with_radial_tilt`)**: never increment `empty_views` while retiring arm(s) occlude the scene camera, and sweep bounded radial tilts when low transverse boxes hit wrist pitch stops.
- **Mid-air drop detection**: monitor gripper opening continuously (`< 5 mm` ultra-flat, `< 8–10 mm` standard for 3 steps) -> abort transit immediately, scan in-place via wrist+front RGB-D, retry with `+90°` yaw.

## Reusable Implementation & Cards
- Reference code: `src/r2s2r/policies/code_policy/classical/kinematics.py` (`MuJoCoArmKinematics` + `verify_tool_geometry` + `solve_ik_with_radial_tilt`), `execution.py` (`JointArrivalMonitor`, `PhysicalGripperGate`, `BinWaitTracker`, `EmptyTableGuard`, `payload_carry_speed`), `placement.py` (`sample_diverse_bin_slots`, `verify_release_clears_container`), `planning.py`, `trajectory.py`; end-to-end 6-DOF example: `examples/01_desktop_quickstart/code_policy_6dof/`.
- Experience cards: `src/r2s2r/code_policy/assets/cards/obb_no_scrape_grasp.md`, `src/r2s2r/code_policy/assets/cards/lying_long_behind_bin_45deg.md`, `src/r2s2r/code_policy/assets/cards/crowded_bin_2d_slot_height.md`, `src/r2s2r/code_policy/assets/cards/bimanual_zero_wait_overlap.md`, `src/r2s2r/code_policy/assets/cards/dynamic_disturbance_preopen_gate.md`, `src/r2s2r/code_policy/assets/cards/stream_100hz_smooth_control.md`, `src/r2s2r/code_policy/assets/cards/real_servo_droop_arrived_and_phantom_chunk.md`, `src/r2s2r/code_policy/assets/cards/physical_gripper_encoder_close_release_wait.md`, `src/r2s2r/code_policy/assets/cards/bin_interior_bleed_3d_wall_guard_and_wait_bin.md`, `src/r2s2r/code_policy/assets/cards/multi_item_retiring_occlusion_and_j5_tilt.md`.
