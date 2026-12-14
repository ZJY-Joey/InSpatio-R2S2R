# Sim2Real Know-How Experience Card Library

Inspired by `real2worlds2real/policy_development/library/`, each card distills a battle-tested Sim2Real failure pattern, root-cause diagnosis, verified engineering fix, and regression check. Agents should consult this index during Phase 5 of `sim2real-policy-forge` before guessing ad-hoc patches.

| Card | Failure Symptom | Domain |
| :--- | :--- | :--- |
| [stl_inverted_normals.md](./stl_inverted_normals.md) | Solid objects appear half-invisible or split into stubs in MuJoCo depth | Asset Fidelity |
| [flat_glossy_rgb_depth.md](./flat_glossy_rgb_depth.md) | Ultra-flat (`15–25 mm`) or glossy items missed or confused with wood table ripple | Perception |
| [d435_top_slice_bleed.md](./d435_top_slice_bleed.md) | Lying cartons/boxes look 2x longer and offset by `60–90 mm` on real D435 | Perception |
| [empty_table_bin_grasp_lock.md](./empty_table_bin_grasp_lock.md) | Robot grasps the container or empty table after all tabletop items are cleared | Perception & Logic |
| [obb_no_scrape_grasp.md](./obb_no_scrape_grasp.md) | Gripper collides with container walls or adjacent objects instead of clean pinch | Grasp Planning |
| [lying_long_behind_bin_45deg.md](./lying_long_behind_bin_45deg.md) | Reaching a long lying box behind a filled container hits rim or twists wrist 180° | Grasp Planning & IK |
| [crowded_bin_2d_slot_height.md](./crowded_bin_2d_slot_height.md) | Second/third item stacks on existing items, straddles bin rim, or clips tall contents | Placement |
| [bimanual_zero_wait_overlap.md](./bimanual_zero_wait_overlap.md) | Second arm waits idly until first arm finishes returning all the way home | Dual-Arm Scheduling |
| [dynamic_disturbance_preopen_gate.md](./dynamic_disturbance_preopen_gate.md) | Human slides bin mid-transit/lowering or object slips mid-air -> drop or abort | Closed-Loop Recovery |
| [stream_100hz_smooth_control.md](./stream_100hz_smooth_control.md) | Jerky ~6–18 Hz motion over network or `[MAX_VEL]` fault after camera frame pause | Control & Streaming |
| [real_servo_droop_arrived_and_phantom_chunk.md](./real_servo_droop_arrived_and_phantom_chunk.md) | Real PD gravity droop hangs `wait_arrived`, phantom chunk velocity spike, or tall-item swing | Control & Hardware |
| [physical_gripper_encoder_close_release_wait.md](./physical_gripper_encoder_close_release_wait.md) | Arm lifts before clamping, retracts before slow unwind finishes (drags item), or parks closed | Gripper & Homing |
| [bin_interior_bleed_3d_wall_guard_and_wait_bin.md](./bin_interior_bleed_3d_wall_guard_and_wait_bin.md) | Oblique D435 front/back wall bleed, wall collision or false tabletop `relay`, or `wait_bin` hang | Placement & Recovery |
| [multi_item_retiring_occlusion_and_j5_tilt.md](./multi_item_retiring_occlusion_and_j5_tilt.md) | Stops after 1 item due to retiring-arm occlusion, or skips low transverse box at wrist limit | Multi-Item & IK |
