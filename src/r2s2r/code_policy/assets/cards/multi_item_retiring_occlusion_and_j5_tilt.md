# Card: Multi-Item Clearing Under Retiring-Arm Occlusion & Wrist-Limit Radial-Tilt IK

- **Tags**: `multi-item`, `empty_views`, `retiring`, `occlusion`, `early-stop`, `ik`, `wrist-limit`, `j5`, `radial_tilt`, `transverse`
- **Symptom**:
  1. Policy clears only 1 tabletop object and terminates immediately (`done=True`) while other items remain untouched on the table.
  2. Low transverse boxes/packages near the arm's front or far edge fail pure top-down IK (`joint limit reached`, e.g. wrist pitch `J5` stop on 6-DOF arms) and get skipped.
- **Root Cause**:
  1. **Retiring-arm camera occlusion counted as empty table**: After Arm A releases an item and starts returning to park (`retiring`), its forearm temporarily shadows the remaining tabletop items in the overhead camera. Incrementing `empty_views` during retiring trips the `empty_views >= 2` termination rule prematurely!
  2. **Pure vertical (`0°` tilt) wrist singularity / pitch stop**: On 6-DOF serial arms, reaching low transverse poses near inner/outer workspace boundaries forces the wrist pitch joint (e.g. `J5 = +70°` on Piper) against its mechanical stop even though a slight `10°–20°` radial tilt is cleanly reachable and safe.
- **Verified Fix (Robot-Agnostic)**:
  1. **Use `EmptyTableGuard`** (`r2s2r.policies.code_policy.classical.execution`):
     - Call `empty_guard.update(len(items), retiring_arms_active=bool(retiring_arms))`.
     - **Never** increment `empty_views` while any arm is retiring or moving across the scene camera FOV, and **never** increment on transient planning/IK retry — only on genuinely unobstructed `0`-item frames!
  2. **Use `MuJoCoArmKinematics.solve_ik_with_radial_tilt()`** (`kinematics.py`):
     - Attempts pure top-down 180° branch IK first (`tilt = 0.0`); if IK fails or `limit_margin_rad < 0.05`, automatically sweeps bounded radial tilts `(0.15, 0.22, 0.30, 0.36 rad)` along the base-to-target ray to pick a comfortable joint-limit-safe grasp pose!
  3. **Verify tool frame geometry up front**: call `kin.verify_tool_geometry(q_ref)` at startup to verify exact `tool_z` approach axis, jaw closing axis, and flange-to-pinch offset (eliminates `20 mm vs 24 mm` pad-center guessing and mirrored dual-arm wrist bugs!).
- **Regression Gate**:
  - Test multi-item episodes (`>= 2` items, including transverse low boxes) and confirm `subgoals_completed == subgoals_total` across all seeds (`r2s2r code-policy eval --split dev`).
