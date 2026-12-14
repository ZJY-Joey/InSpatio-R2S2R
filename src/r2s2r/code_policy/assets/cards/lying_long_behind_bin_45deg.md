# Card: Behind-Container Lying Long Object — 45° Sideways Blend & FK-Verified 180° Wrist Alignment

- **Tags**: `planning`, `ik`, `joint6`, `behind-bin`, `lying-box`, `clearance`
- **Symptom**: When a long lying box (e.g. lying Oreo carton) sits behind a tall or pre-filled container relative to the arm base, top-down vertical grasping either clips the container rim/contents on approach, hits elbow/wrist IK limits, or rotates `joint6` by 90°/180° into the wrong pinch orientation.
- **Root Cause**:
  1. Pure vertical wrist orientation forces the forearm across the container's upper silhouette.
  2. Naive yaw wrapping (`yaw +/- pi`) without checking actual forward-kinematics jaw-pad normal against joint limits flips the jaw into the long axis or slams into `joint6` bounds.
- **Verified Fix**:
  1. Detect when the container OBB intersects or crowds the approach corridor between arm base and target.
  2. Compute a **~35°–45° sideways-blended approach angle** tilting the wrist cleanly away from the container wall while keeping pre-grasp entry outside the container silhouette.
  3. **FK-Verified 180° `joint6` Alignment**: solve IK for BOTH `yaw` and `yaw + pi`, evaluate exact `R_ee` via forward kinematics to confirm the jaw-opening axis aligns perpendicular to the object's short pinch axis, and pick the collision-free branch with maximal `joint6` limit margin!
- **Regression Gate**: Adversarial edge suite (`lying_long_behind_filled_bin`) requiring `>= 94%` pass rate and `< 10 mm` container shift.
