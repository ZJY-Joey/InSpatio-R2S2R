# Card: OBB Collision-Free Grasp Angle Selection (Never Scrape or Nudge)

- **Tags**: `planning`, `grasp`, `obb`, `collision-avoidance`, `clutter`
- **Symptom**: Trying to "scrape/nudge" items away from container walls or neighbor items using closed jaws destabilizes nearby objects, tips the container, or knocks objects out of reach.
- **Root Cause**: Blindly picking a single default grasp yaw (`yaw_short`) ignores jaw-pad and wrist-flange geometry relative to surrounding container walls and neighbor object OBBs.
- **Verified Fix**:
  1. Remove any gripper-scraping heuristics completely.
  2. Model the container (`expanded +12 mm`) and every other detected item as 2D/3D oriented bounding boxes (OBBs).
  3. Evaluate candidate grasp yaws (pinch axis, `±pi` branch, and small angular offsets when valid within jaw width) by checking exact jaw-pad swept volume clearance against all obstacle OBBs from `pre_grasp` down to `grasp_z`.
  4. Select the highest-clearance collision-free grasp; if an item slips after grasping, rely on closed-loop drop detection + re-grasp rather than pushing.
- **Regression Gate**: Close-neighbor and near-bin boundary stress regimes verifying `100%` container upright and zero neighbor knock-overs.
