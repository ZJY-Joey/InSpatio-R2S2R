# Card: Dynamic Human Disturbances — Final Pre-Open Gate, Central Relay & Drop Recovery

- **Tags**: `recovery`, `disturbance`, `moving-bin`, `drop-recovery`, `closed-loop`
- **Symptom**:
  1. Human moves the container while the robot is carrying or lowering the object -> robot opens jaws over empty table.
  2. Human drags the container out of the holding arm's reach -> robot drops object and aborts.
  3. Object slips from jaws mid-lift -> robot flies an empty gripper to the container.
- **Root Cause**: Open-loop transit/lowering after initial planning and lack of continuous gripper/container feedback.
- **Verified Fix**:
  1. **Chunked Live Container Tracking**: split transit into `~0.5 s` chunks; re-verify `bin_rim_present_at_pose` between chunks with an occlusion anti-oscillation guard (`pos_shift > 32 mm` or `dyaw > 12°`, requiring `>= 45%` point density).
  2. **Final Pre-Open Gate**: re-check live container pose **immediately before opening jaws inside the bin**. If shifted during lowering: **keep jaws closed**, lift straight up, and re-route mid-air!
  3. **Dynamic Relay Fallback**: if the moved container leaves the holding arm's reach, try a nearer interior pocket first, else switch dynamically to a **shared central tabletop staging spot** so the opposite arm finishes placement.
  4. **Height-Adaptive Drop-Stop & In-Place Recovery**: monitor gripper opening continuously (`< 5 mm` flat, `< 8–10 mm` standard for 3 steps) -> abort transit immediately, scan directly beneath with wrist + front RGB-D, retry with `+90°` yaw.
- **Regression Gate**: Dedicated 5-case dynamic disturbance suite (`5/5`) + 2-case mid-air drop recovery suite (`2/2`).
