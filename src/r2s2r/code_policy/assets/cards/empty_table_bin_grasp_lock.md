# Card: 4-Wall Container Lock & Empty-Table Zero-Bin-Grasp Guard

- **Tags**: `perception`, `container`, `empty-table`, `false-positive`, `bin-grasp`
- **Symptom**: After all tabletop items have been placed into the container (or when one half of the table is empty), the robot mistakenly classifies a container wall, rim flying-pixel halo, or an already-placed tall item leaning near the rim as a new tabletop item — and tries to grasp the container or empty table!
- **Root Cause**:
  1. Placed items alter the bin cluster centroid, allowing a rim wall segment to escape the bin exclusion mask.
  2. Single-frame depth noise near the bin rim or bare table passes loose minimum-area thresholds.
- **Verified Fix**:
  1. **4-Wall Rim Solidity Lock (`bin_rim_present_at_pose`)**: verify point support along all 4 perimeter walls of `cached_bin` (`±11 mm` band). While all 4 walls hold, keep `cached_bin` locked so interior items can never drift the container pose.
  2. **Strict Container Exclusion & Rim-Artifact Filters**:
     - Mask interior + expanded outer wall (`margin = +14..18 mm`), preserving only tall items strictly outside the outer wall.
     - Reject bin-wall fragments (`long > 140 mm, 65 <= h <= 118 mm`), rim halos (`d_bin < 26 mm, short < 24 mm, h < 112 mm`), and tall already-placed items (`h > 115 mm, d_bin < 34 mm, z_low > z_table + 65 mm`).
  3. **Empty-Table Confirmation**: require consistent multi-frame verification before accepting marginal small clusters; if zero valid tabletop items exist, park cleanly instead of grasping blindly.
- **Regression Gate**: Dedicated empty-table + pre-filled crowded-bin test verifying **0 false grasps** across 20+ frames with items standing inside the bin.
