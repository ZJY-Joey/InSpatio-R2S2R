# Card: Oblique Container Wall Bleed, 3D Wall-Clearance Guard & Deadlock-Proof `wait_bin`

- **Tags**: `placement`, `bin`, `wall_bleed`, `d435`, `collision`, `release_clears_bin`, `relay`, `wait_bin`, `occlusion`, `deadlock`, `slot`
- **Symptom**:
  1. Empty container appears occupied near the front or back wall on real oblique stereo RGB-D cameras, pushing placement toward the rim or failing slot planning (`lift_dest_failed`).
  2. Top-K ranked slots all cluster tightly against one side wall; when 3D wall-clearance rejects that corner, the arm either collides with the container wall or wrongly falls back to tabletop `relay` instead of placing inside the container!
  3. Arm hangs indefinitely in `wait_bin` during transit because the arm itself partially occludes the overhead camera or container pose jitter exceeds `5 mm`.
- **Root Cause**:
  1. **Front AND back oblique inner-wall depth bleed**: Oblique overhead RGB-D cameras (e.g. Intel RealSense D435) cast sparse flying-pixel depth bleed (`7–28` points) inside BOTH the near (`-Y`) and far (`+Y`) container walls even when completely empty.
  2. **Clustered slot selection & naive 2D center checks**: Taking the top-8 grid points without spatial thinning clusters all candidates in one corner; checking only the parcel center ignores the **palm housing width** (below `rim_z - 2 mm`), **opened finger pads** (below `rim_z + 4 mm`), and **all 4 tilted parcel bottom corners**.
  3. **Unbounded `wait_bin` loop**: Triggering `wait_bin` on single-frame jitter and waiting forever for `< 5 mm` stillness deadlocks whenever the moving arm occludes the container.
- **Verified Fix (Robot-Agnostic)**:
  1. **Use `sample_diverse_bin_slots()`** (`r2s2r.policies.code_policy.classical.placement`):
     - Two-pass interior scan trims BOTH front (`-Y`) and back (`+Y`) oblique wall bleed strips and requires `>= 18` true interior points before declaring occupancy;
     - Greedily thins ranked slots by `>= 8 mm` spacing so returned candidates (up to 16) span left, center, and right of the container!
  2. **Use `verify_release_clears_container()`** (`placement.py`) for exact 3D clearance:
     - Checks all 4 parcel bottom corners, both opened finger pads (when pinch `< rim_z + 4 mm`), and gripper palm housing (when palm `< rim_z - 2 mm`) against contract-derived `(outer_length_m, outer_width_m, wall_thickness_m)`.
     - Test per-slot `[full_open_gap, tight_open_gap]` across ALL diverse slots before ever abandoning a reachable container — **never fall back to tabletop `relay` when the container is within arm reach!**
  3. **Use `BinWaitTracker`** (`execution.py`):
     - Require `2` consecutive unobstructed full-4-wall frames shifted `> 28 mm` before entering `wait_bin`;
     - Widen settle tolerance to `12 mm` and enforce hard exit timeouts (`1.0 s` occlusion fallback / `1.8 s` total fallback) to resume with the last valid in-container slot.
- **Regression Gate**:
  - Inject front+back inner-wall bleed via `sim_helpers.inject_oblique_wall_bleed()` in MuJoCo `sim2real` regimes; verify `0` wall collisions, `0` rim straddles (`is_cleanly_inside_container`), and `0` `wait_bin` stalls in `r2s2r code-policy diagnose`.
