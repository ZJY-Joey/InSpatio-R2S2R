# Sim2Real Coarse-to-Fine RGB-D Perception Playbook

Zero-privilege, zero-token coarse-to-fine RGB-D + CIELAB perception engineering playbook for tabletop manipulation and container packing. Use when building or debugging camera unprojection, tilted tabletop plane fitting, robot-link point masking, hollow container locking, D435 stereo-bleed top-slicing, ultra-flat/glossy item detection, wrist refinement, or empty-table false-grasp prevention.

All perception executes identically in MuJoCo simulation and on real RGB-D hardware (e.g., Intel RealSense D435) using calibrated `depth_m`, `rgb`, `K`, `T_world_optical`, and robot joint encoders — **zero privileged ground truth, zero runtime VLM tokens**.

## 1. Frame Unprojection & Tilted Plane Fitting
1. Unproject valid depth (`z_min < depth < z_max`) together with RGB converted to OpenCV CIELAB (`cv2.COLOR_RGB2LAB`, float32).
2. Crop to workspace ROI (only tighten `roi_x` on real hardware if physical table clamps/rails intrude at image borders).
3. **FK Robot-Body Point Masking** (mandatory!):
   - Compute 3D link & jaw positions from current joint/gripper encoders via a kinematic-only arm model.
   - Mask out points within `robot_mask_radius_m` (`~0.062 m` front scene, `~0.075 m` inside container, `~0.095 m` in-place drop recovery) so arm links never create ghost objects or corrupt container occupancy.
4. **2-Pass IRLS Tilted Table Plane (`z = ax + by + c`)**:
   - Real cameras exhibit `±1–2°` tilt and `±5–15 mm` Z offset. Select points near nominal tabletop (`-30 mm < z < +25 mm`), fit least-squares plane, re-fit on inliers (`|residual| < 4 mm`), and compute `h = z - (ax + by + c)`.

## 2. Hollow Container Detection & 4-Wall Solidity Lock
Containers (baskets/bins) suffer from two classic failure modes: handle cutouts/shadows splitting the rim, and items placed inside drifting the centroid or triggering false "pick the bin" events once the table is empty.
- **3-Pass Detector**:
  1. Cluster foreground (`15 mm < h < 245 mm`), slice at rim Z-band, fit oriented 2D rectangle (`minAreaRect`), verify hollow core (`core_occupancy < 12%`) and nominal `(L, W, H)`.
  2. Rim-band fallback clustering (`55..120 mm`) when a tall item sits near/inside the bin.
  3. Split-wall pairing (`long >= 110 mm, short >= 12 mm` — never set `short >= 25 mm` or thin 22 mm rim walls disappear!).
- **4-Wall Rim Solidity Lock (`bin_rim_present_at_pose`)**:
  - Verify point support along all 4 perimeter walls of `cached_bin` within `±11 mm`.
  - If all 4 walls hold, **lock `cached_bin`** so placed items never drift container pose.
  - If a human slides/rotates the bin, the lock breaks immediately and triggers fresh re-detection.
- **Zero-Bin-Grasp Guard & Retiring-Arm Occlusion Protection**:
  - Reject any candidate item whose center falls within the container's expanded OBB (`margin = +14..18 mm`), OR matches a bin wall fragment (`long > 140 mm, 65 <= h <= 118 mm`), OR is a flying-pixel rim halo (`d_bin < 26 mm, short < 24 mm`), OR is a tall already-placed item leaning near the rim (`h > 115 mm, d_bin < 34 mm, z_low > z_table + 65 mm`).
  - Use **`EmptyTableGuard`** (`r2s2r.policies.code_policy.classical.execution`): never increment `empty_views` while retiring/moving arm(s) occlude the overhead camera — terminate cleanly ONLY after two unobstructed empty-table frames!
- **Oblique Camera Front & Back Inner-Wall Bleed**:
  - Real oblique RGB-D cameras cast sparse flying-pixel depth bleed inside BOTH the near (`-Y`) and far (`+Y`) container walls even when empty; use `sample_diverse_bin_slots()` (`r2s2r.policies.code_policy.classical.placement`) to trim both wall strips and thin candidates across the whole cavity.

## 3. Dual-Channel Item Segmentation
### Primary Depth Channel (`height >= 24 mm`)
- **D435 Stereo-Bleed Top-Slicing (Critical)**:
  - Lying `38–42 mm` cartons/boxes cast `60–90 mm` low-Z (`15–26 mm`) stereo occlusion bleed tails behind them on real D435 cameras.
  - **Only skip top-slicing when `height <= 26 mm`**. For every item with `height > 26 mm`, slice the top `min(14 mm, max(8 mm, 0.32 * height))` before fitting the oriented 2D rectangle (OBB).

### Secondary RGB CIELAB + Depth Flat/Glossy Channel (`10 mm <= height <= 45 mm`)
- Compute bare tabletop median Lab color `t_lab` from table inliers outside the container.
- Per-pixel contrast: `rgb_contrast = (hypot(da, db) > 15.0) | (sqrt(0.45*dL^2 + da^2 + db^2) > 30.0)`.
- Mask: `((h > 0.010) & (h < 0.045)) | ((h > 0.005) & (h < 0.045) & rgb_contrast)` + morphological closing (`5x5`) and opening (`2x2`) to bridge specular depth holes.
- **Cluster verification**: require `mean(rgb_contrast) >= 0.25` to accept flat/glossy candy bars & sausages while **100% rejecting bare-wood stereo ripple**.

## 4. Close-Range Wrist RGB-D Refinement & In-Place Recovery
- Hover wrist camera directly over coarse front XY (`min_depth_m = 0.105 m` to ignore fingertips).
- Fuse local RGB CIELAB + Depth for flat items (`<= 45 mm`); pick connected component closest to coarse XY.
- Reject partial/cropped wrist views (`short < 0.65 * coarse_short` or `long < 0.60 * coarse_long` or `shift > 35 mm`).
- On mid-air drop, run in-place wrist scan (`min_depth_m = 0.150 m`, `max_height_m = min(0.245, prev_h + 0.035)`) with `+90°` retry yaw.

## Reusable Implementation & Cards
- Reference code: `src/r2s2r/policies/code_policy/classical/perception.py`, `placement.py` (`sample_diverse_bin_slots`), `execution.py` (`EmptyTableGuard`)
- Experience cards: `src/r2s2r/code_policy/assets/cards/flat_glossy_rgb_depth.md`, `src/r2s2r/code_policy/assets/cards/d435_top_slice_bleed.md`, `src/r2s2r/code_policy/assets/cards/empty_table_bin_grasp_lock.md`, `src/r2s2r/code_policy/assets/cards/bin_interior_bleed_3d_wall_guard_and_wait_bin.md`, `src/r2s2r/code_policy/assets/cards/multi_item_retiring_occlusion_and_j5_tilt.md`.
