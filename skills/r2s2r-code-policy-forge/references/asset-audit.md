# Sim2Real Asset Fidelity & Simulation Calibration Playbook

Asset conversion, STL outward-normal auditing, hollow-container collision synthesis, rest-pose parity, camera optical-frame alignment, and Sim2Real sensor perturbation calibration for MuJoCo simulation fidelity. Use before building or debugging any MuJoCo Sim2Real task environment.

Most Sim2Real failures originate in silent simulation fidelity mismatches before a single controller line is written. Run this checklist before accepting any MuJoCo scene.

## 1. Visual STL Outward-Normal & Winding Audit (CRITICAL)
USD/Isaac/Blender assets often set `doubleSided = True` or contain thin double-walled wrapper shells (`0.2 mm` thick). MuJoCo uses single-sided OpenGL backface culling, causing inverted triangles to vanish from simulated RGB-D cameras!
- **Export checks**:
  1. Combine transform handedness and USD orientation: `flip = (det(M[:3,:3]) < 0) ^ (orientation == "leftHanded")`.
  2. Check per-submesh signed volume; flip winding `[0, 2, 1]` if `signed_vol < -1e-9`.
  3. During voxel simplification for solid objects (`prefer_outward_dedup=True`, disabled for hollow containers), sort triangles descending by `dot(tri_center - mesh_center, cross(e1, e2))` **before** deduplicating so the outward shell always wins over the inward shell.
- **Mandatory CLI Gate**:
  ```bash
  r2s2r code-policy audit-assets <task_dir>
  ```
  Every solid visual STL must report `signed_vol_cm3 > 0`, `outward_frac >= 0.75`, and `top_up_frac >= 0.50`.

## 2. Hollow Container Collision & Solver Stability
- Never wrap an open bin/box in a single convex hull (items bounce off an invisible lid).
- Synthesize collision from **5 explicit box/slab geoms** (1 floor + 4 walls matching `length, width, height, wall_thickness, floor_thickness, taper`) sharing bottom-center local origin `z = 0` with the visual mesh.
- Use MuJoCo `implicitfast` integrator, `elliptic` friction cone, realistic mass/inertia, and contact `solref`/`solimp` so placed objects settle smoothly without launching or tipping the container.

## 3. 1:1 Folded Rest-Pose & End-Effector Parity
- Match `robot.park_rest_q_deg` 1:1 between MuJoCo reset state and real hardware boot/park pose. Never initialize simulation arms hovering over the table (causes fake shadows/occlusion and masks real startup behavior).
- Measure and declare `jaw_tip_offset_from_flange_m` precisely, and expose a runtime scalar `jaw_z_delta_m` (`default 0.0`) to absorb millimeter-level pad wear on real fingers without modifying policy code.

## 4. Camera Optical Frame & D435 Perturbation Calibration
- Keep calibration files strictly in OpenCV optical frame (`+X right, +Y down, +Z forward`) and convert deterministically to MuJoCo camera frame (`-Z forward, +Y up`) by post-multiplying `diag(1, -1, -1)`.
- Calibrate `sim2real` perturbation tiers in the task backend:
  - Depth Gaussian noise (`1–3 mm` distance-scaled) + random missing-depth dropout (`1–5%`),
  - Stereo occlusion bleed / specular dropout on glossy surfaces,
  - Camera extrinsics jitter (`±3–5 mm`, `±0.5–1.0°`),
  - Tabletop Z drift (`±5–8 mm`), friction (`±20%`), mass (`±15%`), and RGB white-balance/exposure jitter.

## Optional visual checks

Use a local model viewer to inspect geometry, contacts and rendered camera frames. Run `r2s2r code-policy audit-assets <task_dir>` after editing the assets and keep the results with the task.
