# Card: Inverted Visual STL Normals & Backface Culling

- **Tags**: `assets`, `usd`, `stl`, `mujoco`, `depth-camera`, `backface-culling`
- **Symptom**: A solid object (especially thin candy bars, glossy casings, or USD-exported meshes) looks hollow, half-height (`13 mm` instead of `22 mm`), or splits into two disconnected end stubs in MuJoCo RGB-D renders.
- **Root Cause**:
  1. USD/Isaac/Blender scans frequently set `doubleSided = True`, leaving single-shell triangles wound inward (`signed_volume < 0`). MuJoCo uses single-sided OpenGL backface culling, hiding the top surface completely.
  2. Thin double-walled wrappers (`0.2 mm` wall spacing) collapse during voxel simplification; naive vertex-index deduplication keeps whichever triangle appears first — often the inward-facing inner shell!
- **Verified Fix**:
  1. Compute `flip = (det(M[:3,:3]) < 0.0) ^ (usd_orientation == "leftHanded")` on import.
  2. Flip triangle winding `[0, 2, 1]` whenever per-submesh signed volume `< -1e-9`.
  3. Before deduplicating simplified solid meshes (`prefer_outward_dedup=True`, OFF for hollow containers), sort triangles descending by `dot(tri_center - mesh_center, cross(e1, e2))` so outward faces always survive.
- **Regression Gate**: Run `r2s2r code-policy audit-assets <task_dir>` — every solid visual STL must satisfy `signed_vol_cm3 > 0`, `outward_frac >= 0.75`, and `top_up_frac >= 0.50`.
