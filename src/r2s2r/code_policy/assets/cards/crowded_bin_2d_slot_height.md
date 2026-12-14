# Card: Live 2D Crowded-Bin Occupancy & Height-Aware Slot Placement

- **Tags**: `placement`, `bin-packing`, `crowded-bin`, `occupancy`, `collision`
- **Symptom**: Dropping multiple items (or placing into a container that already has items inside) causes upright items to collide/stack on top of each other, straddle the rim, or get knocked over by the incoming carried item.
- **Root Cause**: Fixed center placement or naive 1D `±34 mm` offsets ignore actual items already inside the bin (especially pre-filled bins) and ignore interior obstacle heights during transit.
- **Verified Fix**:
  1. Always run live 3D interior depth scanning (masking robot links within `75 mm`) across a dense **2D interior grid** (`e.g. 9 x 5`) bounded by item-footprint-aware safe margins (larger wall pad for extra-tall items; narrower lengthwise shift for long flat items).
  2. Score each candidate `(cx, cy)` by:
     - Local footprint height `p90(h)` and high-point fraction (`h > 16 mm`),
     - Standing-obstacle repulsion (`>= 105 mm` distance from points with `h > 22 mm`),
     - Recent-drop memory (auto-cleared if bin shifts `> 25 mm`),
     - Half-bin preference on empty bins when `remaining_items >= 2` (leaves the opposite half open).
  3. **Height-Aware Transit & Release**: route horizontal transit strictly above `max(rim_z, max_interior_z) + clearance`, and adapt release Z to the local measured floor/support height so items settle cleanly without bouncing.
  4. **Real Oblique Camera Wall Bleed & 3D Wall Guard**: use `sample_diverse_bin_slots()` + `verify_release_clears_container()` (`r2s2r.policies.code_policy.classical.placement`) and see `bin_interior_bleed_3d_wall_guard_and_wait_bin.md` for trimming front+back inner-wall bleed, spatial diversity (`>= 8 mm`), and deadlock-proof `wait_bin`.
- **Regression Gate**: Upright-pair spacing (`mean_slot_sep >= 85 mm`) + pre-filled crowded-bin 50-ep stress regime (`>= 94%` episode pass, `100%` bin upright).
