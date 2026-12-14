# Card: RealSense D435 Stereo-Occlusion Bleed Tail Stripping

- **Tags**: `perception`, `d435`, `stereo-bleed`, `top-slicing`, `lying-box`
- **Symptom**: A lying `38–42 mm` carton or snack box appears `180–200 mm` long and its centroid shifts `60–90 mm` away from the camera, causing the gripper to pinch empty air behind the box.
- **Root Cause**: Structured-light / active-stereo sensors like RealSense D435 produce a low-Z (`15–26 mm`) depth-bleed shadow behind the far edge of `~40 mm` lying boxes. If top-slicing is skipped for items `<= 42 mm`, the bleed tail merges into the OBB fit.
- **Verified Fix**:
  - **Only skip top-slicing for `height <= 26 mm`**.
  - For every object with `height > 26 mm`, slice the top `min(14 mm, max(8 mm, 0.32 * height))` band before fitting the 2D oriented bounding box (`minAreaRect`) and centroid.
- **Regression Gate**: Include lying `35–45 mm` cartons under simulated D435 depth bleed/noise in `--split dev` and verify centroid error `< 8 mm`.
