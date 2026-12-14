# Card: Ultra-Flat & Glossy Object Detection via Dual-Channel RGB CIELAB + Depth

- **Tags**: `perception`, `rgbd`, `cielab`, `flat-objects`, `glossy`, `d435`
- **Symptom**: Flat objects (`15–25 mm` tall, e.g. snack bars, sausages, pouches) are missed by standard depth thresholds (`h > 22 mm`), while lowering the pure-depth threshold to `h > 8 mm` causes false positives on bare wooden table stereo ripple (`6–10 mm`).
- **Root Cause**: Stereo RGB-D depth noise on matte/wood surfaces overlaps the height band of thin objects, and specular wraps cause internal depth holes.
- **Verified Fix**:
  1. Keep a primary depth channel for standard items (`height >= 24 mm`).
  2. Add a secondary **RGB CIELAB + Depth** flat channel (`10 mm <= h <= 45 mm`):
     - Compute bare-tabletop median Lab `t_lab` from plane inliers (`|h| < 8 mm`) outside the container.
     - Define `rgb_contrast = (hypot(da, db) > 15.0) | (sqrt(0.45*dL^2 + da^2 + db^2) > 30.0)`.
     - Build mask `((h > 0.010) & (h < 0.045)) | ((h > 0.005) & (h < 0.045) & rgb_contrast)`.
     - Apply `MORPH_CLOSE (5x5)` + `MORPH_OPEN (2x2)` to bridge specular depth holes.
     - Require **cluster-level `mean(rgb_contrast) >= 0.25`** (accepts 100% of flat colored/glossy items while 100% rejecting bare-wood stereo ripple).
  3. Refine XY/yaw from close-range wrist RGB-D directly above the target with the same local Lab+Depth fusion.
- **Regression Gate**: Dedicated ultra-flat/glossy stress regime (`>= 92%` pass rate) plus empty-table false-positive check (`0` detections on bare table).
