# `src/r2s2r/real2sim/capture/`

Calibration capture: tours on the real station and the recordings the calibration solver reads.

- **Module:** ① Build worlds (Real2Sim), layer 4

## Purpose

Moves the arms through calibration tours and records every camera at each capture stop, in the format `r2s2r.real2sim.calibration.recordings` reads.

## Put here

- Tour execution, capture sessions, read-only checks before motion, the live view, simulated cameras for dry runs.

## Do not put here

- Device drivers → `src/r2s2r/hardware/`.
- Calibration solvers → `src/r2s2r/real2sim/calibration/`: they read recordings and never move the robot.

## Rules

- Arms are driven only through `r2s2r.hardware.arm.StreamingArm`; no vendor SDK is imported here.
- A run refuses to move when another program holds the CAN interfaces or the cameras.

## Imports

- May import: `r2s2r.hardware`, `r2s2r.contracts`, `r2s2r.datasets`.
- Must not import: other stage modules (`r2s2r.collect`, `r2s2r.train`, `r2s2r.deploy`), torch.
- Inside `r2s2r.real2sim`: may import `importers`; must not import `calibration`, `assembly` or `qc`.

Measurements for a product reconstruction order are described in the [asset reconstruction guide](../../../../docs/asset_reconstruction.md#measure-the-object).

## Status

V1.0: Other files here: `__init__.py`, `js_motion.py` (calibration tours streamed at 100 Hz to any `StreamingArm`, PiPER in JS mode: smooth time law, safety checks, holds, captures at rest at capture stops; the number of joints comes from the arm and the tour), `capture.py` (calibration capture mode: writes recordings, `session.json` + `captures.jsonl` + `frames/`, in the format `r2s2r.real2sim.calibration.recordings` reads), `sim_cameras.py` (simulated cameras for dry runs: rendered frames written as PNG), `preflight.py` (read-only station checks before motion), `live_view.py` (the live camera view's command on the robot PC's screen).
