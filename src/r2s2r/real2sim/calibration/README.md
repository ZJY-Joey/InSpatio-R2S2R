# `src/r2s2r/real2sim/calibration/`

Station calibration: cameras, hand-eye, joint offsets, latency and gains.

- **Module:** ① Build worlds (Real2Sim), layer 4

## Purpose

Turns calibration recordings from a station into the robot package and the world package's station layer. Projection QC and real-robot deployment both depend on it.

## Put here

- Camera intrinsics.
- Camera extrinsics for external and wrist cameras; hand-eye calibration.
- Joint zero offsets.
- System identification of latency and gains from open-loop replays.
- Calibration reports: residuals and held-out errors.

## Do not put here

- Moving the robot or capturing images → the calibration capture of `src/r2s2r/real2sim/capture/`, which drives the arms through `src/r2s2r/hardware/` and records what this package reads.
- Procedures written for people → `stations/<station>/`.
- Calibration results → the robot package in `stations/<station>/` or `manifests/`, and the station layer of the world package.

## Rules

- Report residuals and held-out errors with every result.
- Calibrate from measurements only; never adjust calibration to raise a policy's success rate.
- Each transform has one owner: robot body in the robot package; robot base and external cameras in the station layer.

## Imports

- May import: Layers 1–3: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators`, `r2s2r.policies`.
- Must not import: `r2s2r.deploy` (read recordings instead) or other layer-4 modules.
- Inside `r2s2r.real2sim`: may import `importers`; must not import `capture`, `assembly` or `qc`.

## Status

[UR snapshot registration](ur_snapshot.py) compares factory FK, RTDE and nominal URDF poses for a static single arm. See the [input and output conventions](../README.md#single-arm-ur-snapshot).

V1.0: required; cameras and hand-eye first. Other files here: `__init__.py`, `tour.py` (wrist-camera calibration tours of the PiPER station, checked for clearance; the arm's joints, their number and limits read from the URDF; every view a capture stop, a seeded share of them holdout; with several boards the views are shared among those each arm can view; writes `r2s2r.piper_tour/v0`), `recordings.py` (defines and reads the calibration recording format `r2s2r.piper_calibration_capture/v0`: `session.json`, `captures.jsonl`, `frames/`, however captured; factory intrinsics passed through), `charuco.py` (one board or a set of boards told apart by their marker ids; ChArUco corners per view and board, with marker refinement, OpenCV imported lazily; writes `r2s2r.piper_charuco_observations/v1`), `extrinsics.py` (front camera, arm bases and hand-eyes from the fit captures only; with several boards the front camera places them on the table and the arms are fitted to that layout; the rigid model is the default; static offsets of J2..J(n-1) chosen by cross-validation are a diagnostic, never written back to the URDF or the joint zeros; writes `r2s2r.piper_station_calibration/v0`), `validate.py` (reprojection by split, wrist chain accuracy in millimetres, each board kept out of the arms' fits, physical checks, noise floor, holdout overlays, offline URDF distal self-check overlay, and three-tier `PASS`/`WARN`/`FAIL` verdict), `placement.py` (where the boards lie, from front-camera frames: their centres in the station frame for planning, frame-edge margin / clipping checks, and whether they lie flat on the table), `sheets.py` (the boards as sheets to print, one upright A4 page each with a millimetre scale along every side of the pattern, as a vector PDF that asks to be printed at actual size or as PNG images, and the board file of prints measured with a ruler, each side at its own scale), `synthetic.py` (a synthetic station with a known calibration that renders what each camera sees of the boards, for dry runs and tests).

The offline `piper urdf-audit` command checks the vendor mesh references and the joint order in every input recording before solving.
