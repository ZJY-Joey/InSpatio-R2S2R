---
name: r2s2r-station-calibration
description: Calibrate a dual-arm station with one static front camera and two wrist cameras (reference station AgileX PiPER + Intel RealSense D435) with `r2s2r piper`. Covers printing and placing one or several ChArUco boards, read-only station and board checks, collision-checked tour planning, real or simulated capture, the calibration recording format, the offline extrinsics solve, and holdout and cross-board acceptance. Use when calibrating or re-calibrating such a station, preparing or checking a recording captured by other means (teach mode, teleoperation, another controller), adapting the capture runtime to another arm, or reviewing a calibration report.
---

# Station calibration (r2s2r piper)

Finds where the station's cameras and arms are, from images of one or several ChArUco boards lying flat on the table: the front camera's pose, each arm base's pose and each wrist camera's mount (hand-eye). Camera intrinsics and the robot description are inputs that are never changed.

Read [the directory conventions](../r2s2r-directory-conventions/SKILL.md) before changing code. The code lives in `src/r2s2r/hardware/` (the arm and camera drivers: `piper/direct/` over CAN and USB, `piper/ros2/client.py` through the station's ROS 2 node), `src/r2s2r/real2sim/capture/` (moving the robot, capturing), `src/r2s2r/real2sim/calibration/` (planning, solving, checking; it never moves the robot) and `src/r2s2r/cli/piper.py` (the commands). Every command prints one JSON report on stdout.

## Hard rules

1. **Factory intrinsics only.** K and D come from the cameras (the D435 reports its factory calibration) and are written into the recording and passed through unchanged. Do not write an intrinsics capture tool or fit intrinsics jointly. The solver requires D = 0, which holds for the D435 colour stream at 640x480, and refuses otherwise.
2. **The vendor robot description (URDF) file is never edited.** A station description derived from it to match the physical arm (for example a flange spacer between link6 and the gripper, or the finger origins of a collection's model) is a separate file with its derivation written down next to it. The solver records the sha256 of the description it used, with `modified: false` (it changes nothing); every result is a separate file next to it, and holds for that description only.
3. **On a real robot, any anomaly means "hold in place".** Software never sends an emergency stop, a reset, an enable or a disable; the driver interface has no such calls. Those stay with the operator.
4. **Before any live motion:** the read-only `check` passes (no other program on the CAN interfaces or cameras, such as a ROS bridge; no simulator job on the GPU; transmit queues of at least 32 frames); state the motion range and the risks; a person stands at the emergency stop; a person explicitly approves this run. Approval of one run does not carry over to the next.
   - Simulator jobs on the station PC make `run --live` refuse to start. `--allow-light-sim-jobs` is the operator's explicit choice to share the PC with light ones: they become warnings in the run log while the GPU is below 50 % and the 1-minute load below 80 % of the CPUs; a busier host is still refused. Never add the flag on your own.
   - With `--backend ros2` (step 5) the station's ROS 2 node is the program on the CAN interfaces and the cameras, and `check` does not apply. `home` and `run` move only if the node reports both followers ready (fresh feedback, CAN control, no fault code, motors enabled) and follows nothing else: no FOLLOW from the leader arms, no policy run. Of the host checks only the simulator jobs remain. The rest of this rule stands.
5. **No capture without the boards.** `run --capture-dir` checks the front camera's frames before any motion and refuses unless it sees every board the plan aims at; run `board` before planning as well.
6. **Stage live runs:** probe, then a staged run (`--moves 2`), then the full tour, at 10 % speed. Any low-level mode not yet run on the hardware gets a minimal probe of a couple of minutes under supervision before code is written for it.
7. **Holdout captures are for evaluation only.** They never enter a fit or the choice of a model; `--compare-offsets` chooses by cross-validation on the fit captures alone.
8. **The rigid model (`calibration.json`) is the default.** The offset model (`calibration_candidate.json`) is a diagnostic: at most an external visual correction kept next to the calibration. Never write its offsets into the URDF or into the arm's joint zeros.
9. **Calibrate from measurements only.** Never adjust a calibration to make a policy succeed; recapture instead.
10. **Recordings, logs and images stay out of git** (large binaries go to Hugging Face / ModelScope with a `manifests/` entry). The station bindings file (CAN interfaces, camera serial numbers) is local and never committed.

## Workflow

### 0. Install

```sh
python -m pip install -e ".[piper,capture]"     # python-can, piper-sdk, pyrealsense2 (Linux); numpy, OpenCV >= 4.14
# The arm SDK, pyAgxArm, is installed from its own repository (see third_party.yaml).
```

The offline steps (plan, rehearsal, observe, solve) need only numpy and OpenCV. `observe` and `solve` need OpenCV 4.14 or later: with OpenCV 4.10 the corner-accuracy tests in `tests/unit/real2sim/calibration/` (`test_charuco.py`, `test_synthetic.py`) fail.

Capture through the station's ROS 2 node (`--backend ros2`, step 5) runs in the station's ROS 2 environment instead: Jazzy sourced, `stations/piper_dual/.venv-ros2` (`stations/piper_dual/setup_ros2_env.sh`). The `runtime` extra pins OpenCV 4.14 as well; older station environments that still carry OpenCV 4.10 only write the frames and check that the boards are in view, and their recordings must be observed and solved in the OpenCV 4.14+ calibration environment above. Never install the `capture` extra into the ROS 2 environment: `opencv-python` and `opencv-python-headless` overwrite each other's `cv2`.

Station bindings, a local JSON file:

```json
{
  "arms": {"left": {"usb_serial": "<serial of its CAN adapter>"},
           "right": {"usb_serial": "<serial of its CAN adapter>"}},
  "cameras": {"front": "<serial>", "left": "<serial>", "right": "<serial>"}
}
```

Bind each arm by the USB serial of its CAN adapter (`/sys/class/net/<interface>/device/../serial`), not by an interface name. Names such as `can0` follow the order in which the adapters were attached and change when the PC restarts: on the reference station the names that had been the two follower arms were the two leader arms after a restart. `"channel": "can3"` still works and keeps that name whatever is behind it; with both keys, a renamed interface is refused. Every `check` and run records which interface and adapter each arm had (`can_adapters`).

### 1. Read-only station check (and optional supervised homing)

```sh
r2s2r piper check --bindings bindings.json --out check.json
```

Moves nothing. Go on only if `preflight_ok` is true, `problems` is empty, both arms report `"ready"` and `cameras` is true. A not-ready arm (firmware unknown, a drive not enabled or faulty) is for a person to fix; do not try to fix it from software.

`check` also compares each arm's measured pose against the home pose in `--station` (`stations/piper_dual/station.json` by default) and reports `start_offset_deg` and `needs_home`. If an arm sits beyond the tour start tolerance (3 deg) but within 15 deg of home, you can align it back to home under supervision before capturing:

```sh
r2s2r piper home --from-check check.json --out runs/home-dry/                       # dry run
r2s2r piper home --live --bindings bindings.json --arms left --out runs/home-left/  # live (requires approval)
```

`home` refuses any arm more than `--max-offset-deg` (default 15 deg) from home — move a far-away arm by hand first.

### 2. Print the boards, place them and check them

```sh
r2s2r piper print-boards --images sheets/ --out boards.pdf   # one upright A4 sheet per board
# print the sheets; measure both scales of every sheet end to end with a ruler, in mm; then:
r2s2r piper printed-boards --measured A=251.5x179.6 B=251.4x179.6 C=251.5x179.7 D=251.6x179.6 \
  --out printed_boards.json
```

The default board file, `stations/piper_dual/charuco_boards_a4_7x5_36mm.json`, is a set of four boards A-D: 7x5 squares of 36 mm, 26 mm markers, each board with marker ids of its own from DICT_4X4_100, so they can lie on the table together. `stations/piper_dual/charuco_a4_7x5_36mm.json` is board A alone (the same markers). Every command takes either file with `--board`; only the boards actually on the table are used.

- **The size of a print must be known; it need not be exact.** At actual size (100 %) the pattern is 252.0 mm long and 180.0 mm wide, a square 36.0 mm. Many print paths scale a page to the printable area by a few percent, some by different amounts along the page and across it, and offer no way to turn that off. That is fine: print the sheets on matte A4 paper with whatever puts the whole sheet on the page, never cropped.
- **Print the PDF where you can.** It is vector drawing, exact at any printer resolution, and it asks for no scaling (`/PrintScaling /None`): viewers that heed that print it at actual size by default. Choose "actual size" or 100 % where a print dialog offers it, and A4 as the paper; tell a print shop the same. The PNG files (`sheets/board_<name>.png`, A4 at 600 dpi) are the same sheets for places that take only images.
- **Every sheet carries its own rulers.** Along each side of the pattern runs a scale with a tick every millimetre, from one edge of the pattern to the other: 0 to 252 down the page, 0 to 180 across it. Lay a ruler on a scale, zero on zero, and read the ruler at the scale's last tick; the ticks in between show at a glance where a print drifts. The two scales of a direction should read the same.
- **Record what the ruler reads.** Give `printed-boards` the long and the short reading of every sheet, to half a millimetre: 0.5 mm in 252 is 0.2 %, or 1 mm at half a metre. It writes the board file with the squares as printed, along each side separately, so a print stretched one way is used as it is; give that file to `board`, `run` and `observe` with `--board`. With the long reading alone (`A=251.5`) both sides get its scale. The file describes the prints of one station: keep it with the bindings, out of git.
- **A quite wrong size shows.** With an earlier calibration, the board check reports a board whose size is off by about 3 % or more as not lying on the table: it seems to float above it or sink into it. Smaller errors it cannot tell (see the hardware notes), so measure the prints.
- **One board is enough.** More boards, spread over the table, make the result better and easier to check: the arms see more of their workspace, and each board in turn, kept out of the arms' fits, tests them on a part of the table they were not fitted to.
- **Every board lies flat on the same table**, taped down along its edges, and is not moved during a recording. The solver relies on the boards being coplanar. Headings and positions are free and need not be measured; the patterns must not overlap.
- **The front camera must see every board whole**, and at least one board must be in reach of each arm's wrist camera (`plan` says which).
- **One copy of each board.** Two prints of the same board in view, such as an older print of board A next to a new one, make that board unreadable: it is not found at all.
- **Glare hides markers.** Avoid glossy paper and lamination, and look at the frames the board check keeps.

```sh
r2s2r piper board --bindings bindings.json --out board-check/                      # first calibration (no prior file)
r2s2r piper board --bindings bindings.json --calibration <earlier.json> --out board-check/
r2s2r piper board --image front.png --intrinsics <recording>/session.json --out board-check/  # offline
```

Moves nothing. The report lists the boards `detected` and, for each, its `corners` (6 or more needed, 24 is the whole board), `frame_margin_px` (distance from the outer pattern edges to the image border; negative means clipped), `in_frame` / `whole_in_frame`, its centre in the station frame and its `plan_look_at`. Top-level `clipped` lists any board whose outer pattern extends outside the front-camera frame; `plan --board-check` refuses clipped boards so they are repositioned before capture. With `--calibration` (an earlier calibration of this station, cameras unmoved) the positions are exact and `on_table` checks that each board lies flat (within 3 deg and 2 cm; a coarse check). Without `--calibration`, the front camera's nominal mount in `station.json` gives rough positions and `on_table` is `null`.

### 3. Plan the tours

Make sure `--urdf` matches the physical robot variant mounted on this station (arm revision, flange/adapter plate, gripper fingers and wrist-camera bracket). A mismatched URDF still fits the ChArUco boards cleanly in `solve`, so `solve` checks the fitted hand-eye against the URDF mount and projects the URDF's distal links onto a captured wrist frame as an offline sanity check.

```sh
r2s2r piper plan --urdf <robot description matching the physical arm (rule 2)> --board-check board-check/board.json \
  --views 24 --holdout 6 --out plan.json
```

Reads files only. Each arm gets a tour from home through a lift pose to its views and back. Every straight joint-space move is checked against the table, the front-camera pillar, the other arm (parked at home) and the arm itself, with coarse, conservative spheres. Every view is a capture stop with an id (`L-V01`, ...); `--holdout` views per arm (default: a quarter) are drawn with a seeded generator of their own and marked `holdout` before anything is measured. The arm's joints, their number and their limits come from the URDF and are written into the plan. `--look-at x y z` replaces `--board-check`.

- The views, and the holdout views, are shared out evenly among the boards the check found: `--views 24` with four boards is six views of each board per arm. With one board, 12 views are a reasonable minimum.
- An arm takes views only of the boards its wrist camera can view. The report gives `views_by_target` and `out_of_view` per arm; a board out of one arm's view is left to the other arm. Move a board if neither arm, or the wrong one, can view it.
- The camera looks down at its board from at least 35 deg above the table, so the board is seen at 55 deg from its normal or less: seen more obliquely, corners are found poorly.

### 4. Rehearse offline

```sh
r2s2r piper run --plan plan.json --capture-dir rehearsal/ --urdf <URDF> [--from-check check.json] --out dry/
r2s2r piper observe --recordings rehearsal/ --out rehearsal-observations.json
r2s2r piper solve --observations rehearsal-observations.json --urdf <URDF> --out rehearsal-solved/
```

Without `--live`, `run` drives simulated arms on a simulated clock, so the whole tour runs in seconds (pass `--from-check check.json` to start the simulated arms from the real poses recorded by `check` and verify start-pose tolerance before touching hardware). Its cameras see synthetic boards placed where the plan aims, with a known calibration. Expect every capture to be taken, and a holdout RMS well below 1 px for every camera. A failure here is a planning or software problem, never something to try on the robot.

### 5. Capture on the station (live; each step needs approval, rule 4)

```sh
r2s2r piper run --plan plan.json --live --bindings bindings.json --arms left --probe --out runs/probe-left
r2s2r piper run --plan plan.json --live --bindings bindings.json --arms left --moves 2 --out runs/staged-left
r2s2r piper run --plan plan.json --live --bindings bindings.json --capture-dir recordings/session-1 \
  --stop-file STOP --view --out runs/capture-1
# Optional after prior verification on this station: combine a J1 probe and full tour in one session
r2s2r piper run --plan plan.json --live --bindings bindings.json --continuous --capture-dir recordings/session-1 \
  --stop-file STOP --view --out runs/capture-1
```

- `--probe` moves J1 by plus and minus 5 deg at the start pose only. `--moves N` runs the first N moves and then retraces them. `--continuous` prepends the ±5 deg J1 probe onto the planned tour inside one supervised session.
- The arms are driven one after the other; the parked arm is watched, and if it moves the run stops.
- The cameras warm up before anything uses them: the camera process drops every frame until the streams have run 1 s and each camera has delivered 30 frames, so auto exposure has settled after a cold start. The run log records the warm-up (`camera_warmup`).
- Each capture stop gives the arm up to 3 s after it arrives to come to rest, however long the arrival took. It then takes `--frames` frames per camera (default 6) while the control loop keeps checking, and records the capture only if the arm stayed still; if it moved, the capture is taken again once it rests, five times in all, and any discarded stop images are moved out of `frames/` into `frames_discarded/` so `frames/` holds only committed captures. Skipped and retried captures are listed in the report.
- `touch STOP` makes the arm hold and the run end. `--view` shows the three cameras on the station PC's screen.
- A stopped run holds the arm on its route. `r2s2r piper run --plan plan.json --live --bindings bindings.json --retreat runs/capture-1 --out runs/retreat-1` drives it back along its moves to the start, again with approval.
- Each run directory holds `session.json` (summary, reason, held pose), `ticks.jsonl`, `legs.jsonl`, `events.jsonl` and the independent CAN log (`can_frames.bin`, `can_log.json`).

#### Through the station's ROS 2 node

On a station that runs the PiPER ROS 2 stack (`stations/piper_dual/start_station_ros2.sh`), give `home` and `run` `--backend ros2` instead of `--bindings`. The node keeps the CAN buses and the cameras: the arms follow the targets it accepts under POLICY CONTROL, and the frames come from its camera publisher. Run the commands in the station's ROS 2 environment (step 0) with the station's ROS settings; the start script exports these:

```sh
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=169 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
r2s2r piper run --plan plan.json --live --backend ros2 --arms left --probe --out runs/probe-left
r2s2r piper run --plan plan.json --live --backend ros2 --arms left --moves 2 --out runs/staged-left
r2s2r piper run --plan plan.json --live --backend ros2 --capture-dir recordings/session-1 \
  --stop-file STOP --out runs/capture-1
```

- The commands connect the node if it is not connected yet (telemetry only). Taking control prepares it and switches POLICY CONTROL on for both followers; the end of the run switches it off, and the node then holds both followers where they are. A node that already follows something else is left alone and the run refuses. Leave the console's Device and policy controls alone during a run. `--ros-namespace` and `--camera-prefix` name a node and a publisher that do not use `/inspatio/piper`.
- The node bounds every target: it ramps at `command_joint_speed_rad_s` (0.3 rad/s, about 17 deg/s, by default), clips to its joint travel less 1 deg, holds a side whose targets pause for `leader_pause_s` and faults on a tracking error above 10 deg. A clipped target stops the run. Above about `--speed 19` the ramp falls behind the tour and the run stops at its 3 deg lag bound: raise `command_joint_speed_rad_s` in `four_arm.local.yaml` first (at most 1.5).
- Holds are targets that the node ramps to; the hold speed has no effect.
- Each arm warms up before it moves: it holds its entry pose until the link has run steadily for `warmup_s` (1 s), within `warmup_timeout_s` (5 s) or the run stops. A fresh client process has stalled once, early, for about 0.33 s (a ROS 2 publish that stops the whole process, 0.35 to 0.5 s after the first target; three runs in a dozen on 2026-12-05); while warming up such a stall, stale feedback or a late target restarts the steady time instead of stopping the run. Every other check applies as always. The run's `warm_ups` record each warm-up and its hiccups.
- The node's hold leaves an arm up to about 1 deg off home (the reference station's right J5 rests 0.8 to 1.1 deg off; `home` trims to 0.6 to 0.8 deg at best). When the start check refuses an arm for that, give `run` `--start-tolerance-deg 1.5` (at most 2.0) rather than re-homing in a loop.
- No `--view` (watch the camera topics), and no CAN log of the run's own: the node owns the buses.
- Intrinsics come from each camera's `CameraInfo`. The station's publisher leaves out the distortion of a stream whose model is not Brown-Conrady, as for the D435 colour stream; the recording then holds D = 0 and lists the camera in `distortion_assumed_zero`. Check once per camera that its coefficients are zero: the publisher's `camera-summary.json` lists each stream's model and coefficients. On the reference station they are.

### 6. Or bring your own recording

A capture made with another controller, in teach mode or by teleoperation can be used as is if it follows the recording format below. Check it with `observe`.

### 7. Observe and solve (offline)

```sh
r2s2r piper observe --recordings recordings/session-1 [recordings/session-2 ...] --out observations.json
r2s2r piper solve --observations observations.json --urdf <URDF> --out solved/ [--compare-offsets]
```

- `observe` finds the ChArUco corners of every board in the frames of the front camera and of the moving arm's wrist camera, for every capture: the per-corner median over the frames, kept when at least half of the frames saw it.
  - A board counts in a view with 6 corners or more, unless the camera sees it at more than 65 deg from its normal; those are listed under `oblique`. Views left without a board are listed under `skipped`, for example when an arm hides the boards from the front camera.
  - Markers the first pass could not read, small in the image or washed out by glare, are looked for again where the board's layout puts them (OpenCV's marker refinement).
  - It writes `r2s2r.piper_charuco_observations/v1`: per view, `corners.<board>` with `ids`, `pixels` and `jitter_px`. Files of the one-board `v0` layout are still read by `solve`.
- `solve` fits the `skeleton` and `fit` captures only, with a closed-form start and robust (Huber) Levenberg-Marquardt. The front camera and each arm share no unknowns and are fitted separately.
- With several boards, the static front camera alone places them: all lie in one plane, so each further board has two coordinates and a heading. The arms are then fitted to that fixed layout, so their errors cannot move the boards. A board the front camera never saw in a fitted capture is not used.
- `solve` writes `calibration.json` (rigid, the default), `report.json`, `report.md`, holdout overlays, and (when the URDF's distal collision meshes are resolvable) `overlays/rigid/urdf_self_check_<arm>.png` projecting the URDF's distal links onto one captured wrist frame per arm.
- `solve` reports a three-tier `status` (`PASS` / `WARN` / `FAIL`) together with `out_of_review_limits`, `warnings`, `recommendations` and `urdf_self_check`:
  - `FAIL`: hard integrity breach (a board moved during capture, a camera sits below the table, or an arm has no holdout accuracy metric).
  - `WARN`: holdout/physical check outside review limits, fitted hand-eye differs substantially from the URDF camera mount (`hand_eye_vs_vendor_mount`), or static joint offsets cut holdout RMS by ≥ 30% (hinting at encoder zero drift or URDF mismatch).
  - `PASS`: all physical and accuracy checks sit within review limits.
- With `--compare-offsets`, `solve` also chooses per arm, by 5-fold cross-validation on the fit captures, the smallest of the nested models rigid, J2, J2-J3 and J2..J(n-1) that comes within 2 % of the best. If any offset is chosen, it writes `calibration_candidate.json` as a diagnostic.

Outputs in `calibration.json`:
- `cameras.front.T_world_camera`, `cameras.<arm>.T_link6_camera` (the wrist link's name) and `arms.<arm>.T_world_base`.
- `boards.<name>`: each board's pose (`T_world_board`, mapping OpenCV board coordinates — origin at the top-left inner-grid corner, x right, y down, z into the table — into the z-up table world frame), centre and heading on the table.
- `derived`: front-to-base poses, the base-to-base pose and the table plane in each frame.
- The intrinsics as recorded, and the inputs with their sha256.
- Conventions: the world is a board's table frame (origin at the board's origin corner, z up), that of the first board of the board file the front camera saw; `T_a_b` maps frame b to frame a; camera frames are optical (x right, y down, z forward).

#### Export for a collection checkout (offline)

```sh
r2s2r piper export-collect --calibration solved/calibration.json --urdf <URDF> \
  --collect-root <collection checkout> --out export/
```

- Writes the checkout's robot files for the arms, at the checkout's relative paths under `export/`: `kinematics/{left,right}.urdf` (its links and joints, the description's kinematics), `kinematics/robot.json`, `calibration/camera_rig.json` (its schema and camera order), `calibration/tool_frames.json` (its own, refused when the description disagrees) and `assets/asset_manifest.json` with the new digests; `export_report.json` says what came from where.
- The robot frame is the checkout's: the table plane at its scene's `table_top_z_m`, the right base's position and heading in that plane as the checkout has them; everything else from the calibration.
- Rigid `calibration.json` only, solved with exactly `--urdf`, and that description must have the checkout's links (`flange_link` included). The checkout's robot USD is not written: its simulation still places the arms and cameras where the checkout had them.

### 8. Acceptance

Read the **Verdict** section at the top of `solved/report.md`, the holdout overlays `solved/overlays/rigid/holdout_<camera>.png` (green circles are measured corners, red dots are reprojections, yellow lines are errors drawn 10× longer) and the wrist URDF self-check overlays `solved/overlays/rigid/urdf_self_check_<arm>.png` (magenta contours of the URDF's distal links at open limits over a real wrist capture — verify visually that the real fingers/flange match the URDF).

1. **Holdout vs fit.** Per camera, the holdout RMS should be close to the fit RMS. Much higher means overfitting or a capture problem.
2. **Holdout vs noise floor.** Compare with the frame-to-frame corner jitter and, if `repeat` captures were recorded, the scatter of repeated arrivals. Errors near the floor are as good as these measurements allow.
3. **Millimetres.** "Wrist chain accuracy" is how far the arm's chain puts the part of a board a view shows from where the wrist camera itself sees it: the number that matters for reaching.
4. **Each board kept out** (several boards). The front camera still places the board, but the arms were fitted without it. Errors on it far above the holdout errors mean the arms' fit does not carry over to that part of the table.
5. **Shape of the errors.** Errors that shift a whole view coherently and repeat at the same pose are systematic: kinematics, or the arm's deflection under load. Random scatter is noise.
6. **Physical checks.** Compare base separation, height difference, tilt and relative yaw against `stations/piper_dual/station.json`. `board_shift_px_<board>` above its limit means that board moved between captures: recapture. The review limits are the tool's own choice, not specifications.
7. **Decide, as a person.** Accept the rigid calibration, recapture (more or better spread views, more boards, a better placement), or keep the offset model as a documented diagnostic. Report the numbers and the overlays; do not decide for the person.

Known results on the reference station:

- **One board.** With the rigid model the front camera reprojected at about 0.2 px, but each wrist camera's holdout error was several pixels (4 to 5 mm in the median, up to 11 mm), pose-dependent and well above its noise floor. Static joint offsets lowered it by about a fifth, but tilted the fitted bases past the review limits, so they stay a diagnostic.
- **Four boards, two recordings** (121 captures: 46 and 44 fitted views of the two arms, 15 and 16 held out).
  - Front camera 0.37 px. Wrist cameras 7 px on fitted and held-out views alike: 5 mm in the median, 10 to 11 mm at most. With three times the views of the first recording alone these numbers did not move: it is the floor of the rigid model, not a lack of data.
  - Fitted on one recording and tried on the other, where every view is new: 5.5 to 6.4 mm in the median, 9 to 12 mm for nine views in ten, 12 to 20 mm at most.
  - The boards' layout is not the cause. It is the same in both recordings to 0.1 mm, and thirty wrist views that show two boards at once agree with it to 1 mm in the median. What remains is the arm itself, the vendor description with the encoders' readings: off by about 5 mm, differently from pose to pose, and about half of that follows the joint angles.
  - The arm bases and hand-eyes are pinned down less well than the predictions they give: between the two recordings they differ by 4 to 17 mm and 0.5 to 1.4 deg, each making up for the other. Fit all recordings of a station together.
  - Static joint offsets are not zero errors of the joints. Fitted on each recording they contradict each other (J2 of one arm: -2.4 and -1.0 deg; several of the other arm's with opposite signs), and on views new to them they gain between nothing and a quarter. They stay a diagnostic.
  - Against the one-board calibration the arm bases moved by 15 to 27 mm and 2 deg: one board does not pin the station down away from where it lay.

## Recording format (`r2s2r.piper_calibration_capture/v0`)

The reference definition, checked when the recording is read, is the docstring of `src/r2s2r/real2sim/calibration/recordings.py`. If this section disagrees with it, the code wins; fix this section.

```text
<recording>/
  session.json      {"spec": "r2s2r.piper_calibration_capture/v0",
                     "cameras": {"front": C, "left": C, "right": C}, ...}
                    C = {"width": 640, "height": 480, "K": [[fx,0,cx],[0,fy,cy],[0,0,1]],
                         "D": [0,0,0,0,0], "distortion": "<model name>"}   (factory values)
  captures.jsonl    one line per capture:
                    {"label": "001-L-V01", "arm": "left", "id": "L-V01", "kind": "fit",
                     "q_rad": [q1, ..., qn],
                     "frames": [{"camera": "front", "sample": 0, "rgb": "001-L-V01/front-00-rgb.png"},
                                {"camera": "left", "sample": 0, "rgb": "001-L-V01/left-00-rgb.png"}, ...]}
  frames/           the images, relative paths as in "rgb" (any format OpenCV reads)
```

- `kind` is one of `skeleton` or `fit` (fitted), `holdout` (evaluated only) or `repeat` (noise only; may add `of`, the repeated stop, and `direction`, `+` or `-`).
- `label` is unique within a recording.
- `q_rad` holds the moving arm's measured joint angles in radians, base joint first, one per movable joint of the URDF from `base_link` to the wrist camera link. Every capture of an arm has the same number.
- The other arm stays still during the whole recording.
- Each capture needs at least one frame from the front camera and one from the moving arm's wrist camera. Several frames per camera are combined per corner.
- `spec` may be missing (older recordings). Keys not listed here are ignored.
- Several recordings of one station can be combined if their intrinsics are identical.
- Never write camera serial numbers into a recording.

## Another arm or driver

- **Driver.** Implement `r2s2r.hardware.arm.StreamingArm` in `src/r2s2r/hardware/<robot>/`, with `piper/direct/js_arm.py` as the model (or `piper/ros2/client.py` for an arm behind a ROS 2 node): `connect`, `close`, `read` (a `JointSample`: wall-clock time, joint positions, `controlled`, `fault`), `limits`, `motion_ready`, `take_control`, `enter_stream`, `send_stream`, `leave_stream`, `hold` and `comm_problem`. Drivers do I/O only; the runtime (`real2sim/capture/js_motion.py`) decides what is safe, and it imports no vendor code.
- **Number of joints.** It comes from the driver (`len(limits())`) and from the URDF: the movable joints between `base_link` and the wrist camera link. The runtime refuses a tour whose joint count differs from the arm's before sending anything. The solver checks every recording against the URDF, and its offset candidates follow the joint count.
- **Planner.** The planner's collision spheres are PiPER-specific: they name PiPER links. A new arm needs its own spheres in `tour.py`, or its tours must be planned elsewhere and written in the `r2s2r.piper_tour/v0` format.
- **Surroundings.** The planner knows the table, the front-camera pillar, the other arm and the walls listed in the station file (`obstacles.walls` and `clearance.wall`). Anything else within reach must be added there before a tour is planned: on the reference station a partition stands 0.2 m to the left of the left arm, and tours aimed at a board in front of that arm reached for it until it was listed. The wrist cameras at the home pose show what stands beside the table. Example in a local copy of `station.json`:

  ```json
  {
    "obstacles": {
      "walls": [
        {
          "name": "left_partition",
          "point_xyz": [-0.52, 0.0, 0.0],
          "normal_xyz": [1.0, 0.0, 0.0]
        }
      ]
    },
    "clearance": {
      "wall": 0.05
    }
  }
  ```

  `normal_xyz` points into the **free** workspace (the half-space `(p - point_xyz) · normal_xyz >= clearance.wall` is allowed).
- **Tests.** `sim_arm.SimArm` simulates any number of joints. A new driver gets unit tests against a stand-in for its SDK, as `tests/unit/hardware/piper/direct/test_js_arm.py` does, and a probe on hardware (rule 6).

## PiPER hardware notes (observed on the reference station)

- **No integral action in JS mode.** A joint rests short of its target (friction) or off it (gravity) by up to about 1.5 deg, so do not wait for exact arrival.
  - A move counts as arrived when every joint is within 1.5 deg of its end, or when the arm is at rest within the 3 deg lag bound. At rest means at most 0.05 deg peak to peak over 0.3 s.
  - After leaving JS, one MOVE J target trims the final pose to within 0.3 deg.
- **Home rests on the J2 and J3 limits**, with readings up to about 1 deg beyond them.
  - Joint-limit checks allow 1 deg of slack.
  - Before entering JS, a measured pose more than 0.1 deg beyond a limit is first pulled inside with MOVE J, so that the first streamed target is not a jump.
- **Leaving JS cannot be confirmed from feedback**, because the arm reports MOVE J in JS too.
  - The leave (mode J, then the hold target) is sent 4 times, 0.15 s apart, because the SDK drops a mode frame repeated within 0.1 s.
  - Automatic mode switching in the SDK is off; modes are set explicitly.
- **CAN loopback for an independent log.** The SDK's socket is opened with local loopback on, so a separate raw-socket logger on the same PC records the commands as well as the feedback. The SDK's own socket still does not receive its own frames.
  - The logger keeps a deep receive queue.
  - It filters the PiPER command (0x150-0x15F) and feedback (0x2A0-0x2AF) ids.
  - It counts kernel drops instead of stopping.
- **The SDK swallows send failures**, such as a full transmit buffer.
  - The driver reads the SDK's last communication error after every command and watches the interface's `tx_dropped` and `tx_errors` counters. Either one stops the run.
  - Keep `tx_queue_len` at 32 or more.
- **Firmware and timestamps.**
  - The firmware profile is resolved from the arm's own report, asking up to 3 times. Unknown firmware blocks motion.
  - Feedback timestamps can be monotonic rather than wall-clock; the driver converts them.
- **Validated motion settings:** 100 Hz streaming at 10 % speed (9 deg/s, 18 deg/s^2), with at most 0.5 deg per joint between consecutive targets.
- **Where boards can lie** (station frame: origin midway between the arm bases, x to the right arm, y forward).
  - The front camera sees the table from about y = 0.31 m on, about 0.8 m wide there and wider further away.
  - At 640x480 it reads a 36 mm board whole up to about 0.9 m away, and with marker refinement up to about 1.1 m. That estimate comes from a real frame of a board at 0.83 m, shrunk; no board has been recorded further away yet.
  - Both wrist cameras can view boards centred between about y = 0.35 and 0.75 m and within 0.3 m of the centre line.
  - A four-board layout that fits, rehearsed on simulated arms and cameras only: A at (-0.02, 0.45) and D at (-0.02, 0.69) with their long sides along x, B at (-0.31, 0.57) and C at (0.26, 0.57) with their long sides along y.
  - In one board check two markers of a board went unread in a washed-out patch of the image (18 of 24 corners); with marker refinement the same frame gives all 24.
  - The factory pinhole intrinsics of the front camera do not describe its lens exactly. Four boards lying flat on the table, each located on its own, read up to 12 mm above or below the table plane of an earlier one-board calibration and up to 2 deg tilted: the two at the sides of the image about 6 mm high, the two in the middle about 6 mm low. Fitted as one flat layout they leave 0.37 px, against 0.12 to 0.20 px for each board alone. Intrinsics are not fitted (rule 1), so this is the floor of what the front camera can place.

## Status

- **Verified on the reference station:**
  - JS streaming of planned calibration tours at 10 % speed: probe, staged and full runs.
  - The independent CAN log.
  - The live camera view.
  - The read-only `check` with the cameras' cold-start warm-up, and the live board check `board --bindings`, with one board and with four.
  - Arms bound by the USB serial of their CAN adapters, after a restart had renamed the interfaces.
  - `run --live --capture-dir`: a J1 probe with a capture at each end on both arms, a staged run, and two full tours of both arms over four boards (48 capture stops in six minutes, 80 in nine). In JS mode a resting arm takes a step of about 0.1 deg now and then; a capture during which it moved is taken again once it rests (a quarter of the stops needed that, none was lost).
  - Four boards from the board check to the solve (see the known results above).
  - Capture through the station's ROS 2 node (`--backend ros2`, 2026-12-05): a probe and a staged run of each arm, then a full tour of both arms over four boards: 47 of 48 stops (one given up after three tries, the setting then; 22 retries in all), peak lag 2.3 deg as with the direct path. Observed and solved with OpenCV 4.14: front camera 0.38 px, wrist cameras as with the direct capture. The D435 colour streams report inverse Brown-Conrady with zero coefficients, so the zero distortion the recording assumes holds. A second session that day, with five tries and the client's sender thread, ran home, the probes, the staged runs and a full tour over a new board layout: 48 of 48 stops (9 retries), no late tick, front camera 0.35 px.
- **Verified only on simulated arms and cameras so far:**
  - The camera process's capture logic at its timeouts, tested with a stand-in for pyrealsense2.
  - A stopped capture run and its `--retreat`.
  - Capture through the station's ROS 2 node (`--backend ros2`): `home`, a J1 probe and a capture tour of both arms (16 stops) against the node's simulated backend, with a camera publisher that renders a synthetic board. Observed and solved with OpenCV 4.14, the recording recovered the synthetic station to 0.2 mm (arm bases, hand-eyes) and 1.4 mm (front camera), at 0.30 px RMS or less, in one run (`tests/unit/hardware/piper/ros2/manual/verify_ros2_calibration.py`).

Use the unverified paths first in a staged run under supervision.
- **Tests:** `tests/unit/cli/test_piper.py` runs plan, capture, observe and solve end to end on simulated arms and cameras, with one board and with three, and checks that the solve recovers the synthetic station. Run these OpenCV tests in the local `fast` suite. They require the calibration dependencies and are outside the CI subset.

## Offline hardware preflight

Run `r2s2r piper urdf-audit --urdf "$URDF" --package "$ARM_PACKAGE" --package "$CAM_PACKAGE" --recordings "$LEFT" "$RIGHT"` before `observe`. Save its JSON report. It resolves vendor mesh URIs and checks the ordered joints of each recorded session against the kinematic chain. Compare the reported URDF SHA-256 to the solved calibration and the original again after export.
