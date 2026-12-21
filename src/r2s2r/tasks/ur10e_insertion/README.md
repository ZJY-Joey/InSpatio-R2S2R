# `src/r2s2r/tasks/ur10e_insertion/`

## Purpose

Generate simulated single-arm UR10e demonstrations of a Robotiq 2F-85 inserting a standing yellow block into a raised 4×4 tray. The expert reads the sampled object poses, plans a new Cartesian path and solves continuous joint targets from the USD joint chain. It has access to simulation state. It does not replay human actions or send commands to hardware.

## Put here

- [Station geometry and acceptance](task_cfg.py), [USD extraction](extract.py) and [kinematics](kinematics.py).
- [Placement](sampling.py), [expert](expert.py), [binary drive](actuator.py) and [Isaac worker](worker.py).
- [Independent physics audit](audit.py), [visibility labels](visibility.py), [camera profiles](optics.py), [dataset export](export.py) and [video checks](verify.py).

## Do not put here

Keep calibrated station packages, measured poses, CAD, private recordings, environment configuration, caches and run outputs outside Git. The checkout alone cannot reconstruct an individual physical workstation.

## Rules

### Prepare the station

Select an external workspace with the following layout. Keep USD references resolvable relative to their layers. The worker expects an articulated `/World/Arm`, a rigid `/World/block` with the matching size variant and a mobile `/World/tray`. Use the matching contact geometry and material bindings in [worker.py](worker.py).

| Workspace path | Required contents |
| --- | --- |
| `assets/scene/` | Frozen `driven.usdc`, physics override `split.usda`, visual override `render.usda` and their dependencies |
| `assets/config/` | JSON files named `calibration`, `case`, `drives`, `dynamics`, `layout`, `profile`, `registration` and `task` |
| `assets/urdf/robotiq_2f_85_macro.urdf.xacro` | Original mimic joint names and ratios for the five passive followers |
| `assets/profiles/` | `opst_cam.json` and `wrist_cam.json` for the separate diagnostic videos |
| `manifests/chain.json` | Ordered arm and gripper joint frames plus pad mesh vertices. Generate once with `extract` if absent. |
| `manifests/train28.json` | List of training placements with `id`, `x_mm`, `y_mm` and `yaw_from_y_deg`. Keep validation and test placements separate. |
| `manifests/pilot.json` | `q0` in six joint radians, integer `seed`, `start_z_m`, `variant` set to `29.7mm`, zero-based `goal` set to `[3, 0]`, and sampling fields below |

Set `window` to three inclusive ranges for X, Y and yaw relative to table +Y (mm, mm, degrees). Supply four increasing X boundaries in `bands` and three nonnegative perturbation limits in `jitter_mm_deg`. Proposals cycle through three half-open X bands. Each proposal perturbs a joint placement from the training list. The tray starts at the pose in `layout.json` and moves under contact.

### Run a pilot

Use a dedicated Isaac Sim 5.1 Python 3.11 environment for `physics`, `preview` and `render`. Keep this separate from the Isaac Lab collection runtime. The offline stages use NumPy and SciPy, plus OpenUSD for extraction and OpenCV, PyArrow and imageio-ffmpeg for video export and checks. Make this checkout's `src` importable in both interpreters. Leave Python assertions enabled.

Set `WORK` to the external workspace and `ISAAC_PYTHON` to the headless 5.1 Python launcher. Run each command in a fresh process from the checkout root.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
task=r2s2r.tasks.ur10e_insertion
run=runs/pilot01
if [ ! -f "$WORK/manifests/chain.json" ]; then
    python -m "$task" extract --workspace "$WORK"
fi
python -m "$task" plan --workspace "$WORK" --run "$run" --count 3 --visibility strict
"$ISAAC_PYTHON" -m "$task" physics --workspace "$WORK" --run "$run"
python -m "$task" audit --workspace "$WORK" --run "$run"
"$ISAAC_PYTHON" -m "$task" render --workspace "$WORK" --run "$run"
python -m "$task" export --workspace "$WORK" --run "$run"
python -m "$task" check --workspace "$WORK" --run "$run"
```

Choose a fresh run directory for each plan. Use `--seed` to override the manifest seed. Later stages verify hashes of the task source, station inputs, scenes and commands. Keep the full station bundle immutable, including referenced textures and meshes. An optional `preview` between audit and render writes keyframes only. Budget about 670 MiB of uncompressed RGB per passing 381-frame episode before video encoding.

Both modes keep the full 640×480 camera images. The default `strict` checks a five-pixel projected margin around both objects in both views at planning time. For coverage studies use `--visibility global` to permit the block to extend past the wrist frame. The global view and both tray checks remain active. Inspect rejected proposals in `plan.json` and post-settle labels in `fov.json`. Geometric visibility does not account for occlusion.

### Inspect the results

1. Review every attempt in `audit.json`. The 17.6 g block must lift with bilateral contact, stay raised until release, and settle with all corners in the target cell relative to the moving tray. Only passing episodes proceed to rendering and export. Preserve failures for review.
2. Physics runs at 240 Hz with 120 settling steps and eight steps per 30 Hz action. Frame `i` observes substep `119 + 8*i` before its action. At each scene cut the renderer discards 40 static updates with zero elapsed time to clear temporal history. The measured gap and binary command have different units. The working opening is 82.5 mm on an 83.5 mm nominal assembly. The drive uses a calibrated speed profile per transition.
3. `dataset/` contains LeRobot v2.1 metadata, Parquet and two H.264 camera streams. `observation.state` holds six measured joint angles in radians plus gap in metres. `action` holds six absolute target angles in radians plus 0 for open or 1 for close. This seven-channel schema requires a compatible training adapter.
4. Training videos use the original RTX frames. `comparison_1210/compare.mp4` in each passing episode shows raw views above the separate camera-profile simulation. `validation.json` records dataset validation. `checks.json` records video readback, projected block bounds and motion alignment against simulation state. These checks measure internal consistency only.

## Imports

This task calls the shared camera authoring and dataset helpers. Kit imports stay inside worker functions. Other stages can run without starting Isaac Sim.

## Status

Simulation-only pilot for one block and cell. Use the module entry point above. It is independent of Isaac Lab task discovery, PiPER policy recipes and robot deployment. A successful rollout does not establish a real-world success rate.
