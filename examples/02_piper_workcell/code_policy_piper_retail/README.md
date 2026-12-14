# `examples/02_piper_workcell/code_policy_piper_retail/`

## Purpose

Use a dual-arm PiPER to pick up a product and place it in a movable shallow basket. Start with the [public simulation example](#public-mujoco-example) or see the [original retail experiment](#original-retail-experiment).

## Public MuJoCo example

The repository includes models of [our two PiPER arms, table and shallow basket](../../../stations/piper_dual/README.md#simulation-workcell). Fetch two public objects from ModelScope or Hugging Face to run the reference controller.

Each object starts once on the left and once on the right. The builder derives these four layouts from the workspace bounds and basket dimensions. This simulation example uses the same policy, backend and grading thresholds as the retail experiment. It has its own objects and layouts. Its scores do not reproduce the report or qualify the controller for hardware.

From the repository root in a Python 3.12 environment, choose a new task directory and run the following.

```sh
uv pip install -e ".[mujoco]" -c requirements/desktop.txt "pyarrow>=14.0.1" "trimesh>=4.11,<6" usd-core
EXAMPLE=examples/02_piper_workcell/code_policy_piper_retail
TASK="$HOME/r2s2r-data/V1.0/piper-public"
r2s2r assets fetch --source ms --ids obj_000022 obj_000010
python "$EXAMPLE/prepare_public.py" --ids obj_000022 obj_000010 --out "$TASK"
r2s2r code-policy validate "$TASK"
r2s2r code-policy audit-assets "$TASK"
r2s2r code-policy eval "$TASK" --policy policies/qwen_pickbin.py --split dev --workers 1
```

For Hugging Face, install `huggingface-hub>=1` and omit `--source ms`. On headless Linux, use `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa` with the corresponding renderer installed. For a single episode, run `r2s2r code-policy diagnose "$TASK" --policy policies/qwen_pickbin.py --split dev --seed 1`. Results go to `$TASK/runs/`. This example uses the development split only. It supplies no sealed cases or hardware transport.

### Choose other objects

- Repeat the IDs from `assets fetch` in the order you want to test them. If you used a named subset, pass e.g. `--subset paper --ids obj_000022` to the builder. Include the original `--root` for a custom download directory.
- Each run of the builder needs a new `--out` directory. Inspect `selection.json` for the object hashes, physics and material warnings. Layouts keep the starting footprint inside the designated lane. Some products may exceed the gripper opening or the usable basket space.
- To reuse your own trusted local exports, pass `--objects /path/to/converted` from [object conversion](../../../manifests/README.md#convert-objects-to-mujoco) or `--workcell /path/to/workcell` from the [workcell builder](#build-the-public-mujoco-workcell). These caches are checked against their local manifests. Keep them separate from the task and the original download.

## Build the public MuJoCo workcell

From the repository root, run the following in an active Python 3.12 environment.

```sh
uv pip install -e ".[mujoco]" -c requirements/desktop.txt usd-core
python examples/02_piper_workcell/code_policy_piper_retail/build_workcell.py \
  --out "$HOME/r2s2r-data/V1.0/piper-mujoco"
```

The builder reads the [public PiPER station](../../../stations/piper_dual/README.md#simulation-workcell) and the calibration files in this example. It generates `assets/robot.xml`, `assets/workcell.xml`, `assets/bin_shallow.xml` and their meshes in a new directory outside Git. Keep `workcell.json` with the files to verify or reuse the build. Rebuild in a new directory after changing station inputs or builder code.

The basket uses the public USD mass of 0.25 kg. Its five collision boxes determine the inertia at uniform density. The original retail MJCF infers about 0.412 kg. The table is static, and the backdrop and side panel are visual only. The three cameras use the example calibration. The two workcells can produce different trajectories and scores.

## Original retail experiment

For the original 22 products, a coding agent powered by Qwen4-Max wrote the [reference policy](policies/README.md) against the MuJoCo backend and 220 development cases. It ran on the PiPER station through `r2s2r.code_policy.real_worker`, the PiPER transport and `code_policy_bridge.py`.

**The policy failed the [acceptance gate](#status).** It is eligible only for a supervised trial bundle after the required safety checks.

### 1. Load the original experiment files

To use the original experiment files, [install the three XML descriptions](../../../manifests/README.md#reference-descriptions) from a local copy in a separate checkout. The public example above generates its own XML files.

```sh
python tools/reference_assets.py install --group retail --source /path/to/reference-root
python tools/reference_assets.py check --group retail
cd examples/02_piper_workcell/code_policy_piper_retail
```

This installs `assets/robot.xml`, `assets/workcell.xml` and `assets/bin_shallow.xml`.

The original **model pack** contains 71 files listed in `assets.sha256`.

```text
<asset folder>/
├── meshes/*.obj                           68 files: robot, camera mounts, table, basket
├── legacy/Ham_Sausage_{vis,col}.stl       2 files
└── photo-pipeline-v2-selected-mjcf.zip    21 scanned products (MJCF, meshes, textures)
```

Install the pack from the example directory.

```bash
python fetch_assets.py --group models /path/to/asset-folder
```

Obtain the **product catalog and development layouts** as `items_catalog.json` and `cases_220_dev.json` under `metadata/piper_retail/V1.0/`. Choose a local copy or a mirror that contains both files. For a mirror, use the publisher’s dataset ID and immutable revision. Authenticate with the provider’s CLI first if required. The script stores no credentials.

```bash
python fetch_assets.py --group metadata /path/to/metadata/piper_retail/V1.0
python fetch_assets.py --hub hf inspatio/R2S2R --revision HF_REVISION
python fetch_assets.py --hub modelscope InSpatio/R2S2R --revision MODELSCOPE_REVISION
```

The hub commands request only those two files. The script checks the selected group's SHA-256 digests before installation and verifies the copies in `assets/`. The sealed layouts stay with the evaluation owner. A local folder containing both groups can also be passed as `python fetch_assets.py /path/to/combined-folder` or via `PIPER_RETAIL_ASSET_SOURCE`.

Run `python fetch_assets.py --check` offline to verify all 73 entries, or `python fetch_assets.py --check --group metadata` for the two JSON files alone. Check the XML files separately as above. Git ignores the installed files and temporary copies. Bundles from `export-trial` and `freeze` can include meshes and textures. Check the terms of any additional assets before sharing a bundle.

### 2. Simulation

Install the `mujoco` extra using the [desktop quickstart](../../01_desktop_quickstart/README.md). Start in the runtime checkout root. The commands below use the example directory as their working directory. On headless systems, set `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`.

```bash
cd examples/02_piper_workcell/code_policy_piper_retail
r2s2r code-policy validate .
r2s2r code-policy audit-assets .
r2s2r code-policy diagnose . --policy policies/qwen_pickbin.py --split dev --seed 102
r2s2r code-policy eval . --policy policies/qwen_pickbin.py --split dev --stage stage1 --workers 3
r2s2r code-policy eval . --policy policies/qwen_pickbin.py --split dev --workers 8 --episode-timeout 600
```

Results go to `runs/`, which Git ignores. The private sealed case list is required for `gate --split sealed` and `freeze`.

### 3. Real robot (PiPER reference station, operator present)

Nothing here moves the arms on its own: a person runs every step, with the emergency stop in reach. The station console (`start_station_ros2.sh`) must be stopped: the bridge opens the cameras itself to get depth aligned to colour, and only one program may own the arms and cameras.

**Once per station**

- The station environment of [`stations/piper_dual/setup.md`](../../../stations/piper_dual/setup.md), plus MuJoCo, which the policy uses for kinematics on the robot too: `uv pip install -e ".[runtime,piper,mujoco]" -c requirements/station.txt`.
- The station's own `src/r2s2r/hardware/piper/ros2/four_arm.local.yaml` (not in git; setup.md, section 3).
- A site config (not in git): copy [`config.example.yaml`](../../../src/r2s2r/code_policy/assets/piper/config.example.yaml), fill in the three camera serials, and point `transport.camera_rig_path` at the station's `camera_rig.json` (an absolute path). The copy in `assets/` here is the reference station's calibration of 2026-12-02 with its serials removed.
- The assets of section 1, fetched into this checkout on the robot host.

**In every terminal**, from the repository root, with the station environment active:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=169 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST    # the values start_station_ros2.sh uses
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export PIPER_SITE_CONFIG=/path/to/site-config.yaml
EXAMPLE=$PWD/examples/02_piper_workcell/code_policy_piper_retail
```

1. Check that the four CAN interfaces are up (`ip -br link | grep can`). They do not come up by themselves after a reboot:

   ```bash
   for c in can0 can1 can2 can3; do sudo ip link set $c down; sudo ip link set $c type can bitrate 1000000; sudo ip link set $c up; done
   ```

2. Export a supervised trial bundle on this machine (default speed: 0.75 of the contract's 0.28 rad/s). `export-trial` needs a scorecard of this exact policy with a 100% safety rate, so the stage-1 evaluation comes first; whether its six cases are all safe depends on the machine (Status), and `export-trial` refuses when one is not.

   ```bash
   cd $EXAMPLE
   export MUJOCO_GL=egl
   python fetch_assets.py --check
   python -m r2s2r.cli code-policy validate .
   python -m r2s2r.cli code-policy eval . --policy policies/qwen_pickbin.py --split dev --stage stage1 --workers 3
   python -m r2s2r.cli code-policy export-trial . --policy policies/qwen_pickbin.py --allow-unsealed-trial
   # Use the exact directory printed by export-trial, including any timestamp suffix.
   BUNDLE=/path/to/the/exported/trial
   ```

   The bundle names the PiPER transport from the contract, so `deploy_real.py` needs no `--transport`. Set `BUNDLE` in the other terminals as well.

3. Terminal 1, from the repository root: the driver node. Keep it running.

   ```bash
   python -m r2s2r.hardware.piper.ros2.node --backend socketcan --allow-hardware-connection \
     --settings src/r2s2r/hardware/piper/ros2/four_arm.local.yaml
   ```

4. Terminal 2: the bridge, read-only first. Keep it running.

   ```bash
   python src/r2s2r/deploy/robots/piper/code_policy_bridge.py --config $PIPER_SITE_CONFIG --direct-realsense
   ```

5. Terminal 3: the read-only check. The arms stay still; it must end with `[CHECK-ONLY] PASS`.

   ```bash
   python $BUNDLE/deploy_real.py --check-only
   ```

6. Place the basket midway between the arms with its long side pointing away from the front camera (as in simulation), its edges parallel to the table edge, and one product about 25 cm to the left or right of the centre line, a little nearer the camera than the basket. Keep everything else off the table.

7. Terminal 2: stop the bridge (Ctrl+C) and start it again with `--allow-command` added. Then, in terminal 3:

   ```bash
   python $BUNDLE/deploy_real.py --execute        # add --vel-scale 0.5 for a first run
   python $BUNDLE/deploy_real.py --home           # back to rest, before every new placement
   ```

   Ctrl+C stops the motion at once. Within a few seconds the log goes from `phase=scan` to `phase=approach` with `arm=left` or `arm=right`, then `close`, `squeeze`, `carry`, `lower`, `release`, `retract`, `park`, and ends with `Policy signaled done`. Lines that stay at `phase=scan ... note=retry` mean the basket or the product was not recognised: stop, correct the placement and run again (the policy would keep retrying for about 70 s). **Watch the first move: if the arm heads for the basket instead of the product, stop at once** (Status, known limits).

## Put here

- `task_contract.yaml`: the task, its development and sealed regimes, the acceptance criteria and the PiPER transport.
- `backend.py`: the MuJoCo backend and its hidden judge.
- `policies/qwen_pickbin.py`: the agent-written policy; its header lists the four changes made to the agent's version.
- `assets/`: calibration, product catalog and development cases. The XML descriptions, meshes and products are installed locally.
- `assets.sha256`, `fetch_assets.py`: checksums and an installer for the original experiment files.

## Do not put here

- The reference XML descriptions, original meshes and product archive, sealed case list or camera serials.
- Run outputs (`runs/`, `trials/`, `deliverables/`).

## Rules

- The contract's thresholds, seeds and judge are those the policy was developed against; do not change them to raise a score.
- The policy reads only `Observation`; it never imports `backend.py`.
- A failure seen on the robot is reproduced and fixed in simulation first, then a new bundle is exported.

## Imports

- `r2s2r.policies.code_policy` and, in `backend.py`, `r2s2r.code_policy.sim_helpers`.

## Status

V1.0: runs in simulation and on the reference station; **the acceptance gate is not passed**.

The recorded simulation results below used `policies/qwen_pickbin.py` with SHA-256 `4ac82d827906118bd4842e701d92d65947b472e0bdfdb6f8263726bb9a36bd02`. The current file differs only in its introductory docstring. Its digest changed, so run the development checks again before exporting a new bundle.

Each split has 220 cases (22 products × 2 arms × 5 conditions). The gate requires success ≥ 95%, every regime ≥ 90% and safety 100%.

| Set | MuJoCo | Success | Safety | Sub-goals | Gate |
|---|---|---|---|---|---|
| Development | 4.1.0 | 205/220 (93.2%) | 217/220 | 643/660 | failed |
| Sealed, run once | 4.1.0 | 207/220 (94.1%) | 215/220 | 651/660 | failed |
| Development | 4.0.1 | 202/220 (91.8%) | 215/220 | 642/660 | failed |

Every safety violation is the basket being lifted by the arm, in some cases also pushed too far (MuJoCo 4.1.0: 3 development and 5 sealed cases; 4.0.1: 5 development cases). 

For comparison, the agent's own version (imports and tilt table changed only) on the development set in the same two environments: 208/220 with 216/220 safe on MuJoCo 4.1.0, and 204/220 with 214/220 safe on 4.0.1. The version here scores a few cases lower on success (more items land outside the basket) and about the same on safety; it was chosen because its motion on the robot is continuous. The agent's project reported 215/220 with 220/220 safe for its version (MuJoCo 4.0.1, Python 3.14, OSMesa rendering, its own copy of the harness). That result was not reproduced here with either MuJoCo version (Python 3.12, EGL rendering).

**The results depend on the machine.** Each run is repeatable on one machine, but the same policy file and case can end differently on another graphics stack: the six stage-1 cases gave 5/6 with 6/6 safe on the reference station's host (2026-12-08) and 3/6 with 5/6 safe on a development machine after a system update, where the same case had passed the day before. The likely cause is small differences in the rendered depth images, which was not confirmed. Run `eval --stage stage1` on the machine that exports the bundle; `export-trial` refuses when a case is unsafe there.

Real robot: supervised trial bundles of this policy were run on the PiPER reference station (2026-12-07 and 2026-12-08, operator present) through `main`'s worker, transport and bridge, following section 3. No success rate is given.

Known limits:

- **Basket recognition is marginal on the robot.** The real depth camera measures the basket's rim about 300 × 215 mm, against 255 × 175 mm in the contract, which is the edge of the detector's ±55 mm tolerance. A basket that is turned, shifted or placed crosswise may not be recognised, and the policy then stays in `scan`.
- **A fragment of the rim can be taken for the basket.** Its position is then wrong, and a basket wall can be taken for a product. Hence the instruction to watch the first move.
- In simulation the arm lifts the basket in 1 to 3% of the cases; watch the basket during release and retract.
- The table measures about 12 mm above the calibrated zero plane; the calibration dates from 2026-12-02 and does not hold after the cameras or arm bases are moved.
