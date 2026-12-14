# `stations/piper_dual/`

PiPER dual-arm reference station.

## Purpose

Read [setup and safety](setup.md) before connecting hardware. Follow the [calibration workflow](../../skills/r2s2r-station-calibration/SKILL.md#workflow) and the [operating manual](usage.md).

## Simulation workcell

The [asset manifest](assets/asset_manifest.json) describes the InSpatio collection workcell. [Download the paper objects and run the expert](../../manifests/README.md#run-the-basket-expert-in-isaac-sim) to stage a separate copy.

The arm models match the two PiPER units we used in our experiments. Other variants may differ slightly in link geometry or gripper mounting. Before deployment, check the URDF against each physical arm and [calibrate your station](../../skills/r2s2r-station-calibration/SKILL.md#workflow) with the matching description.

- The [mounted scene](assets/scenes/workcell_sh/mount_piper_dual.usda) combines the [table, backdrop and lighting](assets/scenes/workcell_sh/scene.usdc) with the [dual-arm PiPER](assets/robots/piper_dual/robot.usdc) and its calibrated cameras. Both arms include visual and collision geometry.
- The planner uses the [left](assets/robots/piper_dual/kinematics/left.urdf) and [right](assets/robots/piper_dual/kinematics/right.urdf) kinematic chains with the [gripper collision geometry](assets/robots/piper_dual/kinematics/gripper_collision.json).
- The [original shallow basket](assets/objects/basket/shallow.usdc) is a separate rigid body. Its mass is 0.25 kg. The manifest records the cavity, outer bounds, floor, rim and planning clearance.
- Device identifiers and internal paths were removed from the release. See [attribution and changes](../../NOTICE) and the [third-party registry](../../THIRD_PARTY.md) for upstream components.

## Put here

- Station configuration, calibration instructions and hardware requirements.
- `setup_ros2_env.sh`: creates the station's Python environment. `start_station_ros2.sh`: checks the station and starts the driver, the cameras and the runtime.
- Robot package: description files, calibration, controller parameters, identified latency and gains.

## Do not put here

- Driver code → `src/r2s2r/hardware/piper/` (station adapters and fakes → `src/r2s2r/deploy/robots/piper/`).

## Rules

- Include robot model files only if their license allows redistribution; otherwise register them in `manifests/`.

## Imports

- Not applicable: this directory holds shell scripts and documents, no Python code.

## Status

The V1.0 station includes setup and launch scripts. A full bill of materials is still pending.

- `station.json` (station geometry: arm bases, home and lift poses, the front-camera pillar keep-out, clearances, the front camera's nominal mount).
- `charuco_boards_a4_7x5_36mm.json` (the calibration boards, the default: a set of four A4 ChArUco boards A-D, 7x5 squares of 36 mm, 26 mm markers, each with marker ids of its own from DICT_4X4_100, laid flat on the table, one or several at a time; print them with `r2s2r piper print-boards`, then record what a ruler reads on the scales of the prints with `r2s2r piper printed-boards`).
- `charuco_a4_7x5_36mm.json` (board A alone, DICT_4X4_50: the same markers).
- `simulation.json` (how the station is simulated for `r2s2r world`: the gripper's finger mapping and tool point, reference position-drive gains with their source, physics rate, camera keys, the table with its outline, a dark floor as backdrop with no panels (a room's walls go into a station's own copy), and the robot looks fitted to the station's cameras).
