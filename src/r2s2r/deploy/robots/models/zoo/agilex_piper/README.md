# `src/r2s2r/deploy/robots/models/zoo/agilex_piper/`

Robot model: AgileX PiPER (dual).

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Two 6-DoF arms with grippers; 14-D action. The model of the reference station. Registers the model as `agilex_piper` under `ROBOT_REGISTRY`.

## Put here

- `__init__.py`: the `Robot` subclass.
- `assets/`: the joint-pair configuration and the licenses in `assets/piper_description/licenses/`.

## Do not put here

- Driver code → `src/r2s2r/deploy/robots/`.
- Robot descriptions or mesh files in git.

## Rules

- Verified on the PiPER reference station with the URDF this directory held until 2026-12-07 (the same arm joints; its `gripper_base` 4.5 mm closer to `link6`).
- The sources and licenses of both URDFs are registered in `third_party.yaml`.
- Install the [reference URDFs](../README.md#rules) locally and check their hashes.
  The two files in `assets/piper_description/urdf/` have different jobs. Do not swap them.

  | File | Read by | What it is |
  |---|---|---|
  | `piper_description.urdf` | `AgilexPiper.URDF`: forward and inverse kinematics (`build_kinematics()`) | InSpatio's kinematic URDF of one arm of the reference station. The only source of kinematics. |
  | `piper_visual.urdf` | `AgilexPiper.VISUAL_URDF`: the 3D view of the console and of `tests/unit/deploy/manual/viser_track_chunk.py` | AgileX's `piper_ros` URDF, which names the visual meshes. A preview, never kinematics. |

- `piper_description.urdf` holds kinematics only: links, joints and limits, no visual, collision or inertial elements and no mesh references. `tools/collect/export_kinematics.py` writes it from the joint frames of the robot model that `r2s2r.collect` simulates: it is that model's `kinematics/left.urdf`, byte for byte (same SHA-256 as `assets/robots/piper_dual/kinematics/left.urdf` in `tools/collect/assets.sha256`; `right.urdf` differs only in the robot name), so collection and deployment solve the same chain. It is derived from AgileX's PiPER model and from `agx_arm_sim` (both MIT; the notices are `licenses/AGILEX_LICENSE.txt` and `licenses/AGX_ARM_SIM_LICENSE.txt`). Arm joints `joint1`..`joint6` and their frames and limits match AgileX's piper_description; `gripper_base` sits 4.5 mm beyond `link6` (through `flange_link`); the fingers are `gripper_joint1`/`gripper_joint2` (0..0.05 m, at 0.138 m); `camera_stand_link` and `camera_link` give the wrist camera frame.
- `piper_visual.urdf` is `src/piper_description/urdf/piper_description.urdf` of https://github.com/agilexrobotics/piper_ros at commit `ac41fcbcdda598f01b51cf6175ed9a24d0dacadc` (branch `noetic`; MIT, `licenses/PIPER_ROS_LICENSE.txt`), with LF line endings and the export tool's contact address removed from the header. Its arm joints `joint1`..`joint6` are those of the kinematic URDF. Its `gripper_base` sits on `link6`, so the drawn gripper ends 4.5 mm short of the kinematic one; it has no wrist camera links; its fingers are `joint7`/`joint8` (0..0.035 m), which `GRIPPER_SEGMENTS` drives.
- The ten `.STL` meshes that `piper_visual.urdf` names are not in git. A station puts them in `assets/piper_description/meshes/` (`stations/piper_dual/setup.md`); git ignores that directory. With the URDFs installed, missing STL files leave the 3D view empty without affecting the kinematics solver.
- `assets/piper_description/urdf/collisions.json` lists link pairs that may be ignored in self-collision checks; it is not part of the upstream package.

## Imports

- May import: `r2s2r.deploy.robots.models`, `r2s2r.deploy.robots.registry`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: kinematics come from InSpatio's kinematic URDF and the 3D view from AgileX's `piper_ros` URDF (see Rules and `third_party.yaml`). End-effector control with the kinematic URDF, whose `gripper_base` is 4.5 mm further out than before, has no real-robot result in `docs/results/` yet.
