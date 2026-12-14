# `examples/01_desktop_quickstart/`

## Purpose

Follow the [desktop quickstart](../../README.md#desktop-quickstart) to install the MuJoCo extra and run the first grasping trials on a synthetic arm. Use Python 3.12 from the source checkout. Installation time depends on your network and package cache.

Use `r2s2r --help` to explore the commands. For the complete workflow through the sealed gate and export, see the [6-DOF example](code_policy_6dof/README.md).

**Optional dataset check**

Supply a LeRobot v2.1 directory with metadata, Parquet files and the referenced videos. The validator reads episodes with PyArrow and counts frames with imageio-ffmpeg.

```sh
uv pip install -e ".[mujoco,real2sim]" imageio-ffmpeg==0.6.0
export R2S2R_REPLAY_DATASET=/path/to/your/lerobot-dataset
r2s2r dataset validate "$R2S2R_REPLAY_DATASET"
```

## Put here

Keep desktop tasks with their scripts, configuration and expected outputs.

## Do not put here

Keep recordings and large downloads outside Git. Register external inputs in [`manifests/`](../../manifests/README.md).

## Rules

Run the CLI separately from the [developer checks](../../.github/CONTRIBUTING.md#run-the-checks).

## Imports

Desktop tasks use `r2s2r.policies.code_policy` and `r2s2r.code_policy`.

## Status

The [local MuJoCo test](../../tests/unit/code_policy/test_primitives_and_workflow.py) covers the two-stage Python workflow. Dataset validation requires your own recordings.
