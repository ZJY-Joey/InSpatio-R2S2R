# `requirements/`

Native Python dependency constraints and pinned upstream source.

## Purpose

Use the constraints for the workload you are installing. A station environment and a world-building environment use different OpenCV and NumPy combinations.

## Put here

| File | Workload |
|---|---|
| [desktop.txt](desktop.txt) | Procedural MuJoCo task and desktop quickstart, extra `mujoco` |
| [real2sim.txt](real2sim.txt) | World-building, calibration and replay tools outside the simulator, extra `real2sim` |
| [station.txt](station.txt) | ROS 2 Jazzy robot station, extras `runtime,piper` |
| [dev.txt](dev.txt) | CI and contributor tools, extra `dev` |
| [upstreams.yaml](upstreams.yaml) and [patches/](patches/README.md) | StarVLA revision and patches applied by `python tools/upstreams.py install starvla` |

For example, in an active Python 3.12 environment at the repository root, run `uv pip install -e ".[mujoco]" -c requirements/desktop.txt`. Install the simulator using [NVIDIA's Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html). For the GPU role, see the [StarVLA integration](../src/r2s2r/train/starvla/README.md).

## Do not put here

Application source and simulator assets belong in their own packages or external asset bundles.

## Rules

Update constraints after their role passes verification. Keep machine-local settings out of the published files.

## Imports

These files define install inputs.

## Status

The listed constraints are available in V1.0. See [machine roles](../docs/architecture.md#runtime-workflow) for the corresponding Python version and CLI entry points.
