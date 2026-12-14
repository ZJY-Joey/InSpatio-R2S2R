# `docs/deploy/`

Guides to the station software (⑤ Deploy).

## Purpose

Explains how the station runtime, the console and the hardware drivers work and how they are configured. Operating the PiPER reference station is described in [`stations/piper_dual/usage.md`](../../stations/piper_dual/usage.md).

## Put here

- [`concepts.md`](concepts.md): transports, policy backends, inference strategies, robots, action spaces.
- [`configuration.md`](configuration.md): `.py` configurations, `_base_` inheritance, start-up.
- [`console.md`](console.md): the pages of the web console and the headless mode.
- [`control-channel.md`](control-channel.md): console commands over ZeroMQ.
- [`recording.md`](recording.md): the LeRobot v2.1 layout on disk, quality flags.
- [`device-adapter.md`](device-adapter.md): the contract between the runtime and a hardware driver, and how to add hardware.

## Do not put here

- Station procedures (start, collect, deploy a model, troubleshoot) → `stations/<station>/`.
- Real-robot results → `docs/results/`.

## Rules

- Describe only what exists. These guides are adapted from an upstream project (see `third_party.yaml`); parts that have no counterpart here were removed.
- No machine paths, host names or personal names.

## Imports

- Not applicable: this directory holds no Python code.

## Status

For station installation and the separate robot descriptions, follow the [PiPER setup guide](../../stations/piper_dual/setup.md).

### Offline replay

The repository ships no recorded episode. To try the console without a robot, use a compatible
LeRobot v2.1 dataset you are authorized to access. Set `R2S2R_REPLAY_DATASET` to the directory
containing `meta/`, `data/` and `videos/` outside the checkout. The dual PiPER preset reads
episode 0 with Parquet columns `observation.qpos` and `action` and camera keys
`observation.images.cam_high`, `observation.images.cam_left_wrist` and
`observation.images.cam_right_wrist`. For other column names, override
`transport.dataset_keys` in a [local config](configuration.md).

Run these commands from the repository root after installing the robot descriptions.

```sh
uv pip install -e ".[runtime,piper]" -c requirements/station.txt
python tools/reference_assets.py check --group robots
export R2S2R_REPLAY_DATASET=/path/to/your/lerobot-dataset
python -m r2s2r.deploy.station.run --web-host 127.0.0.1 \
  --config src/r2s2r/deploy/runtime/configs/00_openloop/dual_agilex_piper_openloop.py
```

The console listens locally on port 8080. The 3D view also needs robot meshes installed
alongside the corresponding robot descriptions.
