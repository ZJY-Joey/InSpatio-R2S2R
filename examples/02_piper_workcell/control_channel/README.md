# `examples/02_piper_workcell/control_channel/`

## Purpose

Query or control the station console over ZeroMQ. With the [control channel enabled](../../../docs/deploy/control-channel.md#enable-it) on a running local station, check its status from the repository root.

```sh
python examples/02_piper_workcell/control_channel/inspatio_ctl.py query status
```

## Put here

[`inspatio_ctl.py`](inspatio_ctl.py) supports `query`, `cmd` and `wait-idle` for scripted runs.

## Do not put here

Keep required station software in [`src/r2s2r/deploy/`](../../../src/r2s2r/deploy/README.md).

## Rules

Console admission rules apply. Keep the channel on localhost. Commands can move real hardware.

## Imports

Examples may import `r2s2r`. The package must never import examples.

## Status

Adapted from EVA-Client for V1.0. See the [third-party registry](../../../third_party.yaml).
