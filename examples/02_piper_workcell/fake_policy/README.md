# `examples/02_piper_workcell/fake_policy/`

## Purpose

Test the console in SIM mode without a trained model or GPU. In the station environment, run from the repository root.

```sh
bash examples/02_piper_workcell/fake_policy/run_fake_policy.sh
```

The launcher defaults to localhost port `9000` and 50 steps per action chunk. Set `POLICY_PORT` and `CHUNK_SIZE` to match the client.

## Put here

[`run_fake_policy.sh`](run_fake_policy.sh) launches [`fake_policy_server.py`](fake_policy_server.py), which returns synthetic actions.

## Do not put here

Keep required station software in [`src/r2s2r/deploy/`](../../../src/r2s2r/deploy/README.md).

## Rules

**SIM mode only.** Never send synthetic actions to real hardware.

## Imports

Examples may import `r2s2r`. The package must never import examples.

## Status

Adapted from EVA-Client for V1.0. See the [third-party registry](../../../third_party.yaml).
