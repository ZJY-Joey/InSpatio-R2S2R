# `examples/02_piper_workcell/fake_critic/`

## Purpose

Exercise the RL page of the console without a trained critic.

## Put here

[`fake_critic_server.py`](fake_critic_server.py) assigns higher scores to action chunks whose mean is closer to the observed state.

## Do not put here

Keep required station software in [`src/r2s2r/deploy/`](../../../src/r2s2r/deploy/README.md).

## Rules

Use these synthetic scores only for console testing. They do not measure policy quality.

## Imports

Examples may import `r2s2r`. The package must never import examples.

## Status

Adapted from EVA-Client for V1.0. See the [third-party registry](../../../third_party.yaml).


## Usage

Run from the repository root in the station environment.

```bash
python examples/02_piper_workcell/fake_critic/fake_critic_server.py --port 9100 --delay-ms 8
```

The server sends critic metadata on connection. It accepts MessagePack WebSocket requests with `{observation, actions}` and replies with a single scalar `{value}`.
