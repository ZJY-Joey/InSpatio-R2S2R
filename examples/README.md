# `examples/`

## Purpose

| Goal | Start here | Requirements |
|---|---|---|
| Run a pick-and-place task in MuJoCo | [Desktop quickstart](01_desktop_quickstart/README.md) | Python 3.12 and the desktop dependencies |
| Run the dual-arm PiPER controller in MuJoCo | [PiPER pick-and-place](02_piper_workcell/code_policy_piper_retail/README.md#public-mujoco-example) | Python 3.12, MuJoCo, OpenUSD and two public objects |
| Test the console or prepare a supervised trial | [PiPER workcell](02_piper_workcell/README.md) | Station runtime for the console and a robot for physical trials |

For GPU workflows, see [simulation data collection](../docs/collect/getting_started.md) and [StarVLA training](../src/r2s2r/train/starvla/README.md).

## Put here

Keep each runnable tutorial with its instructions and configuration.

## Do not put here

Keep reusable library code in [`src/r2s2r/`](../src/r2s2r/README.md).

## Rules

Document the minimum hardware, time and download size for each example. Verify commands in the target environment.

## Imports

Examples may import `r2s2r`. The package must never import examples.

## Status

The [CI workflow](../.github/workflows/ci.yml) does not run the desktop quickstart. Check it separately before release.
