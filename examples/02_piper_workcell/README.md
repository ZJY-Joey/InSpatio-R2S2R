# `examples/02_piper_workcell/`

## Purpose

Run dual-arm PiPER pick-and-place in MuJoCo, test the console in SIM mode or prepare a supervised robot trial.

The bundled models reflect the PiPER arms we used in our experiments. Other variants may differ slightly. Before a physical trial, review the [station setup](../../stations/piper_dual/setup.md) and [safety policy](../../.github/SECURITY.md), then [calibrate your station](../../skills/r2s2r-station-calibration/SKILL.md#workflow) with the URDF for your hardware.

## Put here

| Example | Use |
|---|---|
| [PiPER pick-and-place](code_policy_piper_retail/README.md#public-mujoco-example) | Build the MuJoCo workcell from the bundled USD files and test the controller on two public objects. |
| [Control channel](control_channel/README.md) | Query console status or send commands over ZeroMQ. |
| [Simulated policy](fake_policy/README.md) | Exercise the console in SIM mode with synthetic actions. |
| [Simulated critic](fake_critic/README.md) | Test the RL page with synthetic scores. |

Keep example scripts, configurations and checklists alongside their guides.

## Do not put here

Station hardware documentation belongs in [`stations/piper_dual/`](../../stations/piper_dual/README.md).

## Rules

Never skip staged release.

### Hardware release checks

Before releasing `pick_place_basket` for the dual-arm PiPER, someone outside the team must use only this documentation to reproduce a supervised pick-and-place trial and verify that the robot stops on a fault. Both checks must pass.

## Imports

Examples may import `r2s2r`. The package must never import examples.

## Status

For π0.5, see section 4 of the [station manual](../../stations/piper_dual/usage.md). The retail code policy is limited to supervised trials. See its [recorded results and limitations](code_policy_piper_retail/README.md#status).
