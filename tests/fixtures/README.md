# `tests/fixtures/`

Tiny test data.

## Purpose

Small, versioned samples for round-trip and regression tests.

## Put here

- Small synthetic examples for regression tests. The [metadata contract tests](../unit/contracts/test_contracts.py) and [replay fixture](../unit/conftest.py) generate their LeRobot v2.1 inputs in temporary directories.
- `code_policy_dual_arm/`: a procedural dual-arm pick-into-bin task (contract, backend, policy, generated meshes) for the end-to-end tests of the code-policy harness.

## Do not put here

- `.pkl` files, ever.
- Recorded episodes, camera footage or metadata from a real collection session.
- Anything large: fixtures stay tiny.

## Rules

- For the release gate, export a synthetic episode, read one batch with public StarVLA and compare the dual-arm order, timestamps and action values with the expected values.

## Imports

- Not applicable: this directory holds no Python code.

## Status

V1.0: The procedural task in `code_policy_dual_arm/` exercises the code-policy harness.
`piper_like_d435.urdf` contains joint frames rounded from the vendor description for kinematics,
tour and calibration tests. It has no meshes.
`two_finger_arm.urdf` uses primitive shapes for world-assembly tests, including the import into Isaac Sim.

`instanced_hand.usda` provides nested palm and finger mesh instances for the collect exporter regression.
