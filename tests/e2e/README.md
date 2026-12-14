# `tests/e2e/`

End-to-end tests.

## Purpose

Exercise world building and product reconstruction through the public CLI using synthetic inputs.

## Put here

- Tests that combine several stages and verify the resulting artifacts.

## Do not put here

- Isolated unit checks go in [`tests/unit/`](../unit/). Keep external assets and generated outputs outside the checkout.

## Rules

- V1.0 uses the `isaac` marker for these tests. Run them on a configured host with `R2S2R_ISAAC_PYTHON` pointing to Isaac Sim’s Python launcher. The [local fast and MuJoCo checks](../README.md#rules) and PR CI exclude this suite.

## Imports

- Tests may import anything in `r2s2r`.

## Status

V1.0 covers five workflows.

- [World assembly](test_world_isaac.py) imports a synthetic robot, builds a world, audits it and renders it.
- [Reconstruction](test_reconstruction.py) follows a procedural carton through the approval steps.
- [Registered atlas](test_registered_atlas.py) checks a UV atlas and its appearance overlay.
- [Product harness](test_product_harness.py) checks a synthetic spool.
- [Product surface](test_product_surface.py) compares a mesh with a PhysX box collider.
