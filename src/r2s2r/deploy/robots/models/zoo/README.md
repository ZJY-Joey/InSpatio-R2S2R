# `src/r2s2r/deploy/robots/models/zoo/`

One folder per robot model.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Each folder registers one `Robot` subclass. The real robot descriptions and meshes are
installed locally. The code resolves the URDFs under each model's `assets/` directory.

## Put here

- `<robot>/__init__.py` with the `Robot` subclass, plus notices and configuration in `<robot>/assets/`.

## Do not put here

- Hardware drivers → `src/r2s2r/deploy/robots/<robot>/`.
- Reference URDFs or meshes in git.

## Rules

- Only the PiPER model is verified on a real robot in this repository; the other models are carried over unverified.
- Register every URDF source and license in `third_party.yaml`.
- Keep the SHA-256 and repository-relative path of each reference URDF in
  [the reference manifest](../../../../../../manifests/reference_assets.sha256).

The `robots` group contains both PiPER URDFs and the UR5e URDF. Keep the manifest paths
under the source directory and run these commands from the checkout root.

```sh
python tools/reference_assets.py install --source /path/to/reference-root --group robots
python tools/reference_assets.py check --group robots
```

The unit tests use generated arms on a clean checkout. After installation, rerun
`python -m pytest tests/unit/deploy/config/test_robot_visualization.py tests/unit/deploy/ik/test_solver.py`
in the development environment to exercise the installed PiPER models as well.

## Imports

- May import: `r2s2r.deploy.robots.models`, `r2s2r.deploy.robots.registry`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
