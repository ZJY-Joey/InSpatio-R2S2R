# `src/r2s2r/deploy/runtime/utils/`

Stateless helpers of the station runtime.

- **Module:** ⑤ Deploy (Sim2Real), layer 4

## Purpose

Small helpers without session state: rotation math, image resizing, LeRobot v2 dataset reading, output paths, dataset upload, SSH port forwarding, and the msgpack encoding of numpy arrays that the policy, critic and ZMQ clients speak.

## Put here

- `images.py`, `lerobot.py`, `paths.py`, `dataset_upload.py`, `sftp_upload.py`, `ssh_forward.py`, `smooth_dataset.py`, `quality_dataset.py`.

## Do not put here

- Anything that keeps state between calls.
- Rotation math and the msgpack encoding of numpy arrays → `src/r2s2r/deploy/core/` (`math.py`, `msgpack_numpy.py`).

## Rules

- No stored credentials: uploads use the station's own SSH configuration.

## Imports

- May import: `r2s2r.deploy.core`, `r2s2r.deploy.runtime.config`, `r2s2r.deploy.runtime.registry`, `r2s2r.deploy.runtime.conversion`.
- Must not import: torch, `r2s2r.policies`, `r2s2r.serve`.

## Status

V1.0: adapted from an upstream project (see `third_party.yaml`).
