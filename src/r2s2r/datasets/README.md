# `src/r2s2r/datasets/`

LeRobot v2.1 reading and writing, plus the sidecar.

- **Module:** Shared, layer 2

## Purpose

One implementation of dataset I/O, used by data export (②), by teleoperation recording on the station (⑤) and by replay QC and world registration (①).

## Put here

- LeRobot v2.1 writers and readers.
- Sidecar read/write and validation.
- Round-trip helpers used by tests.

## Do not put here

- StarVLA-specific files (`meta/modality.json`, statistics caches, `.pkl`) → generated in a local view by `src/r2s2r/train/starvla/`.
- torch or any model code.

## Rules

- Timing: observation at frame t → action at row t → observation at frame t+1, with per-frame timestamps; record the actual rate in the sidecar when the control period does not divide the frame rate.
- One file per episode. Appearance variants link to their parent trajectory by dataset revision, episode and timestamp.
- Native and generated images are stored separately.

## Imports

- May import: `r2s2r.contracts`.
- Must not import: torch, or anything above layer 2.

## Status

V1.0: Other files here: `__init__.py`, `storage.py` (LeRobot v2.1 channel names, episode paths and JSON metadata writing), `episode_log.py` (a recorded episode as replay QC reads it: a LeRobot v2.1 dataset, or its native streams), `schema.py` (keys, shapes, units and paths of the dual-arm PiPER datasets that `r2s2r.collect` writes), `writer.py` (H.264 videos, Parquet, statistics and `meta/`; numpy at import, pyarrow and imageio-ffmpeg inside functions), `inspect.py` (`validate_dataset(dataset_dir)`: a self-consistency check of any LeRobot v2.1 dataset through `r2s2r.contracts.dataset`, and a contact sheet: `python -m r2s2r.datasets.inspect DATASET [--sheet JPG]`). `schema.py`, `writer.py` and `inspect.py` came from the collection stage; the writer does not write `meta/modality.json`.
