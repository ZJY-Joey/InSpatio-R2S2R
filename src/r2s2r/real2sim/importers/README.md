# `src/r2s2r/real2sim/importers/`

Importers from recommended external Real2Sim pipelines.

- **Module:** ① Build worlds (Real2Sim), layer 4

## Purpose

Converts the output of a recommended open-source reconstruction pipeline into the world package format.

## Put here

- One importer per supported pipeline, each with one validated example.
- Readers of what world assembly takes from outside this package: a station calibration, a robot description, a single-object USD asset.

## Do not put here

- Copies of external pipelines: link to them and pin a version instead.

## Rules

- State in the docs how far each recommended pipeline has been validated.

## Imports

- May import: Layers 1–3: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators`, `r2s2r.policies`.
- Must not import: Other stage modules (`r2s2r.collect`, `r2s2r.train`, `r2s2r.deploy`) and layer 5.
- Inside `r2s2r.real2sim`: the lowest sub-package; imports none of `calibration`, `capture`, `assembly` and `qc`.

## Status

The [robot description reader](robot_description.py) exposes link-local visual meshes for the single-arm static preview. The UR10e DAE visuals were checked against the corresponding STL bounds. See the [input and output conventions](../README.md#single-arm-ur-snapshot).

[`object_packages.py`](object_packages.py) verifies and stages [external object packages](../../../../manifests/README.md#object-packages). It reads the [release record](../../../../manifests/paper_objects.json) from the source tree when no explicit pins are supplied. Hugging Face and ModelScope have separate catalog hashes. Offline verification accepts either registered catalog and checks the selected packages and extracted files. V1.0 checks cover all 1,218 packages from a local mirror and selected IDs from both public hubs. Unit tests use synthetic packages and simulated hub downloads. Collection still requires the station asset manifest.

V1.0: the readers of world assembly's inputs; no reconstruction pipeline is chosen yet (then: one importer with one validated example). Other files here: `__init__.py`, `station_rig.py` (arm bases and cameras from the `calibration.json` of `r2s2r piper solve`, rigid model only and only for the robot description it was solved with; an older rig file as a compatibility entry), `robot_description.py` (an arm from its URDF and the station's simulation config: the joints between base and wrist link, the fingers below it, kinematics and finger collision geometry, without a robot's names in the code; validates mesh references and stages sanitized copies of problematic COLLADA files inside the import output folder without altering vendor sources before handing off to Isaac Sim's importer), `object_asset.py` (one object, one folder: the record `r2s2r.object_asset/v0` of a built-in or an external single-object USD, which is referenced and never rewritten).
