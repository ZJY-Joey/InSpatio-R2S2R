# Release notes

## V1.0

InSpatio-R2S2R connects workcell reconstruction, simulated demonstrations, policy training and real-robot deployment. The source archive includes the [technical report (PDF)](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/docs/InSpatio-R2S2R.pdf) and [citation metadata](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/CITATION.cff). After setup, `r2s2r --version` prints `r2s2r V1.0`.

### From simulation to the robot

- [Reconstruct an object](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/docs/asset_reconstruction.md) and check its geometry, materials and collisions. Follow the [collection guide](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/docs/collect/getting_started.md) to generate LeRobot v2.1 demonstrations in Isaac Sim.
- Fine-tune [π0.5 with StarVLA](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/src/r2s2r/train/starvla/README.md) on a local view of the LeRobot dataset, export a policy package and serve the package directory.
- Evaluate served policies in [Isaac Sim](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/src/r2s2r/eval/README.md). The [Object OOD protocol](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/src/r2s2r/eval/README.md#object-ood) uses `--first-draw` and separate runs for seeds 2026, 2027 and 2028. [Code-as-Policy](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/docs/code_policy/README.md) uses a separate MuJoCo evaluation flow.
- Review the [PiPER station setup](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/stations/piper_dual/setup.md) and [safety requirements](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/.github/SECURITY.md#safety-boundaries-for-real-robots) before supervised deployment.

### Resuming and reviewing simulation runs

- Give each seed and checkpoint its own `--out`. Resume and multi-shard runs require a server that reports `weights_sha256`. The bundled StarVLA server supplies it. If the checkpoint, selected layouts or inference settings change, start in a new directory.
- Run `r2s2r eval summary --out "$OUT"` with `OUT` set to an existing evaluation directory. Older records without an evaluation fingerprint can still be summarized. Use a fresh output directory to run them again.
- Check `complete`, `completed` and `expected` in `summary.json`. The [Markdown report](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/src/r2s2r/eval/README.md#result-privacy) identifies partial runs and omits launch commands, environment overrides and input paths. Review the remaining labels before sharing it. Keep raw logs, JSON records and episode files private.

### External inputs and redistribution

- Follow the [object package guide](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/manifests/README.md#object-packages) to fetch and verify individual IDs, the full catalog of 1,218 objects or the default paper subset (22 training and 10 simulation OOD objects). Keep these packages separate from the collection asset root (`R2S2R_ASSET_ROOT`).
- The [PiPER simulation workcell](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/stations/piper_dual/README.md#simulation-workcell) is included. Trained weights, recorded datasets and the separately installed [deployment and retail descriptions](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/manifests/README.md#reference-descriptions) remain outside the source archive. The public PiPER MuJoCo example builds the workcell from the included USD files and creates development layouts for downloaded objects. The [original retail experiment](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/examples/02_piper_workcell/code_policy_piper_retail/README.md) needs a separate model pack, product catalog and development layouts. Its sealed cases remain private.
- CaP `freeze` and `export-trial` bundles may contain referenced meshes and textures. Keep them in the authorized environment unless redistribution is permitted. [Textures](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/docs/collect/tools.md) marked `NOASSERTION` have no verified license.
- For [offline replay](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/docs/deploy/README.md#offline-replay), set `R2S2R_REPLAY_DATASET` to an authorized LeRobot v2.1 dataset.
- The StarVLA export command supports `--for-sharing` to prepare a review copy. Check the [export review instructions](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/src/r2s2r/train/starvla/README.md#preparing-an-export-for-external-review), [third-party terms](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/THIRD_PARTY.md) and [attributions](https://github.com/inspatio/InSpatio-R2S2R/blob/V1.0/NOTICE) before redistributing any package.
