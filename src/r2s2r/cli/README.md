# `src/r2s2r/cli/`

Unified command line `r2s2r <subcommand>`.

- **Module:** Command line, layer 5

## Purpose

One entry point for every module's commands.

## Put here

- Argument parsing and lazy dispatch to modules.

## Do not put here

- Business logic: it stays in the modules.

## Rules

- Importing the CLI must not import heavy dependencies; dispatch lazily.
- Wire tasks to engines here: look the task up in the registry, then pass its definition to the engine.

## Imports

- May import: every layer below 5, lazily.

## Status

`r2s2r --version` prints the project version. `r2s2r --help` lists the commands in the order of the loop.

| Stage | Command | Module here | Hands off to (imported lazily) |
|---|---|---|---|
| ① Real2Sim | `r2s2r piper plan\|check\|home\|board\|print-boards\|printed-boards\|run\|observe\|solve\|export-collect` | `piper.py` | `r2s2r.real2sim`, `r2s2r.hardware` |
| ① Real2Sim | `r2s2r world ur-snapshot\|robot\|object\|station\|register\|compose\|replay\|audit\|compare\|export\|run` | `world.py` | `r2s2r.real2sim` |
| ① Real2Sim | `r2s2r assets fetch\|verify\|convert` | `assets.py` | [Object package importer](../../../manifests/README.md#object-packages) |
| ① Real2Sim | `r2s2r world reconstruct` | `reconstruction.py` | [Single-asset authoring and engineering review](../../../docs/asset_reconstruction.md) |
| ② Collect | `r2s2r collect plan\|physics\|render\|finalize\|status\|clean` | `collect.py` | `r2s2r.tasks.registry` → `r2s2r.collect.pipeline` |
| ② Collect | `r2s2r dataset validate <dataset_dir>` | `dataset.py` | `r2s2r.datasets.inspect:validate_dataset` |
| ③ Train | `r2s2r train starvla view\|train\|export` | `train.py` | `r2s2r.train.starvla.cli:main` |
| ③′ Code-as-Policy | `r2s2r code-policy <command>` | `policy.py` | `r2s2r.code_policy.commands` |
| ④ Serve | `r2s2r serve starvla PACKAGE_DIR` | `serve.py` | `r2s2r.serve.starvla:main` |
| ④′ Evaluate | `r2s2r eval launch\|policy\|summary` | `eval.py` | `r2s2r.eval.run:main` |
| ⑤ Deploy | `r2s2r deploy check\|run ...` | `deploy.py` | `r2s2r.deploy.station.station_check:main`, `r2s2r.deploy.station.run:main` |

`assets fetch` and `assets verify` accept the same `--ids` or `--subset` selection. Each selection has its own versioned directory. See the [object package guide](../../../manifests/README.md#object-packages) for registered releases, explicit revisions and offline checks.

`assets convert` checks the original download and writes [MuJoCo objects](../../../manifests/README.md#convert-objects-to-mujoco) to a separate directory.

`assets`, `piper` and `world` print one JSON report per command. The other commands hand everything after their name, `--help` included, to their own parser and keep their own output; `dataset validate` prints the report of `validate_dataset` as JSON and exits 1 when the report has `ok`, `valid` or `passed` set to false. `collect plan` reads the task config, which imports Isaac Lab, and `collect physics` and `collect render` start the Isaac Sim app, so these three run in Isaac Lab's Python: `tools/collect/isaac.sh -m r2s2r.cli.collect physics --run runs/demo`. The same holds for `eval launch` and `eval policy` (`tools/collect/isaac.sh -m r2s2r.cli eval launch ...`); `eval summary` and `eval --help` need neither Isaac Sim nor torch. `world consumer-l1` runs outside it and names the run's task for the worker it starts (`r2s2r.tasks.registry.task_entry`). Run `r2s2r world product-harness --order ORDER --out NEW_RUN --isaac-python LAUNCHER` for one or more free tabletop products. The [product workflow](../real2sim/qc/product_harness.md) describes its inputs, gates, repair and release states.

V1.0: Other files here: `__init__.py`, `__main__.py` (the `r2s2r` command and its routing table `PASSTHROUGH`). Routing is covered by `tests/unit/cli/test_routing.py`, which replaces the lazy targets with fakes.

The phone workcell entry points are `piper urdf-audit`, `world photo-fit|photo-assets|photo-export|inspect-bundle|photo-inspect|consumer-source|bind-consumer|consumer-l1|episode-readback`, and [container support QC](../real2sim/qc/README.md#container-support). For individual reconstructed products, see [photo-atlas](../real2sim/assembly/README.md#registered-photos-on-a-fitted-surface) and [asset-surface and asset-motion](../real2sim/qc/README.md#product-contact-and-grip-checks). Each command accepts `--help`.
