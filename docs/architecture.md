# Architecture

The five stages exchange calibrated assets, LeRobot episodes, policy packages and action messages. On a desktop, the Code-as-Policy branch can be exercised independently. From the repository root with uv installed:

```sh
uv venv --python 3.12 && . .venv/bin/activate
uv pip install -e ".[mujoco]" -c requirements/desktop.txt
task_dir="$(mktemp -d)" && cp -R examples/01_desktop_quickstart/code_policy_6dof/. "$task_dir/" && r2s2r code-policy validate "$task_dir"
```

The reference task and policy are bundled. Continue with the [desktop MuJoCo evaluation](../README.md#desktop-quickstart). The [directory conventions](../skills/r2s2r-directory-conventions/SKILL.md) describe code ownership. [Import Linter](../pyproject.toml) enforces the dependency boundaries.

## Runtime workflow

```text
① Real2Sim        ② Collect & Dataset       ③ Train             ④ Serve           ⑤ Deploy
measure + build → simulate and validate  → train and export  → GPU endpoint  → station runtime
  world bundle      LeRobot v2.1             card + weights       actions          robot logs

③′ Code-as-Policy    contract → MuJoCo evaluation → sealed gate → frozen policy
④′ Evaluate (sim)    layouts (collect plan + physics) → served policy closed-loop in Isaac Lab → report
```

| Machine role | Top-level packages | Extra or environment | Reference Python | CLI |
|---|---|---|---|---|
| Desktop / world building | `code_policy`, `real2sim` | `mujoco` for a procedural task; `real2sim` for solving and world building | 3.12 | `r2s2r code-policy`, `r2s2r piper`, `r2s2r world`, `r2s2r assets` |
| Simulation host | `collect`, `simulators`, `datasets`, `eval` | Isaac Sim 6.2 / Isaac Lab 3.0, collection dependencies | 3.12 | `r2s2r collect`, `r2s2r dataset validate`, `r2s2r eval` |
| Model GPU | `train`, `policies`, `serve` | StarVLA upstream environment | 3.10 | `r2s2r train starvla`, `r2s2r serve starvla PACKAGE_DIR` |
| Robot station | `deploy`, `hardware` | `runtime,piper` and ROS 2 Jazzy; no torch | 3.12 | `r2s2r deploy {check,run}` |

The core package and its StarVLA integration support Python ≥ 3.10. StarVLA training, export and eager serving share the `piper_dual_qpos_20hz_h30` recipe (20 Hz, 30-step chunks). The station's StarVLA protocol client accepts other rates and chunk lengths when configured for a compatible server and checkpoint. [Installation by role](../README.md#choose-your-machine-role).

| Capability | V1.0 requirements |
|---|---|
| Six-joint example, MuJoCo development and sealed gates | Runs from the source checkout with the desktop extra |
| [Single-asset reconstruction](asset_reconstruction.md) | Source measurements and an approved design board bind Blender authoring and native simulation evidence to one product revision. |
| World building and expert collection | Provide station measurements and compatible assets. Physics and rendering require an Isaac Sim host |
| Learned policies and station deployment | Provide data or weights and a compatible GPU environment. Live control requires configured hardware and operator supervision |
| Closed-loop evaluation of a served policy in the collection simulation (`r2s2r eval`) | An Isaac Sim host with the collection assets, a policy package and its server environment; results are simulated |
| Automated staged release, cross-world evaluation, gap diagnosis and RL | Roadmap |

## Import boundaries

| Dependency group (from lowest to highest) | Packages | Allowed project dependencies |
|---|---|---|
| Contracts | `contracts` | None |
| Dataset I/O | `datasets` | Contracts |
| Simulator, model and driver libraries | `simulators`, `policies`, `hardware` | Contracts and dataset I/O; siblings are independent |
| Stage engines | `real2sim`, `collect`, `train`, `serve`, `deploy`, `code_policy` | Lower groups; all six engines are independent |
| Task, evaluation and CLI wiring | `tasks`, then `eval`, then `cli` | Lower groups; CLI selects tasks and passes them to engines; `eval` runs a served policy in a collection task through the station client |

For example, `r2s2r collect plan --task pick_place_basket_train` looks up the task in `r2s2r.tasks.registry` and hands its definition to the collection pipeline. CLI dispatch imports the selected backend lazily. Simulator task configurations and planner modules load their dependencies in the roles that run them.

### Subpackages

Arrows run from lower to higher dependency levels. Packages separated by a slash share a level.

| Package | Layers |
|---|---|
| `r2s2r.real2sim` | `importers` → `calibration` / `capture` → `assembly` → `qc` |
| `r2s2r.collect` | `experts` → `pipeline` → `acceptance` |
| `r2s2r.collect.experts` | `context` / `motion` → `planning` → `skills` / `adapters` |
| `r2s2r.simulators.isaac` | `common` → `assets` → `base_cfg` |
| `r2s2r.deploy` | `core` → `robots` → `runtime` → `ui` → `station` |

The station contract covers the entire `r2s2r.deploy` and `r2s2r.hardware` trees. It forbids imports of `torch`, `r2s2r.policies`, `r2s2r.train`, `r2s2r.serve`, `r2s2r.code_policy` and `r2s2r.eval`. Station clients exchange messages with the model server. The PiPER code-policy bridge remains in [deploy/robots/piper/](../src/r2s2r/deploy/robots/piper/).

## The contracts in `src/r2s2r/contracts`

The conventions define seven contract objects (robot package, task spec, world package, dataset, policy package, evaluation record, failure record). Four of them have typed models today (pydantic v2, `extra="allow"`, so the `v0` files written today validate unchanged):

| Module | Object | Schema ids / files |
|---|---|---|
| `station.py` | Station and its calibration | `r2s2r.piper_dual_station/v0`, `r2s2r.piper_station_calibration/v0`, `r2s2r.station_simulation/v0` |
| `world.py` | World station layer and object assets | `r2s2r.world_station/v0`, `r2s2r.object_asset/v0` |
| `dataset.py` | LeRobot v2.1 metadata and sidecar | `info.json`, `episodes.jsonl`, `tasks.jsonl`; sidecar `alignment.json` (draft) |
| `policy.py` | Policy package card | `PolicyCard`: policy type, model id, weights and sha256, observation/action dimensions, control rate |

`collect_assets.py` holds the Stage-1 to Stage-2 hand-off schemas for collection assets (`inspatio.assets/v2`, `inspatio.mounts/v1`, `kinematics/robot.json`). Every object carries a version, a source and its parents; each transform has one owner; observation t → action t → observation t+1 with per-frame timestamps; splits are made by whole scene, object and placement. Details: [`src/r2s2r/contracts/README.md`](../src/r2s2r/contracts/README.md).

## Policy code by responsibility

| Package | Responsibility |
|---|---|
| `r2s2r.policies.<framework>` | Model, observation/action mapping and package format |
| `r2s2r.train.<framework>` | Data preparation, training and package export |
| `r2s2r.serve.<framework>` | Load an exported package and handle policy requests |
| `r2s2r.deploy.runtime.policy_client` | Construct observations and consume returned actions on the station |
| `r2s2r.eval` | Run a served policy closed-loop in a collection task, through the station client and model file |

`r2s2r train starvla` provides `view`, `train` and `export`. Run `r2s2r serve starvla PACKAGE_DIR` to serve the exported policy. [StarVLA integration](../src/r2s2r/train/starvla/README.md).

Code-as-Policy uses interfaces and primitives in `r2s2r.policies.code_policy`. The MuJoCo evaluator, gates, freezing and transports live in `r2s2r.code_policy`. [Code-as-Policy guide](code_policy/README.md).
