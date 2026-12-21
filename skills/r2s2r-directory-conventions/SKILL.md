---
name: r2s2r-directory-conventions
description: Canonical directory, naming, dependency, artifact and CI conventions of the InSpatio-R2S2R repository. Use before adding, moving, renaming, deleting or reviewing any file in this repository; whenever you write or change code, because a change counts as done only when CI passes; when deciding where code, configs, tests, docs or data references belong; when an import crosses package boundaries; when naming task families, registered configurations, artifacts or result files; and when changing the repository layout.
---

# R2S2R directory conventions

> **This file is canonical.** It defines where everything in this repository goes, how things are named, and how the parts may depend on each other. `README.md` only summarizes it, and each directory's `README.md` repeats its local slice. If anything disagrees with this file, this file wins: fix the other file in the same change, or change this file first through the layout-change procedure in §10.

**Repository state:** The package provides five public stages and a code-policy path. [Architecture](../../docs/architecture.md) lists their entry points, dependencies, required equipment and published results.

## Contents

1. [Golden rules](#1-golden-rules)
2. [Procedure for every change](#2-procedure-for-every-change)
3. [Canonical layout](#3-canonical-layout)
4. [Where does it go?](#4-where-does-it-go)
5. [Decision tree](#5-decision-tree)
6. [Dependency rules](#6-dependency-rules)
7. [Artifacts and data](#7-artifacts-and-data)
8. [Naming](#8-naming)
9. [Collaboration](#9-collaboration)
10. [Changing the layout](#10-changing-the-layout)
11. [Checklist before you commit](#11-checklist-before-you-commit)
12. [Common mistakes](#12-common-mistakes)
13. [Worked examples](#13-worked-examples)
14. [Upstream notes](#14-upstream-notes)
15. [Glossary](#15-glossary)

## 1. Golden rules

1. **Every file has exactly one home**, defined in §3–§5. If you cannot find it, stop and ask. Never invent a new directory to make a file fit.
2. **Dependencies point down.** Five layers (§6). The six peer stage packages (`real2sim`, `collect`, `train`, `serve`, `deploy`, `code_policy`) never import each other or `r2s2r.tasks`; they exchange contract objects on disk.
3. **Tasks are wired to engines only in layer 5** (`r2s2r.tasks`, `r2s2r.eval`, `r2s2r.cli`). Engines receive task definitions as arguments.
4. **Station dependencies.** The `deploy` and `hardware` packages follow the forbidden imports in §6.2.
5. **Engines are task-agnostic.** Everything that only makes sense for one task lives in `src/r2s2r/tasks/<task_id>/`.
6. **Keep large artifacts outside Git.** Datasets, weights, world packages, videos and mesh packs live on Hugging Face / ModelScope and are registered in `manifests/`. See §7 for the reviewed PiPER workcell and technical report exceptions.
7. **No pickle** in anything we serve or publish; weights are safetensors.
8. **Keep the repository suitable for public distribution.** Never commit internal paths, host names, IP addresses, accounts, credentials, customer material, personal data, unreleased model names or proprietary code.
9. **CI decides when a change is done.** A change is finished only when every CI job passes on its pull request. Run the same checks before you push, say which ones you could not run, and never weaken a check to get a green run (§9.5).

## 2. Procedure for every change

1. **Classify** the change with the lookup table (§4). If no row fits, walk the decision tree (§5).
2. **Read the target directory's `README.md`.** Its *Do not put here*, *Rules* and *Imports* sections are binding.
3. **Check every new import** against §6.
4. **Keep artifacts out of git** (§7): upload, then register in `manifests/`.
5. **Name things** as in §8.
6. **Run the checklist** in §11 and the checks in `.github/CONTRIBUTING.md` before you commit. CI runs the subset listed in §9.4.
7. **Push to a branch and open a pull request**, then wait until every CI job passes. If one fails, follow §9.5.

If a step fails or is ambiguous, stop and ask the owner of the area (§9.1).

## 3. Canonical layout

Tags: `[V1.0]` must exist in the first release · `[doc]` README only for now · `[planned]` not created yet.
Every project directory (everything except hidden configuration folders such as `.github/`) has a `README.md` with the same six sections: *Purpose*, *Put here*, *Do not put here*, *Rules*, *Imports*, *Status*. A new project directory gets one too. Resource directories (`configs/`, `static/`, `assets/` and everything below them) hold files that code reads, not modules: they need no README, no `__init__.py` and no package-style name.

```text
InSpatio-R2S2R/
├── README.md                         [V1.0]    project overview and quickstart
├── CITATION.cff                      [V1.0]    citation metadata for the software and technical report
├── AGENTS.md                         [V1.0]    hard rules for coding agents
├── .gitignore                        [V1.0]    keeps weights, datasets, media and pickles out of git
├── skills/                           [V1.0]    portable workflows indexed by README.md
│   ├── r2s2r-directory-conventions/  [V1.0]    this skill (canonical conventions)
│   ├── r2s2r-setup-and-deploy/       [V1.0]    role setup, software probes and station acceptance
│   ├── r2s2r-code-policy-forge/      [V1.0]    code-policy workflow with rules and Sim2Real reference playbooks
│   ├── r2s2r-station-calibration/    [V1.0]    station calibration workflow and recording format
│   └── r2s2r-world-building/         [V1.0]    world assembly, RGB registration, replay QC
├── LICENSE                           [V1.0]    code license: Apache-2.0
├── NOTICE                            [V1.0]    Apache-2.0 attribution and modification notices
├── CHANGELOG.md                      [V1.0]    release notes and upgrade instructions
├── THIRD_PARTY.md  third_party.yaml  [V1.0]    third-party registry; the yaml is the source, checked in CI
├── pyproject.toml                    [V1.0]    distribution `inspatio-r2s2r`, package `r2s2r`; role extras, Import Linter, Ruff and pytest settings
├── .pre-commit-config.yaml           [V1.0]    local hooks: format, lint, repository checks
├── .editorconfig  .gitattributes     [V1.0]    editor settings and line endings
├── .github/                          [V1.0]    PR template, CODEOWNERS template, Dependabot
│   ├── SECURITY.md                   [V1.0]    security policy and robot safety
│   ├── CONTRIBUTING.md               [V1.0]    contribution and release guide
│   └── workflows/                    [V1.0]    CI (ci.yml) and release (release.yml)
├── src/r2s2r/                        [V1.0]    the only Python package
│   ├── contracts/                    [V1.0]    layer 1: schemas, versions, validation of the 7 contract objects
│   ├── datasets/                     [V1.0]    layer 2: LeRobot v2.1 + sidecar I/O
│   ├── simulators/                   [V1.0]    layer 3: shared simulator layer
│   │   └── isaac/                    [V1.0]    Isaac Lab base classes, world loading
│   ├── hardware/                     [V1.0]    layer 3: device I/O shared by the stages (arm interface; piper/ros2/ station node, piper/direct/ drivers)
│   ├── policies/                     [V1.0]    layer 3: policy packages, obs/action mapping, normalization, offline inference
│   │   ├── starvla/                  [V1.0]    StarVLA data configuration and policy package format
│   │   └── code_policy/              [V1.0]    code-as-policy: policy interfaces, zero-privilege audit, classical RGB-D primitives (no torch)
│   ├── real2sim/                     [V1.0]    layer 4, ① build worlds
│   │   ├── capture/                  [V1.0]    calibration tours on the station and their recordings
│   │   ├── calibration/              [V1.0]    cameras, hand-eye, joint offsets, latency and gains
│   │   ├── qc/                       [V1.0]    world QC: projection, collision, asset acceptance, replay
│   │   ├── assembly/                 [V1.0]    world packages, station binding, pre-checks
│   │   └── importers/                [V1.0]    readers of external inputs; importers from recommended external pipelines
│   ├── collect/                      [V1.0]    layer 4, ② simulation and data
│   │   ├── experts/                  [V1.0]    expert sampling framework
│   │   ├── pipeline/                 [V1.0]    plan, physics, render, finalize
│   │   └── acceptance/               [V1.0]    live acceptance probe of a delivered world
│   ├── train/                        [V1.0]    layer 4, ③ train policies
│   │   └── starvla/                  [V1.0]    StarVLA training entry and dataset view
│   │       └── configs/              [V1.0]    training config templates of the built-in recipe (resource folder)
│   ├── code_policy/                  [V1.0]    ③′ task contracts, MuJoCo evaluation, frozen bundles, supervised worker
│   ├── serve/                        [V1.0]    ④ GPU inference for StarVLA packages
│   ├── deploy/                       [V1.0]    ⑤ robot station
│   │   ├── core/                     shared station config, registry and wire format
│   │   ├── robots/                   robot models and robot-specific station adapters
│   │   ├── runtime/                  clients, transports, inference strategies, recording and conversion
│   │   ├── ui/                       station console
│   │   └── station/                  station startup and checks
│   ├── tasks/                        [V1.0]    layer 5: one package per task family
│   │   ├── registry.py               [V1.0]    registered names → Isaac Lab configuration classes
│   │   ├── pick_place_basket/        [V1.0]    single-object pick-and-place into a basket
│   │   └── ur10e_insertion/          [pilot]   standalone Isaac Sim 5.1 insertion and audit
│   ├── eval/                         [V1.0]    layer 5, above tasks: closed-loop policy evaluation in the collection simulation
│   │   ├── policies/                 [V1.0]    policy adapters (station client of a policy server)
│   │   └── configs/                  [V1.0]    model config templates (resource folder)
│   └── cli/                          [V1.0]    layer 5: `r2s2r <subcommand>`: piper, world, assets, collect, dataset, train, code-policy, serve, eval, deploy
├── examples/                         [V1.0]    onboarding, one folder per runnable level
│   ├── 01_desktop_quickstart/        [V1.0]    level 1: laptop, no Isaac, no robot
│   └── 02_piper_workcell/            [V1.0]    level 2: PiPER simulation and deployment
├── manifests/                        [V1.0]    external artifact index and dataset mirror conventions
├── stations/                         [V1.0]    reference stations
│   └── piper_dual/                   [V1.0]    PiPER setup, configuration, operating manual and reviewed simulation assets
├── requirements/                     [V1.0]    verified dependency constraints per machine role, pinned upstreams
├── docs/                             [V1.0]    architecture (architecture.md), contracts, safety, extension guides
│   ├── InSpatio-R2S2R.pdf            [V1.0]    technical report
│   ├── demos.md                      [V1.0]    additional real-robot and simulation demos
│   ├── assets/                       [V1.0]    images used by README and docs
│   ├── collect/                      [V1.0]    guides and known limitations for simulation data collection
│   ├── deploy/                       [V1.0]    guides to the station software
│   └── code_policy/                  [V1.0]    code-as-policy guide: input specification, starter prompts, CLI and model guide
├── tools/                            [V1.0]    repo_checks.py: layout, hygiene, links, third party; upstreams.py: pinned upstreams; image/: the container image; collect/: Isaac Lab launcher and asset fetcher for collection
└── tests/                            [V1.0]
    ├── unit/                         [V1.0]    fast and MuJoCo tests mirroring src/r2s2r/
    ├── e2e/                          [V1.0]    world and product CLI workflows (isaac marker)
    └── fixtures/                     [V1.0]    small synthetic fixtures
```

**Never created:** `agents/`, `docker/`, `environments/` (ambiguous with simulation environments), a top-level `qc/`, `benchmarks/`, interface stubs for generative backends or appearance augmentation, `ROADMAP.md`.

## 4. Where does it go?

| You are adding… | Put it in | Notes |
|---|---|---|
| A field or a new version of a contract object | `src/r2s2r/contracts/` | Bump the schema version; keep older versions readable (§9.3) |
| LeRobot v2.1 or sidecar read/write code | `src/r2s2r/datasets/` | No torch |
| A simulator loader, a base environment, shared observation/action terms | `src/r2s2r/simulators/isaac/` (a MuJoCo loader would get `simulators/mujoco/`, not created yet) | Task-specific environments go in the task folder |
| Policy-package loading, observation/action mapping, normalization, offline inference | `src/r2s2r/policies/` | Never imported by station code |
| A calibration solver (cameras, hand-eye, joint offsets, latency, gains) | `src/r2s2r/real2sim/calibration/` | Reads recordings; never moves the robot |
| Moving the robot through calibration poses and recording | `src/r2s2r/real2sim/capture/` | Drives arms through `r2s2r.hardware` only; no torch |
| A world QC check | `src/r2s2r/real2sim/qc/` | Results go into the world package |
| World assembly, station binding, pre-checks | `src/r2s2r/real2sim/assembly/` | |
| An importer from an external Real2Sim pipeline | `src/r2s2r/real2sim/importers/` | Link and pin the pipeline; never copy it |
| Expert framework (planner, scripted policy interfaces) | `src/r2s2r/collect/experts/` | The task's own expert goes in `tasks/<task_id>/expert.py` |
| A domain randomizer | `src/r2s2r/simulators/isaac/common/` | Ranges go in the task's config (`task_cfg.py`) |
| A dataset check | `src/r2s2r/datasets/` (`inspect.py`) | |
| Dataset export logic | `src/r2s2r/datasets/` | |
| StarVLA integration code | `src/r2s2r/train/starvla/` | Pin the StarVLA commit in `requirements/` |
| A StarVLA training config | A template in `src/r2s2r/train/starvla/configs/`, named `<policy>_<data recipe>.yaml`; configs naming local paths stay outside the repository | Nothing task-specific; portable placeholders only (`<RUN_NAME>`) |
| Policy-service messages | The policy-specific client in `deploy/runtime/policy_client/` and its peer in `serve/` | Exercise both implementations against the same wire messages |
| GPU inference service | `src/r2s2r/serve/` | WebSocket + msgpack; never pickle |
| Station execution, admission, protection, staged release, logging, teleoperation recording | `src/r2s2r/deploy/runtime/` | No torch |
| A robot driver | `src/r2s2r/hardware/<robot>/` | Calibration results go to `stations/` or `manifests/` |
| A robot model (structure, kinematics, URDF) | `src/r2s2r/deploy/robots/models/zoo/<robot>/` | Meshes are fetched, not committed; register the source in `third_party.yaml` |
| A transport backend, an inference strategy, a policy or critic client | `runtime/transport/`, `runtime/strategy/`, `runtime/policy_client/`, `runtime/critic_client/` under `src/r2s2r/deploy/` | Registers itself on import; no torch |
| A runtime configuration (defaults, robot, station, model endpoint) | `src/r2s2r/deploy/runtime/configs/` | `.py` files with `_base_` inheritance; machine-local values go in `*.local.py`, which git ignores |
| A deployment UI feature | `src/r2s2r/deploy/ui/` | Sends requests to the runtime only |
| A code-policy interface or reusable primitive (perception, kinematics, planning, execution) | `src/r2s2r/policies/code_policy/` | No torch; MuJoCo imported lazily |
| Code-policy evaluation, gate, freeze, hardware worker or transport | `src/r2s2r/code_policy/` | May import `r2s2r.policies`; never imported by station code |
| A code-policy task (contract, backend, policy) | The user's own task directory, outside this repository (`r2s2r code-policy init`) | Only the quickstart example, the PiPER station example (`examples/02_piper_workcell/code_policy_piper_retail/`) and a test fixture live in the repository |
| Closed-loop evaluation of a served policy in the collection simulation (runner, policy adapter, model config, experiment record) | `src/r2s2r/eval/` | Layer 5 above `tasks`; reuses the task and `r2s2r.collect.pipeline`, reaches the policy through the station client of `r2s2r.deploy.runtime`. Diagnosis code: nowhere yet, ask first |
| A model config for `r2s2r eval` | A template in `src/r2s2r/eval/configs/`; configs naming local packages or datasets stay outside the repository | Portable placeholders only (`<PACKAGE_DIR>`) |
| UR10e insertion pilot | `src/r2s2r/tasks/ur10e_insertion/` | See the [separate simulation workflow](../../src/r2s2r/tasks/ur10e_insertion/README.md). Keep station inputs outside the checkout. |
| A new task family | `src/r2s2r/tasks/<task_id>/` | Follow the [task guide](../../src/r2s2r/tasks/README.md#add-a-task-or-variant) and §8 |
| A variant of a task | A configuration class in the family’s `task_cfg.py` | Give it a unique registered name |
| The task registry or other task-to-engine wiring | `src/r2s2r/tasks/` or `src/r2s2r/cli/` | Layer 5 only |
| A command-line subcommand | `src/r2s2r/cli/` | Dispatch only; logic stays in the modules |
| A runnable tutorial | `examples/01_desktop_quickstart/` or `examples/02_piper_workcell/` | Number runnable examples consecutively |
| A world, dataset, policy, video or large asset | [External artifact index](../../manifests/README.md) and storage on the appropriate hub | One dataset repository per mirror for objects and trajectories (`7 and `8) |
| Reference station documents (BOM, calibration procedure, configuration) | `stations/<station>/` | |
| A robot package (description files, calibration results, controller parameters) | `stations/<station>/` or `manifests/` | In git only if the license allows redistribution |
| Dependency pins for a machine role | `requirements/<role>.txt`; upstream commits in `requirements/upstreams.yaml`, our unmerged changes to them in `requirements/patches/` | Only versions that passed the checks |
| Architecture, contract, safety or extension documentation | `docs/` | |
| Images for README or docs | `docs/assets/` | Prefer SVG; keep files small |
| Real-robot results | `docs/results/<release>/` | File names in §8 |
| Developer or release tooling | `tools/` | No stored credentials |
| Fast tests | `tests/unit/<pkg>/test_<module>.py` | Marker `fast` or `mujoco` |
| End-to-end tests | `tests/e2e/` | Mark `isaac`, `gpu` or `real` when needed |
| Test data | `tests/fixtures/` | Tiny; never `.pkl` |
| A rule or skill for coding agents | `AGENTS.md` or `skills/<skill>/` | Keep them consistent with this file |
| CI, lint, layer or test configuration | Root files: `pyproject.toml`, `.pre-commit-config.yaml`, `.github/` | Integration owner only |
| Anything else | Stop and ask | Never add a top-level directory on your own |

## 5. Decision tree

Ask in order. The first "yes" decides.

1. Is it a dataset, weights, a world package, a video, a mesh or texture pack, or another large binary? → Store it outside Git and register it in `manifests/`. Use the shared dataset mirrors for object packages and LeRobot trajectories (`8).
2. Is it specific to one task family? → `src/r2s2r/tasks/<task_id>/`. Keep variants in the same package. The UR10e pilot keeps its standalone Isaac Sim 5.1 worker and expert together in that family.
3. Does it connect tasks to engines (registry)? → `src/r2s2r/tasks/` or `src/r2s2r/cli/`. Does it run a policy closed-loop in a collection task to measure it? → `src/r2s2r/eval/`.
4. Is it about one robot model or one station? Driver code → `src/r2s2r/hardware/<robot>/`. Robot models (URDF, kinematics) → `src/r2s2r/deploy/robots/models/zoo/<robot>/`. Calibration results, BOM → `stations/<station>/`.
5. Does it run on the station PC during deployment or calibration capture? → `src/r2s2r/deploy/runtime/` (UI: `src/r2s2r/deploy/ui/`). No torch.
6. Does it define a contract object, its schema or its version? → `src/r2s2r/contracts/`.
7. Does it read or write LeRobot v2.1 data or the sidecar? → `src/r2s2r/datasets/`.
8. Does it load a simulator or a world into a simulator, or define a base environment? → `src/r2s2r/simulators/isaac/`.
9. Does it load, map, normalize or run a policy package outside a training loop? → `src/r2s2r/policies/`. Is it an interface or a reusable primitive for policies written as plain Python (code-as-policy)? → `src/r2s2r/policies/code_policy/`.
10. Which stage is it part of? Calibrating stations, building or checking worlds → `src/r2s2r/real2sim/`. Generating or checking data → `src/r2s2r/collect/`. Training → `src/r2s2r/train/`. Serving a policy → `src/r2s2r/serve/`. Evaluating, gating or freezing a code policy in MuJoCo, or running a frozen one on a robot → `src/r2s2r/code_policy/` (hardware transports in its `transports/`). A code-policy task itself (contract, backend, policy) stays in the user's task directory outside this repository.
11. Is it a CLI entry (`src/r2s2r/cli/`), a tutorial (`examples/`), tooling (`tools/`), dependency pins (`requirements/`), a test (`tests/`) or documentation (`docs/`)?
12. Does it describe a workflow for a coding agent? Put shared rules in `AGENTS.md` and the workflow in `skills/r2s2r-<topic>/SKILL.md`. Link the entry from the skills index.
13. None of the above → stop and ask. Do not create a directory.

## 6. Dependency rules

### 6.1 Layers

| Layer | Packages | May import from `r2s2r` |
|---|---|---|
| 1 | `contracts` | nothing |
| 2 | `datasets` | `contracts` |
| 3 | `simulators`, `policies`, `hardware` | `contracts`, `datasets` |
| 4 | `real2sim`, `collect`, `train`, `serve`, `deploy`, `code_policy` | layers 1–3; **never each other, never `tasks`** |
| 5 | `tasks`, then `eval`, then `cli` | everything above; `tasks` never imports `eval` or `cli`; `eval` never imports `cli` |

`simulators` and `policies` do not import each other. Inside `deploy`, the station side is layered from lower to higher: `core` (registry base, config loading, math, the ZMQ wire format) → `robots` → `runtime` → `ui` → `station` (the entry points `run` and `station_check`). Inside `real2sim`, the sub-packages are layers as well, from lower to higher: `importers` → `calibration` | `capture` → `assembly` → `qc`. `calibration` and `capture` do not import each other, and a new sub-package of `real2sim` is added to that contract before code goes into it. Inside `collect`: `experts` → `pipeline` → `acceptance`, and inside `collect.experts`: `context` | `motion` → `planning` → `skills` | `adapters`. Inside `simulators.isaac`: `common` → `assets` → `base_cfg`.

### 6.2 Forbidden imports

| Code in | Must not import |
|---|---|
| Any layer | A higher layer |
| `real2sim`, `collect`, `train`, `serve`, `deploy`, `code_policy` | Each other, and `r2s2r.tasks` |
| `deploy`, `hardware` | `torch`, `r2s2r.policies`, `r2s2r.train`, `r2s2r.serve`, `r2s2r.code_policy`, `r2s2r.eval` |
| `contracts`, `datasets` | `torch` or any simulator |
| `real2sim.calibration`, `real2sim.qc` | `r2s2r.deploy` (they read recordings and logs instead) |
| `r2s2r` (any) | `tools`, `tests`, `examples` |

### 6.3 Heavy dependencies

Import Isaac, MuJoCo, torch, StarVLA and robot SDKs **lazily**, inside the function or module that needs them, so that importing a package never requires them. The exception is code that runs only in Isaac Sim's Python (Isaac Lab configs and MDP terms, the experts' planners, the simulation steps of `r2s2r.collect`): it imports Isaac Lab, torch, warp or pinocchio at the top and is listed in `ISAAC_AT_IMPORT` in `tests/unit/test_imports.py`; other code imports it only inside functions. Role extras defined in `pyproject.toml`: `mujoco`, `real2sim`, `runtime`, `piper`, `capture`, `dev`.

### 6.4 How stages exchange data

Stages never call each other. Each one reads and writes contract objects (§15) on disk or in a manifest-registered repository:

```text
deploy.runtime ──calibration recordings──▶ real2sim.calibration ──robot package, station layer──┐
                                                                                                ▼
                                          real2sim (qc, assembly) ──world package──▶ collect ──dataset──▶ train ──policy package──▶ deploy
     ▲                                                                                                                                  │
     └─────────────────────────────── real-robot logs (LeRobot v2.1) for replay QC and system identification ◀──────────────────────────┘
```

If two stages need to share code, the code belongs in layer 1–3. If they need to share data, it belongs in a contract object.

### 6.5 Wiring tasks to engines

Engines (layer 4) are generic; tasks (layer 5) are specific. The connection happens only in layer 5 (`r2s2r.tasks`, `r2s2r.eval`, `r2s2r.cli`):

- **Object packages.** Use `r2s2r assets fetch` to download objects from Hugging Face or ModelScope, `r2s2r assets verify` to check them offline and `r2s2r assets convert --target mujoco` to write MuJoCo models to a separate directory. See the [object package guide](../../manifests/README.md#object-packages) for selection and output options.
- **Command line.** For collection, pass a registered configuration name to `r2s2r collect plan --task`. The CLI looks up the configuration and passes it to the engine.
- **Task discovery.** The registry scans `*/task_cfg.py` under `src/r2s2r/tasks/`, including directories that start with `_`. The function `task_entry(name)` reads the decorators from source. In Isaac Sim’s Python, `list_tasks()` imports the configuration modules and `get_task(name)` resolves a class.
- **Evaluation:** `r2s2r.eval` looks the task of a layout folder up in the registry, runs it through `r2s2r.collect.pipeline` and reaches the policy through a station client of `r2s2r.deploy.runtime`.

### 6.6 Examples

Names below are illustrative; the modules do not exist yet.

```python
# OK: a layer-4 module imports layers 1–3
from r2s2r.contracts import world_package  # inside r2s2r.collect
from r2s2r.simulators import mujoco as sim_mujoco  # inside r2s2r.real2sim.qc


# OK: heavy dependency imported lazily
def load_world(path):
    import mujoco  # only when called

    ...


# OK: the engine receives the task; layer 5 wires it
def collect(task, world, out_dir):  # inside r2s2r.collect
    ...


collect(registry.load("pick_place_basket"), ...)  # inside r2s2r.cli

# NOT OK: one stage module imports another
from r2s2r.collect.pipeline import finalize  # inside r2s2r.real2sim → use r2s2r.datasets

# NOT OK: an engine imports a task
from r2s2r.tasks.pick_place_basket import expert  # inside r2s2r.collect → pass it in from layer 5

# NOT OK: station code imports torch or policies
import torch  # inside r2s2r.deploy.runtime
from r2s2r.policies import normalize  # inside r2s2r.deploy.runtime
```

### 6.7 Enforcement

The `[tool.importlinter]` section in `pyproject.toml` holds a layers contract (§6.1, with `cli` above `eval` above `tasks`; it also keeps the six peer stage packages independent), layers contracts for the sub-packages of `real2sim`, `collect`, `collect.experts`, `simulators.isaac` and `deploy` (§6.1), and forbidden contracts for the station side (`deploy` and `hardware`) and for `contracts`/`datasets` (§6.2). CI runs `lint-imports` on every push and pull request, installs `.[runtime,piper]` in a clean environment and fails if torch appears. Ruff bans `pickle`, `cloudpickle`, `dill` and `torch.load`, and `print` in `src/`.

## 7. Artifacts and data

**`manifests/` entries.** One entry per artifact, with these fields:

| Field | Meaning |
|---|---|
| `id` | `<kind>/<name>` (§8) |
| `kind` | `world`, `dataset`, `policy` or `asset` |
| `huggingface` / `modelscope` | Repository on each mirror (§8) |
| `revision` | Exact revision on each mirror |
| `path` | Path within the shared dataset repository for each published subset or file |
| `sha256` | Checksum of each file or archive |
| `license` | License of the artifact |
| `parents` | Ids of the objects it was made from |

**Contract rules.** They apply to all seven contract objects (§15).

- **Traceable:** every object carries a version, a source and its parent objects.
- **One owner per transform:** robot-body transforms (joints, wrist cameras) live in the robot package; robot base pose and external cameras live in the world package's station layer.
- **One timing convention:** observation at frame t → action at row t → observation at frame t+1, with per-frame timestamps. If the control period does not divide the frame rate, the sidecar records the actual rate.
- **No leakage:** train and evaluation splits are made by whole scene, object and placement; all appearance variants of one trajectory go to the same split.
- **Round trips are tested:** every export (LeRobot v2.1, MJCF) must read back and verify. In v2.1 each episode is its own file; appearance variants link to their parent trajectory by dataset revision, episode and timestamp.

**Artifact rules.**

- Default configurations reference only artifacts whose licenses allow commercial use and redistribution. Everything else is an optional plugin that users fetch themselves.
- Never commit or upload `.pkl` files, and never unpickle data that was downloaded.
- Never write into a downloaded dataset. StarVLA-specific files (`meta/modality.json`, `meta/stats_gr00t.json`, `meta/steps_data_index.pkl`) are generated only in a local view by `src/r2s2r/train/starvla/`, and are excluded from uploads.
- Native and generated images are stored separately; labels come only from simulation.
- Raw real-robot logs and videos go to Hugging Face / ModelScope. `docs/results/` holds evaluation records and notes.
- `tests/fixtures/` holds only tiny samples.
- CI limits files to 1 MiB each, 2 MiB in `docs/assets/` and 5 MiB in `tests/fixtures/`. The technical report at `docs/InSpatio-R2S2R.pdf` has a 25 MiB limit. The reference PiPER robot at `stations/piper_dual/assets/robots/piper_dual/robot.usdc` has a 27 MiB limit. The approved PNGs under `stations/piper_dual/assets/textures/` have a 9 MiB limit each. The workcell is accepted only as the exact set of files and SHA-256 values in the manifest pinned by `tools/repo_checks.py`. Other robots, scans and product packs stay external.
- Isaac Sim is never bundled or redistributed.

## 8. Naming

| Item | Rule | Example |
|---|---|---|
| Distribution, package, command | Distribution `inspatio-r2s2r`; import package `r2s2r`; command `r2s2r`; Python 3.10 or newer (StarVLA uses 3.10; station, Isaac Sim 6.2 and CI use 3.12) | `pip install -e ".[mujoco]"`, `import r2s2r` |
| Python packages and modules | lowercase `snake_case`; package directories are nouns | `r2s2r.real2sim.assembly`, `r2s2r.collect.pipeline` |
| Task family folder (`<task_id>`) | Use lowercase `snake_case` to name the task independently of the robot | `pick_place_basket` |
| Files in a task package | Include `__init__.py`, `README.md` and `task_cfg.py`. Add `expert.py` and `mdp/` as needed. | [Basket task](../../src/r2s2r/tasks/pick_place_basket/README.md) |
| Registered configuration name | Put `@register_task("unique_name")` above `@configclass` on a top-level class. Use a string literal. | `pick_place_basket_train` |
| Station folder | `<robot>_<arrangement>` | `piper_dual` |
| Robot driver folder | Robot family | `piper` |
| Example folder | `<two-digit level>_<level name>` | `01_desktop_quickstart`, `02_piper_workcell` |
| Dependency files | `requirements/<role>.txt` per machine role (currently `desktop`, `real2sim`, `station`, `dev`); `requirements/upstreams.yaml` for pinned upstream commits; `requirements/patches/<name>-<NNNN>-<topic>.patch` for our changes to them | `requirements/station.txt`, `requirements/patches/starvla-0001-piper-deployment.patch` |
| Contract schema id | `<object>/v<major>` | `world_package/v1` |
| Artifact name | kebab-case; derived from a task id by replacing `_` with `-` | `pick-place-basket-sim` |
| Manifest id | `<kind>/<artifact name>`; revision is a separate field | `dataset/pick-place-basket-sim` |
| Hub repository (Hugging Face and ModelScope) | One dataset repository per platform for object packages, metadata and LeRobot trajectories. Record the path and exact revision on each mirror. Policies use model repositories. | `inspatio/R2S2R` (Hugging Face), `InSpatio/R2S2R` (ModelScope) |
| Real-robot result files | `docs/results/<release>/<task_id>__<policy>__<station>.json`, plus a `.md` note with the same stem | `docs/results/V1.0/pick_place_basket__act__piper_dual.json` |
| Unit tests | Mirror the source tree; package-wide checks sit directly in `tests/unit/` | `tests/unit/deploy/runtime/test_admission.py` for `src/r2s2r/deploy/runtime/admission.py` |
| Agent skill | `r2s2r-<topic>` under `skills/` | `r2s2r-directory-conventions` |

Changing any rule in this table follows §10.

## 9. Collaboration

### 9.1 Ownership by area

| Area | Directories | Owner role |
|---|---|---|
| Integration | Root files, `skills/`, `src/r2s2r/contracts/`, `src/r2s2r/datasets/`, `src/r2s2r/cli/`, `src/r2s2r/eval/`, `src/r2s2r/tasks/registry.py`, `requirements/`, `tools/` | Integration owner |
| ① Build worlds | `src/r2s2r/real2sim/`, world entries in `manifests/` | World owner |
| ② Simulation and data | `src/r2s2r/simulators/`, `src/r2s2r/collect/`, task folders in `src/r2s2r/tasks/`, dataset entries in `manifests/` | Data owner |
| ③ Train policies | `src/r2s2r/policies/`, `src/r2s2r/train/`, policy entries in `manifests/` | Training owner |
| ④ Serve | `src/r2s2r/serve/` | Training owner for policy loading and inference, deployment owner for the station protocol |
| ⑤ Deploy | `src/r2s2r/hardware/`, `src/r2s2r/deploy/`, `stations/` | Deployment owner |
| Onboarding | `examples/<level>/` | Owner of the module the level exercises |
| Docs and results | `docs/`, `docs/results/` | Author of the change; results by the deployment owner |
| Tests | `tests/` | Owner of the code under test |

The code-as-policy parts follow their parent directories: `src/r2s2r/policies/code_policy/` with ③, `src/r2s2r/code_policy/` with ③′, `skills/r2s2r-code-policy-forge/` with Integration, `docs/code_policy/` with Docs. No separate owner role is assigned to them yet.

Who holds each role is recorded in internal planning documents, not in this repository. [`.github/CODEOWNERS`](../../.github/CODEOWNERS) contains a commented template for mapping directories to GitHub teams. Request reviews manually from the affected owners. The integration owner can route changes when the reviewer is unclear.

### 9.2 Pull requests

- **One concern per pull request:** a task, a module change, a contract change, or a layout change. Do not mix them.
- **Review by owner:** a change inside one area needs review from that area's owner. Root files change only through the integration owner.
- **Cross-stage needs mean a contract change.** If a change needs two stage modules to agree on something new, land the contract change first (§9.3), then the modules.
- **CI must pass** before review and merge (§9.5).
- **History:** do not rewrite the history of `main` once others have pulled it.

### 9.3 Contract changes

1. Bump the schema's major version for any incompatible change; keep readers for the previous version.
2. Update producers and consumers in the same release.
3. Review by the integration owner and by the owners of every affected producer and consumer.
4. Document the migration in [contracts](../../src/r2s2r/contracts/README.md) and summarize it in the [release notes](../../CHANGELOG.md).

### 9.4 Quality gates

Active in CI (`.github/workflows/ci.yml`, commands in `.github/CONTRIBUTING.md`):

1. Ruff format and lint.
2. import-linter contracts from §6.7.
3. Clean install of `.[runtime,piper]` without torch, and station modules that import without torch, `r2s2r.policies` or `r2s2r.serve`.
4. Repository conventions (`tools/repo_checks.py all`): directory READMEs and names, forbidden paths, file sizes, no pickles, no secrets or internal links, Markdown links, the third-party registry.
5. Native StarVLA entry points on Python 3.10.
6. Selected CPU regression tests on Python 3.12 for release scope, asset imports, evaluation records and server metadata.

Before every pull request, run all tests marked `fast` or `mujoco` locally on Python 3.12 (see `.github/CONTRIBUTING.md`, *Set up*). Every test must carry an environment marker.

Planned, as soon as the code exists:

7. The station stops on its own when the policy server disconnects.
8. The `examples/01_desktop_quickstart/` commands.
9. Golden round trip: export `tests/fixtures/` data to LeRobot v2.1, read one batch with public StarVLA, check dual-arm order, timestamps and action values.

Isaac, GPU and real-robot tests (markers `isaac`, `gpu`, `real`) run on internal machines; their results go to `docs/results/`.

### 9.5 CI is the definition of done

Every code change goes through CI and the local tests. "Done" means every job in `.github/workflows/ci.yml` passed on the pull request and the local `fast` and `mujoco` tests passed. A change that works on your machine but fails CI is not done.

**Before you push**, run what CI runs, and the tests that CI leaves to you. Use Python 3.12 and `uv pip install -e ".[dev,runtime,piper,mujoco]" -c requirements/dev.txt` (the tests import the station code, which needs its extras):

```sh
ruff format --check .
ruff check .
lint-imports
python -m pytest -m "fast or mujoco"
python tools/repo_checks.py all
```

`pre-commit run --all-files` covers the formatter, the linter and the repository checks. If you cannot run a check (a tool is missing and you may not install it, or the change needs Isaac, a GPU or a robot), say which checks you did not run. Never report a check as passed that you did not run.

**On the pull request:**

1. Push your branch (`<area>/<topic>`) and open a pull request; do not push code straight to `main`.
2. Wait for every CI job: *Repository conventions*, *Lint and format*, *CPU regression tests*, *Native StarVLA entry points (Python 3.10)* and *Clean station install (no torch)*. `gh pr checks <number>` shows them.
3. The change is ready for review only when all of them pass and the local tests passed. In the pull request, state the local `pytest -m "fast or mujoco"` result, what else you ran locally and what you verified outside CI (Isaac, GPU or real-robot tests) with the results; write "not run" for anything you did not run.

**When a job fails:**

1. Read the failing step: `gh run view <run-id> --log-failed`.
2. Reproduce it locally with the same command.
3. Fix the cause in the code, the test or the docs, and push again.
4. Rerun a job without changes only when the failure is clearly infrastructure (a network or runner error), and say so in the pull request.

**Never weaken a gate to get a green run:**

- Do not delete, skip or `xfail` a test, and do not re-mark a test (for example as `gpu`) so that CI stops running it.
- Do not add `# noqa`, per-file ignores, `ignore_imports` entries in `pyproject.toml` or exceptions in `tools/repo_checks.py` to silence a finding.
- Do not change the gates themselves (`.github/workflows/`, the Import Linter, Ruff and pytest settings in `pyproject.toml`, `tools/repo_checks.py`, `.pre-commit-config.yaml`) in the same pull request as the code that needed it. Changes to the gates go in their own pull request, reviewed by the integration owner.
- Do not commit with `--no-verify` to skip the pre-commit hooks.

If a rule looks wrong for a real case, stop and ask the integration owner instead of working around it.

## 10. Changing the layout

A layout change adds, removes, renames or moves a directory, or changes a rule in §1, §6, §7 or §8.

1. Describe the change and the reason in the pull request.
2. In the same commit, update:
   - this file (§3, §4, §5 and any affected rule),
   - `README.md` (links to the canonical layout and the relevant entry points),
   - `AGENTS.md`, if a hard rule changes,
   - the `README.md` of every directory that is added, removed or affected.
3. Rename with `git mv` so history is kept.
4. Get approval from the integration owner.

## 11. Checklist before you commit

- [ ] Every new or moved file sits where §4 or §5 says, and respects its directory README.
- [ ] Every new import follows §6; heavy dependencies are imported lazily.
- [ ] No engine imports `r2s2r.tasks`; tasks are wired in layer 5.
- [ ] Station code imports neither torch, `r2s2r.policies` nor `r2s2r.serve`.
- [ ] No task names are hard-coded in engines.
- [ ] Files meet the size limits in §7. No `.pkl` files are committed. New external artifacts are registered in `manifests/`.
- [ ] Names follow §8.
- [ ] New third-party code, weights, data or assets are registered with license, version and source.
- [ ] Tests are added with the right markers, mirroring the source tree.
- [ ] Any success rate states successes, attempts and test conditions.
- [ ] Layout changes are applied everywhere listed in §10.
- [ ] Nothing internal or personal is committed.
- [ ] The checks in `.github/CONTRIBUTING.md` pass locally; CI is green before merging.
- [ ] No check was weakened to get there: no skipped or re-marked tests, no new ignores, no gate changes mixed in (§9.5).

## 12. Common mistakes

| Mistake | Why it is wrong | Do this instead |
|---|---|---|
| `real2sim` imports `collect` to load a simulator | Stage modules never import each other | Use `r2s2r.simulators` |
| An engine imports a task module | Engines are layer 4; tasks are layer 5 | Pass the task in from `r2s2r.cli` or the registry |
| A task name or task constant inside an engine | Engines must stay task-agnostic | Define it in `tasks/<task_id>/task_cfg.py` and pass the configuration to the engine |
| The runtime imports `policies` to reuse normalization | The station must stay torch-free | Normalize on the server, or move torch-free math to layer 1–2 |
| Calibration solvers drive the robot | Calibration solvers read recordings; capture moves the robot | Capture with `real2sim/capture/` (through `r2s2r.hardware`), solve in `real2sim/calibration/` |
| Tuning calibration to raise a success rate | Calibration follows measurements only | Recalibrate from new measurements; fix the world or the data instead |
| Writing `meta/modality.json` into a downloaded dataset | Downloaded data stays untouched; caches contain pickles | Generate it in the local view of `train/starvla/` |
| Committing a checkpoint, dataset or video | Large binaries never enter git | Upload, then add a `manifests/` entry |
| Real-robot results inside a task folder | Results have one home | `docs/results/<release>/` |
| A new top-level directory for one script | The layout is closed | `tools/` or `examples/`, or ask |
| Reimplementing ACT or π0.5 | StarVLA already registers them | Use StarVLA's `ACT` and `PI05` |
| Copying an upstream project into the repository | Forks drift and break licenses | Pin a commit in `requirements/upstreams.yaml`; carry unmerged changes as patches in `requirements/patches/` |
| Calibration data inside the driver folder | Drivers hold code only | `stations/<station>/` |
| A UI that talks to the robot directly | Safety lives in the runtime | The UI sends requests to `runtime/` |
| Abbreviated or numeric task names (`pnp_*`, `stack3`) | `pnp` also means Perspective-n-Point; numbers alone say nothing | Plain words: `pick_place_basket`, `stack_three_blocks` |
| A success rate without a denominator | Results must be checkable | Report successes, attempts and conditions |
| Calling a change done because it works locally | CI is the definition of done | Wait until every CI job passes on the pull request (§9.5) |
| Marking a failing CPU test `gpu` so CI skips it | It hides a real failure | Fix the code or the test |
| Adding `# noqa` or an `ignore_imports` entry to silence a finding | The gates exist to catch exactly that | Fix the cause; if the rule is wrong, change it in its own pull request (§9.5) |
| Saying "tests pass" without running them | Results must be checkable | Run them, or write "not run" |

## 13. Worked examples

1. **"Check that objects do not sink when a world settles."** This is collision QC → `src/r2s2r/real2sim/qc/`. It loads the world through `r2s2r.simulators` and writes its result into the world package via `r2s2r.contracts`.
2. **"Calibrate the wrist cameras of the PiPER station."** Capturing poses and images → `src/r2s2r/real2sim/capture/`, which drives the arms through `src/r2s2r/hardware/`. Solving intrinsics, extrinsics and hand-eye → `src/r2s2r/real2sim/calibration/`. Results → the robot package in `stations/piper_dual/` (or `manifests/`). Procedure for people → `stations/piper_dual/README.md`.
3. **"Randomize lighting for `pick_place_basket`."** The randomizer is generic → `src/r2s2r/simulators/isaac/common/`. The ranges are task-specific → `src/r2s2r/tasks/pick_place_basket/task_cfg.py`.
4. **"Support a second robot arm."** Driver → `src/r2s2r/hardware/<robot>/`. Station documents and robot package → `stations/<robot>_<arrangement>/`, or `manifests/` if the model files may not be redistributed. Bind tasks through the world package's station layer. If a new configuration is needed, register it under a unique name.
5. **"Train π0.5 on `pick_place_basket`."** Config → the template of the data recipe, `src/r2s2r/train/starvla/configs/pi05_piper_dual_qpos_20hz_h30.yaml`, with paths and step counts given per run; it holds nothing task-specific. Entry point → `src/r2s2r/train/starvla/`, started through `r2s2r.cli`. Write the policy package through `r2s2r.policies` and register externally hosted weights in `manifests/`.
6. **"Add a task variant."** Add a class in the family’s `task_cfg.py`, register its name and check discovery as described in the [task guide](../../src/r2s2r/tasks/README.md#add-a-task-or-variant).
7. **"Add a field to the policy card."** Contract change → `src/r2s2r/contracts/`, following §9.3. Update the writer in `r2s2r.policies` and every reader in the same release.
8. **"Record teleoperation on the station."** Recording logic → `src/r2s2r/deploy/runtime/`, writing through `r2s2r.datasets`. Recorded data goes to Hugging Face / ModelScope with a `manifests/` entry.
9. **"Publish V1.0 real-robot results for ACT on `pick_place_basket`."** `docs/results/V1.0/pick_place_basket__act__piper_dual.json` plus `pick_place_basket__act__piper_dual.md`. Raw logs and videos → Hugging Face / ModelScope.
10. **"Add a command that runs world QC."** Parsing and dispatch → `src/r2s2r/cli/`; the logic stays in `src/r2s2r/real2sim/qc/`.
11. **"Let a coding agent write a policy for a new tabletop task."** The task (contract, MuJoCo backend, policy files, run outputs) → the user's own directory outside this repository, created with `r2s2r code-policy init`. A primitive worth reusing across tasks → `src/r2s2r/policies/code_policy/classical/`. A transport for another robot → `src/r2s2r/code_policy/transports/`; the bridge process on that robot's host → `src/r2s2r/deploy/robots/<robot>/`. The agent workflow is `skills/r2s2r-code-policy-forge/SKILL.md`.

## 14. Upstream notes

Verified against public sources on 2026-11-30; the StarVLA row again on 2026-12-11 at the commit it names.

| Upstream | Facts | Consequence for this repository |
|---|---|---|
| StarVLA (`starVLA_dev`, commit `eb451180`, MIT) | `ACT` (`starVLA/model/framework/VM4A/ACT.py`) and `PI05` (`starVLA/model/framework/VLM4A/PI05.py`) are registered frameworks. The LeRobot loader has `v2.0` and `v3.0` branches; it reads `meta/modality.json` and writes `meta/stats_gr00t.json` and `meta/steps_data_index.pkl`, loading the latter with `pickle.load` when present. The deployment server uses WebSocket + msgpack | v2.1 data goes through the `v2.0` branch. Generate StarVLA files only in a local view; never upload `.pkl`. Reuse the WebSocket + msgpack transport in `serve/` |
| Isaac Lab | The official extension template registers tasks with `gym.register(id=..., entry_point="isaaclab.envs:ManagerBasedRLEnv", kwargs={"env_cfg_entry_point": ...})`; its ids carry variants such as `-Play-` | V1.0 uses its own `@register_task` registry (§6.5) without Gym IDs or an Omniverse Kit extension |

## 15. Glossary

| Term | Meaning |
|---|---|
| Robot package | One physical robot: model, joints, wrist cameras, controller parameters, identified latency and gains |
| Task spec | Frozen success criteria, training reward, initial state distribution, observations |
| World package | OpenUSD world: scene layer + station layer + QC results |
| Scene layer | Objects, scene, physical parameters with provenance, allowed variation ranges |
| Station layer | Robot base pose and external cameras of one workcell |
| Dataset | LeRobot v2.1 + sidecar |
| Policy package | safetensors weights + JSON card |
| Evaluation record | Robot, world, task, policy; per-trial results with denominators |
| Failure record | Symptom, evidence, suspected cause, proposed change, retest |
| Calibration | Cameras, hand-eye, joint offsets, latency and gains of one station |
| Calibration capture | Runtime mode that moves the robot through calibration poses and records |
| World QC | Projection, collision, asset acceptance, replay |
| Data QC | Time sync, replay reproducibility, success labels |
| Collect | Stage ② (`r2s2r.collect`): experts run in simulation and the results are written as a dataset |
| Expert | Planner or scripted policy that produces demonstrations in simulation |
| Domain randomization | Varying placement, lighting and materials within declared ranges |
| Station | A real workcell with its robots, cameras and station PC |
| Station PC | The computer that runs the runtime next to the robot |
| Runtime | `r2s2r.deploy.runtime`: execution, admission, protection |
| Policy server | `r2s2r.serve` on a GPU machine |
| Staged release | Shadow (compute only) → low-speed supervised → normal |
| Manifest | Entry in `manifests/` pointing to an artifact outside git |
| Wiring | Connecting a task to an engine; only in layer 5 |
| Integration owner | Owns root files, contracts, dataset I/O, wiring, requirements and this skill |
