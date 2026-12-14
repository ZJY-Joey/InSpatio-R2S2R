# `src/r2s2r/eval/`

Closed-loop policy evaluation in the collection simulation: `r2s2r eval launch|policy|summary`.

- **Module:** Evaluation, layer 5 (orchestration, between `tasks` and `cli`)

## Purpose

Runs a trained policy closed-loop in the same Isaac Lab simulation that collected its training data and counts successes with the task's evaluation check (the task config's method `eval_success()`; the collection check when a task has none). The collection task is reused as it is (scene, assets, layouts, physics and visual randomization); only the expert is replaced by the policy, and the success check by the evaluation check. The policy runs behind its policy server (`r2s2r serve starvla`) and is reached through the station's own client and model file (`r2s2r.deploy.runtime`), so the simulation exercises the same client code as the robot station. Results are simulated results, never real-robot results (AGENTS.md rule 23).

| Setting | Task | Relation to the training data |
|---|---|---|
| In distribution | The task of the training data, for example `pick_place_basket_train` | Same products, layout ranges, physics and visual randomization; an even split of `clean` and `random` per seed when both modes are enabled |
| Environment OOD | `pick_place_basket_train_appearance_ood` | Same products, layouts, physics, camera and imaging randomization; table textures, basket textures, wall images and colored lights the collection never shows; `random` only |
| Object OOD | `pick_place_basket_eval_object_ood` | Ten held-out products with Rich DR |

When a model was trained on some products only, plan the in-distribution and appearance OOD layouts with `--only sku=...`.

## Put here

- `run.py`: the command line (`launch`, `policy`, `summary`) and one evaluation shard (`run_policy`).
- `identity.py`: evaluation fingerprints, selected episode checks and result validation.
- `launch.py`: several GPUs at once: one policy server and `--per-gpu` shards per GPU, then the summary.
- `server.py`: `PolicyServer`, one policy server process (GPU by UUID, process group, log file, handshake wait that fails as soon as the process exits, SIGTERM then SIGKILL).
- `model_cfg.py`: `ModelCfg` and `load_model`, the JSON model config.
- `rates.py`: the control-rate check of task, station model file, server handshake and dataset.
- `record.py`: dataset facts, the summary of a result folder and the experiment table `report.md`.
- `policies/`: policy adapters (`POLICIES`, `make_policy`).
- `configs/`: [model config template](#model-config) for StarVLA π0.5.

## Do not put here

- Task definitions, OOD variants of tasks or success checks → `src/r2s2r/tasks/<task_id>/`.
- Collection steps (reset, rollout, rendering) → `src/r2s2r/collect/pipeline/`; this package calls them.
- Station clients and model files → `src/r2s2r/deploy/runtime/`.
- Real-robot evaluation results → `docs/results/`. Simulated results stay in `runs/eval/` (ignored by git).
- Paths of a particular machine, server environments or checkpoints in the templates: model configs that name them stay outside the repository.

## Rules

- Same simulation as the data: the reset applies the render stage's randomization (`rollout(..., stage="render")`), each camera's imaging recipe is applied per frame as the render stage writes its videos, and every episode's layout must equal the expert's (the render stage's check). One difference remains: the dataset's images went through video encoding; the policy gets the rendered images.
- Only layouts the expert solved are evaluated, the first `--count` of the layout folder. A layout before them without a physics result stops the evaluation: finish the physics stage first. For object OOD pass `--first-draw`: the first `--count` planned episodes, each at the layout its first attempt drew, whether the expert solved it or not; the expert was built for the training products, and its retries would keep only the layouts it can do with the unseen ones. `eval.json` records the choice.
- Synchronous execution: the simulation pauses during inference. The station model file sets `execute_horizon` for `BaseInferStrategy`. The π0.5 template executes 15 of the 30 predicted actions before requesting the next chunk.
- The evaluation check runs before every chunk; on success the episode ends and settles for `settle_s` before the final check. Episodes end as failures after the task's `max_episode_s`.
- Rates must agree before the first episode: task `control_hz`, the model file's `inference_cfg.publish_rate` (and `backend_options.period_s` / `expected_control_hz`), the server handshake (`period_s` or `control_hz`) and the training dataset's `fps` when the model config names it. Any two more than 0.01 Hz apart stop the evaluation with every value listed; `--allow-rate-mismatch` evaluates anyway for an ablation. `launch` checks task, model file and dataset before it starts a server; each shard checks again with the handshake. The result (`rate_check`) is in `eval.json` and `report.md`.
- A client error (server crash, refused request) is not a policy failure: the shard stops and the episode stays pending; rerunning the same command resumes.
- A result folder holds one evaluation: a shard refuses a folder whose `eval.json` names another task, layouts, count, model (its config apart from `note`) or evaluation check.
- Model config templates are portable: placeholders such as `<PACKAGE_DIR>` and `<DATASET_DIR>` must be replaced (or `data.dataset` removed) before a run; `launch` refuses unreplaced placeholders.
- Log through `logging` (logger `r2s2r.eval`); no `print`.

## Imports

- May import: every lower layer, including `r2s2r.tasks`, `r2s2r.collect` and `r2s2r.deploy`.
- Must not import: `r2s2r.cli`.
- Imported by: `r2s2r.cli` only. `r2s2r.deploy` and `r2s2r.hardware` never import it (Import Linter).
- Isaac Lab, the simulation steps of `r2s2r.collect`, the task configs and the station clients are imported inside functions, so `r2s2r eval --help` and `summary` need neither Isaac Sim nor torch.

## Status

V1.0: closed-loop evaluation of models behind a policy server (`r2s2r` adapter: StarVLA π0.5). Code-as-policy controllers are not wired in yet; they would get their own adapter in `policies/`. Unit tests in `tests/unit/eval/` run without Isaac Sim; the simulation itself runs only on an Isaac Sim host.

### Object OOD

The technical report's Object OOD protocol for learned policies uses seeds 2026, 2027 and 2028.
Each seed plans 100 episodes, ten per [product](../tasks/pick_place_basket/__init__.py).
Use `--first-draw` to evaluate the initial layout of each planned episode, including those the expert did not solve.
Before running `tools/collect/isaac.sh`, complete the [Isaac Lab setup and license review](../../../docs/collect/getting_started.md#environment-setup).

Set `R2S2R_ASSET_ROOT` to a fresh directory and `COLLECT2_ASSET_SOURCE` to the authorized
reference asset source. Use the product release directory for `RELEASE_DIR` and the
Rich DR texture mirror for `TEXTURE_DIR`. See the [asset preparation guide](../../../docs/collect/tools.md#import_object_oodpy).

```bash
python tools/collect/fetch_assets.py
python -m tools.collect.import_object_ood "$RELEASE_DIR"
tools/collect/isaac.sh tools/collect/import_rich_textures.py --from-dir "$TEXTURE_DIR"
```

#### Prepare the layouts once

Run from the repository root. Keep each seed's plan and physics results together.
Reuse these layouts across models. If interrupted, resume `physics` for an existing plan
and run `plan` only for seeds that have no plan yet.

```bash
set -e
for seed in 2026 2027 2028; do
    layouts="runs/eval/object_ood/$seed/layouts"
    tools/collect/isaac.sh -m r2s2r.cli.collect plan --run "$layouts" \
        --task pick_place_basket_eval_object_ood --count 100 --seed "$seed"
    tools/collect/isaac.sh -m r2s2r.cli.collect physics --run "$layouts"
done
```

#### Run

Copy [starvla_pi05_20hz.json](configs/starvla_pi05_20hz.json) outside the checkout and set
`MODEL_JSON` to the absolute path of that copy. Set `<PACKAGE_DIR>` to the
[exported StarVLA package](../train/starvla/README.md#export-and-serve) and `<DATASET_DIR>`
to its training dataset. Use absolute paths. If the dataset is unavailable, remove `data.dataset`
to omit the dataset rate check. The template uses the 20 Hz recipe with 30 actions per chunk.
For `launch`, set `server.command[0]` to the absolute path of `r2s2r` in the StarVLA environment.

The default output path uses only the task and model name. Pass a distinct `--out` for each
seed and model. Repeating the same evaluation resumes pending episodes. Every shard checks the
layout directory, plan seed, ordered layouts and visual modes, model and station settings,
reported weights and inference settings, training dataset facts, control rates and success
check. A different checkpoint, changed inputs or an old `eval.json` without a fingerprint
requires a new `--out`. Keep the checkout and external inputs fixed. The recorded facts describe
dataset metadata and do not identify the underlying video or trajectory bytes.

Resume and multi-shard runs require `weights_sha256` in the server handshake. The bundled
StarVLA server supplies it. An older server can still run a single shard in a fresh folder.
Use `eval summary` to read older results. It checks the available episode IDs, modes and
counts, but cannot verify past weights. New results must also match the evaluation fingerprint
and the selected episode. Check `complete`, `completed` and `expected` in `summary.json` before
using the rates. The report labels partial runs.

```bash
set -e
for seed in 2026 2027 2028; do
    root="runs/eval/object_ood/$seed"
    tools/collect/isaac.sh -m r2s2r.cli eval launch --model "$MODEL_JSON" \
        --layouts "$root/layouts" --out "$root/starvla_pi05_20hz" \
        --count 100 --first-draw --gpus 0 --per-gpu 1
done
```

`launch` starts one server per GPU and writes each seed's summary. With `--gpus 0,1 --per-gpu 3`,
six shards share the same 100 episodes per seed.

Alternatively, if a StarVLA server is already running on port 10093, use `policy` and `summary`
for each seed. This example runs one seed with a single shard.

```bash
set -e
seed=2026
root="runs/eval/object_ood/$seed"
tools/collect/isaac.sh -m r2s2r.cli eval policy --model "$MODEL_JSON" \
    --layouts "$root/layouts" --out "$root/starvla_pi05_20hz" \
    --count 100 --first-draw --port 10093
r2s2r eval summary --out "$root/starvla_pi05_20hz"
```

Check each `summary.json` before combining results. A partial run can also produce a summary.
For a complete seed, `modes.clean` and `modes.random` each have `total == expected == 50`,
with five attempts per product per mode. Report successes over completed attempts. All three
complete seeds together give 300 attempts per model.

The Isaac Sim host also needs the station client dependencies that the collection does not: `uv pip install "msgpack==1.1.2" "addict==2.4.0"` (websockets and OpenCV come with Isaac Lab; the `isaacsim` role of `tools/image/roles.toml` installs both). Run `r2s2r serve starvla` in the StarVLA environment.

### Simulation Environment OOD

Every episode varies the tabletop, walls, basket and lighting. The task samples one of eight table textures, one of six paired wall backgrounds and one of six basket textures, with independently sampled RGB colors for the key and side lights. The workcell geometry stays fixed. It uses the training objects and only the `random` visual mode.

Prepare the [six wall background images](../../../docs/collect/tools.md#import_ood_texturespy) and run the importer before planning. Alternatively, use a prepared texture directory without network access.

```bash
# Download the table and basket maps and import the local wall images.
tools/collect/isaac.sh tools/collect/import_ood_textures.py "$WALLS_DIR"

# Offline alternative using the table_textures directory from an existing installation.
tools/collect/isaac.sh tools/collect/import_ood_textures.py --from-dir "$TABLE_TEXTURES_DIR"
```

The first reset checks the full set of images. Missing files stop evaluation.

### Model config

One JSON file per model (fields in `model_cfg.py`): `name` (result folder `runs/eval/<task>/<name>`), `r2s2r_config` (station model file, relative to the `r2s2r` package), optional `backend_options` overrides, `server` (`command` with `{port}`, optional `cwd`, `env`, `startup_timeout_s`) and optional `data` (`source`; `dataset` written by `r2s2r collect finalize`, optionally `only`). A new model needs only a new JSON file when the station already has a model file for it.

| Template | Station model file | Server |
|---|---|---|
| `starvla_pi05_20hz.json` | `pi05_basket_20hz.py`: 20 Hz, three cameras, 15 executed of 30 | `r2s2r serve starvla <PACKAGE_DIR>` (StarVLA environment) |

### Result privacy

- Use a shareable model name and product IDs. Keep the original model config with the private run inputs. The stored model record contains a single SHA-256 of the server command, working directory, explicit environment overrides, client options and data settings. It detects changes on resume. It excludes the config file location and free-form note. A fingerprint supports comparison, not secrecy for guessable values. Supply credentials through the inherited process environment instead of embedding them in configs or command lines.
- For review, start with `report.md`. It omits server commands, environment variables, client options, data and layout paths, instructions and free-form config fields, also when generated from older records. Check retained labels, task identifiers, products and failure categories before sharing. Keep raw logs, episode files, videos and JSON records private. Child processes can write their own logs, and older JSON files may still contain sensitive details.

### Output

The Object OOD commands above write to `runs/eval/object_ood/<seed>/starvla_pi05_20hz/`.
Without `--out`, evaluation uses the following layout.

```text
runs/eval/<task>/
├── layouts/                       plan + physics run of the evaluation set
└── <model name>/
    ├── eval.json                  task, input fingerprints, deployment, handshake, rate_check, code
    ├── summary.json               per look: successes / attempts, by product and failure reason
    ├── report.md                  experiment record, one table
    ├── logs/                      launch: server_gpu<N>.log, eval_<shard>.log
    └── episodes/<id>/
        ├── eval_<clean|random>.json   success, failure, checks, rows, sampled randomization
        ├── eval_<clean|random>.npz    measured joints and sent actions per row
        └── videos/                    with --videos: three camera videos (render-stage replay)
```

Every success rate states successes, attempts and the evaluation set (AGENTS.md rule 22); `report.md` lists them per look and per product.
