# `src/r2s2r/train/starvla/`

StarVLA training entry and dataset view.

- **Module:** ③ Train policies, layer 4

## Purpose

Prepares a view of a LeRobot v2.1 dataset, launches the upstream trainer on one or several machines, and exports the checkpoints of a run as policy packages for the GPU service (`r2s2r serve starvla`).

### Native GPU environment

Use the [official StarVLA installation guide](https://github.com/starVLA/starVLA/blob/starVLA_dev/docs/starVLA_guideline.md) to set up the GPU dependencies. The reference environment uses Python 3.10. With that environment active and its Python and pip on PATH, run the following from this repository root:

```sh
python tools/upstreams.py install starvla
uv pip install --no-deps -e .
r2s2r train starvla --help
r2s2r serve starvla --help
```

The first command checks out the pinned revision, applies the patches in `requirements/patches/`, verifies the resulting tree and installs it into the selected interpreter. The second installs this checkout beside it. The built-in training, export and eager service use `piper_dual_qpos_20hz_h30` at 20 Hz with 30 actions per chunk. The station client supports other rates and chunk lengths when configured for the endpoint and weights.

Notes on the upstream prerequisites, from setting this environment up on 2026-12-09:

- StarVLA's `requirements.txt` at the pinned commit names no torch version and no `sentencepiece`. `torch==2.6.0` matches its `torchvision==0.21.0`; π0 and π0.5 need `sentencepiece` for their tokenizer (`pip install sentencepiece`).
- `flash-attn` has no wheel on PyPI: pip downloads a prebuilt one from GitHub or builds it. A build needs the CUDA toolkit and a few GB of temporary space; point `TMPDIR` at a disk that has it.
- A machine that cannot reach GitHub: run `python tools/upstreams.py prepare starvla` where GitHub is reachable, copy `.cache/upstreams/starvla` to the same place in this checkout, then run `install` there. It verifies the copy (pinned commit, patched tree, no other files) before it uses it. Copy it so that it belongs to the user who runs the command; Git refuses to read a checkout owned by someone else.

### Base weights and tokenizer

π0.5 training starts from two files that this repository does not ship ([`third_party.yaml`](../../../../third_party.yaml)):

| File | Where to get it | Given to training as |
|---|---|---|
| π0.5 base checkpoint in StarVLA's format | `pi05_base_starvla/fp32/model.safetensors` (16.6 GB) from [tenstep/pi_model_starvla](https://huggingface.co/tenstep/pi_model_starvla) on Hugging Face. Or convert OpenPI's π0.5 base checkpoint yourself with StarVLA's `examples/simBenchmarks/LIBERO/train_files/openpi/pi0_05_to_starvla.py --model PI05` (in the prepared source, `.cache/upstreams/starvla/`) and use its `fp32` output | `--trainer.pretrained_checkpoint` |
| PaliGemma SentencePiece tokenizer | `https://storage.googleapis.com/big_vision/paligemma_tokenizer.model` (4.3 MB) | `--framework.tokenizer.model_path` |

The checkpoint our runs started from has SHA-256 `fcde63f4ee1fc4fb62cee2b56d2df2b82e84c394273ff31584a3f5be4cd41e8d`; compare with `sha256sum`. Both files derive from PaliGemma: by using them you accept the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), and every policy trained from them stays under those terms when it is passed on.

### Train

`r2s2r train starvla train` builds the view of a dataset (see Rules) and starts StarVLA's trainer on it with `accelerate launch`. It fixes what must match the built-in recipe: the data folder, the data mix `piper_dual_qpos_20hz_h30` and the chunk length of 30 steps. Everything else comes from the training config; [`configs/pi05_piper_dual_qpos_20hz_h30.yaml`](configs/pi05_piper_dual_qpos_20hz_h30.yaml) trains π0.5 on any dataset of this recipe.

#### One machine

```sh
r2s2r train starvla train --dataset <DATASET_DIR> --view-root <VIEW_ROOT> \
    --config-yaml src/r2s2r/train/starvla/configs/pi05_piper_dual_qpos_20hz_h30.yaml \
    --num-processes <GPUS> --main-process-port <FREE_PORT> \
    -- --run_id <RUN_NAME> --run_root_dir <RUNS_DIR> \
       --framework.tokenizer.model_path <PALIGEMMA_TOKENIZER> \
       --trainer.pretrained_checkpoint <PI05_BASE_WEIGHTS> \
       --trainer.max_train_steps <STEPS> --trainer.save_interval <STEPS_PER_SAVE>
```

| Option | Meaning |
|---|---|
| `--dataset` | A LeRobot v2.1 dataset of the recipe (20 Hz, 14 state and action values, three cameras). It is only read |
| `--view-root` | A folder for the view of the dataset, one per run (see below) |
| `--config-yaml` | The training config |
| `--num-processes` | Training processes, one per GPU; on several machines, the total over all of them |
| `--main-process-port` | A free port the processes meet on. Optional on one machine (accelerate's default is 29500); 0 is refused |
| `--accelerate-config` | Optional. Without it the run uses DeepSpeed with StarVLA's own settings (ZeRO stage 2, bf16), on one GPU too |
| `--dry-run` | Build the view and print the `accelerate launch` command without running it |
| after `--` | Settings for StarVLA's trainer that override the config, as `--<key> <value>` |

#### Several machines

Start the same script once on every machine of the job. `accelerate launch` inside `r2s2r train` starts one training process per GPU itself: do not start it once per GPU, and do not wrap it in `torchrun`.

```sh
#!/usr/bin/env bash
set -euo pipefail

# Where this machine stands in the job, from the scheduler. A Kubeflow PyTorchJob with one
# container per machine sets these four, and its RANK is the index of the machine.
MACHINES=${WORLD_SIZE:-1}
MACHINE=${RANK:-0}
GPUS_PER_MACHINE=8

# The network between the machines, as your cluster needs it, for example:
# export NCCL_SOCKET_IFNAME=eth0     # the interface the machines reach each other on
# export NCCL_IB_DISABLE=1           # only where there is no InfiniBand or RoCE
export WANDB_MODE=disabled

source <STARVLA_ENV>/bin/activate    # the StarVLA environment with this repository installed
cd <REPO>

machines=()
if [ "$MACHINES" -gt 1 ]; then
  machines=(--num-machines "$MACHINES" --machine-rank "$MACHINE"
            --main-process-ip "$MASTER_ADDR" --main-process-port "$MASTER_PORT")
fi
r2s2r train starvla train --dataset <DATASET_DIR> --view-root <SHARED_DIR>/views/<RUN_NAME> \
    --config-yaml src/r2s2r/train/starvla/configs/pi05_piper_dual_qpos_20hz_h30.yaml \
    --num-processes $((MACHINES * GPUS_PER_MACHINE)) "${machines[@]}" \
    -- --run_id <RUN_NAME> --run_root_dir <SHARED_DIR>/runs \
       --framework.tokenizer.model_path <PALIGEMMA_TOKENIZER> \
       --trainer.pretrained_checkpoint <PI05_BASE_WEIGHTS> \
       --trainer.max_train_steps <STEPS> --trainer.save_interval <STEPS_PER_SAVE>
```

| Option | Meaning |
|---|---|
| `--num-machines` | Machines in the job |
| `--machine-rank` | This machine, from 0. Machine 0 hosts the meeting point. It is the scheduler's index of the machine, not the rank of a training process |
| `--main-process-ip` | An address of machine 0 that the other machines reach |
| `--main-process-port` | A free port on machine 0; required with several machines |

- **Every machine must see the same paths**: this repository and its environment, the dataset, the view root and the run folder.
- **The view must be on storage that every machine reads and writes.** StarVLA computes the normalisation statistics and the step index on machine 0 alone and writes them into the view; the other machines read them there. Every machine builds the same view when its command starts; no separate `view` step is needed.
- **One view root per training run.** The caches in the view's `meta/` belong to the run that wrote them, and every start deletes them: two runs that start on the same view root at the same time can fail while they start. A view is two links and a few small files, so name it after the run and delete it when the run is over.
- With one machine (`WORLD_SIZE` unset or 1) the script runs the one-machine command.

#### Steps, epochs and checkpoints

The trainer counts steps, not epochs. One step trains on `processes × per_device_batch_size` examples, so

```text
steps per epoch = total_frames / (processes × per_device_batch_size), rounded up
```

with `total_frames` from the dataset's `meta/info.json`. Example: 879,265 frames on 40 GPUs with 10 examples each is 2,199 steps per epoch; 8 epochs are `--trainer.max_train_steps 17592`, and `--trainer.save_interval 2199` saves once per epoch.

StarVLA draws the examples of an epoch at random, with replacement: one epoch covers about 63% of the frames, and the next epoch draws another set. The config therefore turns `persistent_workers` off; with it on, every epoch would draw the same frames again.

`trainer.is_resume` restores the model weights and the learning-rate schedule from the last checkpoint; the optimizer starts anew, so a resumed run is not identical to an uninterrupted one. StarVLA logs to Weights & Biases; set `WANDB_MODE=disabled` to train without an account.

#### What a run writes

```text
<RUNS_DIR>/<RUN_NAME>/
├── config.yaml                 settings the trainer read (StarVLA loads the model with it)
├── config.full.yaml            the complete training config
├── dataset_statistics.json     normalisation statistics of the dataset
├── checkpoints/steps_<N>_model.safetensors   every save_interval steps
└── final_model/model.safetensors             at the end of training
```

A π0.5 checkpoint is about 8.3 GB. With `trainer.save_format: pt` the files are `steps_<N>_pytorch_model.pt` and `final_model/pytorch_model.pt`. To serve a checkpoint, export it into a policy package first.

### Export and serve

The policy server loads a **policy package**, one folder per checkpoint. The default export
is for internal use and can include local paths, task texts and the tokenizer.
For an external review, use [the separate sharing mode](#preparing-an-export-for-external-review).

#### What an internal package holds

```text
<RUN_NAME>-s<N>/
├── card.json                 what the server checks: chunk length, control rate, training image size,
│                             whether the policy takes the state, the weights' SHA-256 (optional),
│                             and where it comes from (run, checkpoint, step, dataset, code versions)
├── config.yaml               the run's config, which StarVLA builds the model from
├── config.full.yaml          the complete training config, for reference
├── dataset_statistics.json   the normalisation statistics
├── tokenizer.model           the tokenizer named in the config (π0, π0.5)
└── checkpoints/model.safetensors
```

`checkpoints/model.safetensors` is a hard link to the training checkpoint: one file on disk with two names. A package therefore takes no space for its weights, and deleting the run or the package leaves the other whole. Where the package is on another file system the weights are copied; a `.pt` checkpoint is converted to safetensors. Copying a package to another machine (`cp -r`, `rsync`) copies the weights in full, and the package works there as it is.

Export refuses a run that was not trained on this recipe, a model that predicts another chunk length than 30 steps, and a checkpoint file that is not complete safetensors.

#### Export

```text
r2s2r train starvla export SOURCE [--steps WHICH] [--to FOLDER] [--model-id ID] [--hash] [--for-sharing]
```

| Argument | Meaning | Default |
|---|---|---|
| `SOURCE` | A checkpoint file (`<run>/checkpoints/steps_<N>_model.safetensors` or `<run>/final_model/model.safetensors`), a run folder, or a package (with `--hash` only) | required |
| `--steps` | For a run folder: `final` (the final model), `latest` (the final model, or the highest step while training still runs), `all` (every checkpoint and the final model), or step numbers such as `2199,4398` (add `final` to the list to include it) | `final` |
| `--to` | The folder the packages go into | `<run>.packages`, next to the run folder |
| `--model-id` | The policy's name in the card and in the server's handshake. Only when one package is written | the package's folder name |
| `--hash` | Record the SHA-256 of the weights in the card. Reads all of them: about a minute per π0.5 checkpoint on network storage | off |
| `--for-sharing` | Write one new review package at `<FOLDER>/<ID>`. Requires `--to` and `--model-id`, and computes the digest automatically | off |

Internal packages are named `<run>-s<step>`, and `<run>-final` for the final model. A package that is already there for the same checkpoint is kept as it is, so the same command can run again while training goes on and only adds the checkpoints saved since. The command refuses a folder of that name holding anything else. It reports `exported` (with `linked`, `copied` or `converted` for the weights), `kept` or `hashed`.

```sh
# The final model of a run: <RUNS_DIR>/<RUN_NAME>.packages/<RUN_NAME>-final
r2s2r train starvla export <RUNS_DIR>/<RUN_NAME>

# One checkpoint
r2s2r train starvla export <RUNS_DIR>/<RUN_NAME>/checkpoints/steps_2199_model.safetensors

# Some steps, or all of them (again later to add the newer checkpoints)
r2s2r train starvla export <RUNS_DIR>/<RUN_NAME> --steps 2199,4398
r2s2r train starvla export <RUNS_DIR>/<RUN_NAME> --steps all

# The newest checkpoint while training still runs
r2s2r train starvla export <RUNS_DIR>/<RUN_NAME> --steps latest

# One package with a fixed name, into another folder
r2s2r train starvla export <RUNS_DIR>/<RUN_NAME> --to <PACKAGES_DIR> --model-id pi05-basket-v3
```

**The weights' SHA-256.** A package with it is checked against it every time it is loaded, which catches weights that were damaged, replaced or changed in place (a hard-linked file changes in both places). A package without it is exported in seconds, and the server serves it with a warning and without the check. Add the digest before a package is passed on or registered in `manifests/`; on an existing package, `--hash` only adds it:

```sh
r2s2r train starvla export <RUNS_DIR>/<RUN_NAME>.packages/<RUN_NAME>-s4398 --hash
r2s2r train starvla export <RUNS_DIR>/<RUN_NAME> --steps all --hash    # every package of the run
```

**The model id** is the name the server reports in its handshake. The StarVLA station client does not check it today; a station that is to check which model it talks to needs a name that stays the same across retraining, so give a package meant for the robot one with `--model-id`.

#### Preparing an export for external review

Select one ACT, π0 or π0.5 checkpoint. Choose a public identifier and a fresh destination.
The command below writes `REVIEW_DIR/pi05-example`. Adding `--hash` to an existing package
leaves its metadata and any tokenizer untouched.

```sh
r2s2r train starvla export RUN_DIR --for-sharing --to REVIEW_DIR --model-id pi05-example
```

A review package uses an independent copy of the safetensors weights. Allow space for
one full checkpoint and time to verify both files by SHA-256. Updating the original
checkpoint later leaves the review package untouched.

The review package keeps the runtime settings, state and action normalisation vectors,
request layout when known and the weights digest. It omits run and checkpoint names, dataset
paths, task texts, dataset counts, the full training configuration and the tokenizer file.
The exporter refuses unsupported frameworks, a separately configured PaliGemma backbone
and extra safetensors metadata. It does not assign redistribution rights. Check the base
model, training data, normalisation vectors, tokenizer and applicable notices before sharing.

For π0 and π0.5, obtain the matching tokenizer independently and provide its local path
when serving. The review package alone cannot tokenize requests.

```sh
r2s2r serve starvla REVIEW_DIR/pi05-example --host 127.0.0.1 \
    --config-override framework.tokenizer.model_path=/path/to/authorized/tokenizer.model
```

#### Serve

```text
r2s2r serve starvla PACKAGE [--port 10093] [--host 0.0.0.0] [--seed 42] [--no-bf16]
    [--cuda-graph] [--config-override KEY=VALUE ...]
```

| Argument | Meaning | Default |
|---|---|---|
| `PACKAGE` | A package folder written by `export` | required |
| `--port` | The port the server listens on; the station's model file names it in `policy.port` | 10093 |
| `--host` | The address it listens on: `0.0.0.0` for every network interface, `127.0.0.1` for this machine only. The server has no authentication: expose it only on trusted networks | `0.0.0.0` |
| `--seed` | The random seed. π0.5 starts each action chunk from noise, so a fixed seed gives the same answer to the same request | 42 |
| `--no-bf16` | Run in float32 instead of bfloat16: slower and more memory | off |
| `--cuda-graph` | Faster π0.5 inference with a CUDA graph. Needs the optional patch in `requirements/patches/optional/` and bfloat16 | off |
| `--config-override` | Change one setting of the package's `config.yaml` when the model is built, for example `framework.num_inference_steps=5`; repeatable | none |

The server uses one GPU; choose it with `CUDA_VISIBLE_DEVICES`:

```sh
CUDA_VISIBLE_DEVICES=0 r2s2r serve starvla <RUNS_DIR>/<RUN_NAME>.packages/<RUN_NAME>-final --port 10093
```

Before it serves, it checks the package: the card, the weights against their SHA-256 when the card has one, the chunk length of the model it builds against the card, and the tokenizer (the package's own copy). Its handshake reports the model id, the chunk length, the action and state keys and the control rate; the station client refuses a server whose control rate differs from the one its model file expects. For every request it refuses images of another size than the training images when the card records that size, and it gives the state only to a policy trained with it. Connecting the station: [`stations/piper_dual/usage.md`](../../../../stations/piper_dual/usage.md), section 4.

## Put here

- `cli.py`: `python -m r2s2r.train.starvla.cli view|train|export` (entry `r2s2r.train.starvla.cli:main`).
- `view.py`: the whitelisted view of a dataset in which `meta/modality.json` is generated and StarVLA writes its caches. "Local" in *local view* means that it is not the downloaded dataset; with several machines it lives on storage they share.
- `entry.py`: the training process started by `accelerate launch -m`; it registers the dual-PiPER data config and runs StarVLA's trainer.
- `export.py`: checkpoints of a training run → policy packages (`r2s2r.policies.starvla.package`): choosing checkpoints, naming packages, hard-linking the weights, the card.
- `configs/`: training config templates of the built-in recipe (a resource folder). `pi05_piper_dual_qpos_20hz_h30.yaml` trains π0.5; it holds nothing task-specific, and its paths and step counts are placeholders given per run.

## Do not put here

- Copies or forks of StarVLA.
- Changes to the source dataset.

## Rules

- StarVLA's LeRobot loader has `v2.0` and `v3.0` branches; v2.1 data goes through `v2.0`.
- StarVLA reads `meta/modality.json` and writes `meta/stats_gr00t.json` and `meta/steps_data_index.pkl`, loading the latter with `pickle.load` when present. Generate these files only in the local view; never upload `.pkl`.
- Several machines may build the same view at the same time: an existing link that leads to the source is accepted, generated files are replaced atomically, and the marker `meta/r2s2r_view.json` is written first. The marker names the source dataset and its episode count, frame count and task texts; `export.py` copies them into the card.
- The view shows only whitelisted files (`meta/` metadata, `data/**/episode_*.parquet`, `videos/**/episode_*.mp4`). `meta/` is a real folder with one link per metadata file: StarVLA writes its caches there and reads a pickle from nowhere else. `data` and `videos` are each one link to the source folder while everything in that folder is whitelisted, so a view of any size takes a few folder listings to build or check; a link per file costs several requests per file on a network file system, on every machine at every start. StarVLA computes its statistics from every parquet file under `data/`, so a folder that holds anything else (a note, a pickle, another parquet file, a link to a folder) is linked file by file instead. This is checked at every start. A view that already holds a real `data` or `videos` folder keeps its links per file; delete the view to have it built anew. Pickle files in the source (for example a `meta/steps_data_index.pkl` that StarVLA wrote when it was once pointed at the dataset itself) are never linked and are reported with a warning. It refuses a view that holds a pickle other than StarVLA's step cache, which it removes on reuse. Refreshing a view also removes its cached statistics and dangling links to deleted source files.
- A StarVLA run names its data mix in `config.yaml` (`datasets.vla_data.data_mix`). The entries of its `dataset_statistics.json` are named after the embodiment tag (`new_embodiment` for the dual-PiPER data config), not after the data config. `export.py` reads the former to refuse a run of another data mix.
- The model must predict the 30 steps that a chunk of the data config holds. StarVLA's frameworks name that setting differently: `framework.action_horizon` (π0, π0.5), `framework.chunk_size` (ACT), `framework.action_model.action_horizon` (the others). `cli.py train` sets all three, and `export.py` refuses a model of another chunk length: StarVLA trains such a model without an error, on chunks padded with zeros (π0.5) or cut to their last steps.
- StarVLA's `config.yaml` of a run holds only the settings its main process read. What the data-loader workers read (`datasets.vla_data.image_size`, `include_state`) is only in `config.full.yaml`; when a config leaves them out, StarVLA resizes every image to 224 × 224 and trains without the state. `export.py` reads both from `config.full.yaml` into the card (`starvla.image_size`, `starvla.include_state`) and copies the file only for internal packages. It reads the framework and chunk length from `config.yaml`; `r2s2r serve starvla` then refuses images of another size and gives the state only to a policy trained with it. A run without `config.full.yaml` exports with a warning and a card without these two fields.
- For internal exports, `export.py` copies the tokenizer that `framework.tokenizer.model_path` names (π0, π0.5) into the package as `tokenizer.model`, and the server uses that copy, so a package runs on a machine that does not have the training machine's paths. Exported where the tokenizer is missing, the package goes without it and is served with `--config-override framework.tokenizer.model_path=<path>`. The tokenizer is PaliGemma's: a package that holds it, like the weights trained from the π0.5 base, stays under the Gemma Terms of Use when it is passed on (`third_party.yaml`).
- For internal exports, the card's `source` names the run, the checkpoint (its path in the run) and its step or `final`, the dataset of the view, this package's version and, where they are Git checkouts, the commits of this repository and of StarVLA. `export.py` uses `run` and `checkpoint` to tell a package it already wrote from anything else in the way.
- An internal package hard-links the safetensors checkpoint when possible and copies it across file systems. A review package always uses a separate file and checks the tensor names, descriptors, byte layout and digest. Only a `.pt` checkpoint is loaded by StarVLA, to convert it. The SHA-256 is computed with `--hash` or `--for-sharing`. `load_package` accepts a card without it, with a warning.
- Changes to StarVLA itself go into a patch in [`requirements/patches/`](../../../../requirements/patches/README.md) and upstream, never into a copy here.

## Imports

- May import: Layers 1–3: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators`, `r2s2r.policies` (here: `r2s2r.policies.starvla`).
- Must not import: Sibling stage engines (`r2s2r.real2sim`, `r2s2r.collect`, `r2s2r.serve`, `r2s2r.deploy`, `r2s2r.code_policy`) or the task and CLI wiring.
- Dependency: StarVLA at the commit pinned in [`requirements/upstreams.yaml`](../../../../requirements/upstreams.yaml) plus our patches; install it with `python tools/upstreams.py install starvla`. StarVLA lists its runtime packages in its own `requirements.txt`.

## Status

V1.0 includes data views, upstream training dispatch on one or several machines, and export of a run's checkpoints as safetensors packages for the dual-PiPER recipe. Reproducing a training run requires a dataset, the π0.5 base checkpoint and the PaliGemma tokenizer. Checked on 2026-12-09 with π0.5 on shared NFS storage: one GPU and two machines with one GPU each over Ethernet (frozen backbone, 4 steps), and two machines with eight GPUs each over RDMA (full fine-tuning, batch 10 per GPU, 200 steps). Five or more machines and a complete multi-epoch run were not part of these checks.
