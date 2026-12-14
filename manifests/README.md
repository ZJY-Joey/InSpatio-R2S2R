# `manifests/`

Index of artifacts stored outside git.

## Purpose

Records the identities of external assets, world packages, datasets and policies.

## Put here

- One entry per artifact: id, repository on each mirror, revision, sha256, license.
- [reference_assets.sha256](reference_assets.sha256) lists the six externally supplied robot and retail descriptions by repository-relative path.

## Do not put here

- The artifacts themselves: binaries never go into git.

## Rules

- Entry ids: `<kind>/<name>`, kind `world`, `dataset`, `policy` or `asset`, name in kebab-case. A name derived from a task id replaces `_` with `-`, for example `dataset/pick-place-basket-sim`.
- Store object packages, metadata and LeRobot trajectories together on each dataset mirror. Register each published artifact’s path, exact revision for each platform, digest and license separately. Policies use model repositories.
- When uploading datasets, exclude StarVLA's local caches (`meta/stats_gr00t.json`, `meta/steps_data_index.pkl`). Never upload `.pkl`.
- Default configurations reference only artifacts whose licenses allow commercial use and redistribution.

## Imports

- Not applicable: this directory holds no Python code.

## Object packages

[Hugging Face](https://huggingface.co/datasets/inspatio/R2S2R) and [ModelScope](https://www.modelscope.cn/datasets/InSpatio/R2S2R) host the same 1,218 object packages. See the [object license](https://huggingface.co/datasets/inspatio/R2S2R/blob/main/objects/LICENSE) for attribution terms.

### Download and verify

Choose one source and run its commands from the repository root in an active Python environment. Both sources allow anonymous downloads.

**Hugging Face** (default) uses the `hf` CLI.

```sh
uv pip install -e . "pyarrow>=14.0.1" "huggingface-hub>=1"
r2s2r assets fetch
r2s2r assets verify
```

**ModelScope** (`--source ms` or `--source modelscope`) uses HTTPS directly. No ModelScope SDK or CLI is required.

```sh
uv pip install -e . "pyarrow>=14.0.1"
r2s2r assets fetch --source ms
r2s2r assets verify
```

Both examples install the 32 paper objects in `~/r2s2r-data/V1.0/paper/`. The following examples use Hugging Face. To use ModelScope, add `--source ms` to **fetch only**. Verification runs offline.

### Individual objects

Look up `object_id` in the [Hugging Face catalog](https://huggingface.co/datasets/inspatio/R2S2R/resolve/b55ed8110c49dcb213a4a52eba2279dbb91ef213/metadata/objects.parquet) or [ModelScope catalog](https://www.modelscope.cn/datasets/InSpatio/R2S2R/resolve/c6a0a7d62088832e74a116a05c80b7a420aa58dc/metadata/objects.parquet). Pass one or more IDs to download only those objects. For example, select the cookie box and spray bottle.

```sh
r2s2r assets fetch --ids obj_000767 obj_000578
r2s2r assets verify --ids obj_000767 obj_000578
```

Use the same IDs for both commands, in any order. Each selection has a separate directory. The JSON result reports its path in `root`.

### Full catalog

The full download contains 1,218 packages (3.10 GB of ZIPs, about 7.20 GB including the extracted files). Allow extra space for temporary files.

```sh
r2s2r assets fetch --subset all
r2s2r assets verify --subset all
```

### Paper object packages

The CLI uses `paper_role` to select the paper splits. Choose either `--ids` or `--subset`. Use the same selection for downloading and verification.

| Subset | Catalog roles | Objects |
|---|---|---|
| `train` | `train_id` | 22 |
| `ood` | `simulation_ood` | 10 |
| `paper` (default) | Both | 32 |

```sh
r2s2r assets fetch --subset ood
r2s2r assets verify --subset ood
```

### Storage and verification

Named subsets use `~/r2s2r-data/V1.0/<subset>/`. A single ID uses its own name. Multiple IDs share a directory named after a hash of the sorted selection. To choose another location, pass the same `--root` outside Git to both commands. Use separate roots if you download the same selection from both sources. A repeated fetch verifies existing files without overwriting them.

The importer checks the catalog SHA-256 before reading it, then checks each ZIP's size and SHA-256 and the hash of `model.usdc`. Unpacked models, textures and materials live under `assets/objects/products/<object_id>/`. Keep the catalog and ZIPs in `metadata/` and `objects/` so offline verification can check every extracted file. The paper subset takes about 225 MiB.

### Local copies and other revisions

A local source needs the catalog and selected ZIPs at their original relative paths. Choose a destination outside that source directory. For example, a complete `paper` download can supply an offline `train` installation.

```sh
r2s2r assets fetch --source local --local-dir "$HOME/r2s2r-data/V1.0/paper" --subset train
r2s2r assets verify --subset train
```

For another trusted catalog, pass both `--revision` and `--catalog-sha256` to the hub fetch. Use a new destination and pass the same digest to `verify`. Local imports only need the digest. The earlier flag `--manifest-sha256` is an alias for the Parquet digest.

### Convert objects to MuJoCo

With Python 3.12, install the converter dependencies in the same environment as the CLI. This example starts with two public objects.

```sh
uv pip install -e ".[mujoco]" -c requirements/desktop.txt "pyarrow>=14.0.1" "trimesh>=4.11,<6" usd-core
r2s2r assets fetch --source ms --ids obj_000022 obj_000010
r2s2r assets convert --target mujoco --ids obj_000022 obj_000010 \
  --out "$HOME/r2s2r-data/V1.0/mujoco-objects"
```

Conversion verifies the download offline. Repeat the ID list from `fetch`. If you downloaded a named subset, use its name and optionally select objects within it, for example `--subset paper --ids obj_000022`. Supply `--root` if you changed the download directory. Choose a new output directory outside Git and the original download.

Open `<object_id>/model.xml` in MuJoCo with the generated meshes and textures alongside it. Each free body also has a `product.zip` for task assembly. Check `conversion.json` for the source hashes, physical properties and warnings. MuJoCo uses a different contact model and renderer. The converter maps the dynamic friction coefficient to sliding friction. Translucent materials may look different from Isaac Sim.

### Run the basket expert in Isaac Sim

For the example below, download the default paper subset and use a [configured Isaac Lab environment](../docs/collect/getting_started.md#environment-setup) with PyArrow, OpenUSD and Pinocchio. The [bundled simulation workcell](../stations/piper_dual/README.md#simulation-workcell) supplies the robot, scene, basket and calibration. To use your own compatible export, pass `--station /path/to/export` to the staging tool. Run one simulated episode per object from the repository root.

```sh
export R2S2R_ASSET_ROOT="$HOME/r2s2r-data/V1.0/expert-cell"
python -m tools.collect.stage_paper_objects --out "$R2S2R_ASSET_ROOT" \
  --ids obj_000002 obj_000010 obj_000028
r2s2r collect plan --task pick_place_basket_workspace --run runs/paper --count 3 --seed 0
HEADLESS=1 r2s2r collect physics --run runs/paper --max-attempts 2 --max-layout-rejections 8
```

For a full download, add `--subset all` to the staging command and use `--ids` to select the objects for the workcell. For a download made with `assets fetch --ids`, pass `--subset ids` to the staging command and repeat the full list of downloaded IDs. If you changed the download directory, pass the same `--root`. The expert example is tested on the three IDs above. Other objects may need different grasp or placement settings.

Inspect `runs/paper/episodes/*/physics.json` for the object ID, attempts and final success checks. Successful episodes also contain `physics.npz` with actions, joint positions, finger contact forces and object poses. Use `HEADLESS=1 r2s2r collect render --run runs/paper` for RGB replay. Keep these test episodes separate from training data.

The workspace task uses the original collection workcell with public object IDs and samples clean layouts. It does not reproduce the original SKU-specific pose distribution or the paper benchmark. Use a fresh output and run directory for each new selection. The [reference collection setup](../docs/collect/getting_started.md#environment-setup) and [Object OOD importer](../docs/collect/tools.md#import_object_oodpy) use their own asset formats.

The two [retail metadata files](../examples/02_piper_workcell/code_policy_piper_retail/README.md#1-load-the-original-experiment-files) use a separate checksum list and fetch command. They are independent of the model packages.

### Registering a mirror

[The release record](paper_objects.json) pins each source’s commit and catalog SHA-256 separately. Only the Hugging Face catalog includes `preview_path` and `preview_sha256`. All 26 shared columns match, including the object IDs and ZIP hashes. Offline verification, local imports and the Isaac Sim staging tool recognize either registered catalog.

For each update, check the license and compare the catalog digest with the source’s `checksums.sha256`. Confirm that the IDs, splits and package hashes match across sources, then test a fresh download and offline verification from each. Keep the catalog and packages outside Git.

## Reference descriptions

The [desktop example](../examples/01_desktop_quickstart/README.md) uses a procedural arm. The [public PiPER example](../examples/02_piper_workcell/code_policy_piper_retail/README.md#public-mujoco-example) builds its MuJoCo models from the bundled workcell. Both examples skip this section.

For station setup or the original retail experiment, arrange the local files under a common root using the paths in [the checksum list](reference_assets.sha256). See the [third-party registry](../THIRD_PARTY.md) for component licenses.

Run only the group you need from the repository root. Use an editable checkout so the station reads the files installed beside the source code.

```sh
# PiPER kinematics, PiPER visualization and the UR5e/AG95 description
python tools/reference_assets.py install --group robots --source /path/to/reference-root
python tools/reference_assets.py check --group robots

# Retail MuJoCo models for the robot, workcell and shallow basket
python tools/reference_assets.py install --group retail --source /path/to/reference-root
python tools/reference_assets.py check --group retail
```

The installer checks SHA-256 before copying, refuses to replace different files and checks the installed group again. Git ignores these local copies, and the source ZIP excludes them. For a station container, mount the approved descriptions at the same paths under `/opt/r2s2r` at runtime. See the [station setup](../stations/piper_dual/setup.md) for visual meshes and the [original retail experiment](../examples/02_piper_workcell/code_policy_piper_retail/README.md#original-retail-experiment) for its separate mesh and product pack. Recorded data stays in a user-supplied [replay directory](../docs/deploy/README.md#offline-replay).

## Status

V1.0: The reference checksums are available for offline verification.
