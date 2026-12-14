# `tools/`

Developer and release tooling.

## Purpose

Scripts that keep the repository and its artifacts consistent.

## Put here

- `repo_checks.py`: layout, hygiene (secrets, internal links, local paths, private IPs, e-mail addresses), Markdown links and the third-party registry. CI runs `python tools/repo_checks.py all`; pre-commit runs its `precommit` subset.
- The PiPER workcell under `stations/piper_dual/assets/` requires an exact manifest hash and a matching checksum for every listed file. Changes require a new provenance review.
- Before distributing a source ZIP, run `python tools/repo_checks.py archive PATH_TO_ZIP` in the same clean checkout. The ZIP must contain a directory named after the archive stem, with the tracked files, technical report and citation.
- `upstreams.py`: checks out an upstream at the commit pinned in `requirements/upstreams.yaml`, applies our patches from `requirements/patches/`, verifies the result and installs it (AGENTS.md rule 14).
- `image/`: build the optional station container.
- `collect/`: launch Isaac Lab, fetch authorized inputs and inspect collection runs.
- `reference_assets.py` verifies and installs the [external reference descriptions](../manifests/README.md#reference-descriptions) from an authorized directory.

## Do not put here

- Library code → `src/r2s2r/`.
- Tutorials → `examples/`.

## Rules

- Tools must not need credentials stored in the repository.
- `python tools/repo_checks.py scope` checks tracked files before release. It also runs in
  `precommit` and `all`, and `archive` applies the same rules to the ZIP contents. Keep weights,
  recorded datasets, model packs and archives on the dataset or model hubs, even when small.
- Keep documentation images directly under `docs/assets/`. Changes to the reviewed model fixtures
  (`PUBLIC_MODELS`), policy entry points (`POLICY_ENTRIES`) or training and serving CLI choices
  require review in `repo_checks.py`. Names in object catalogs and prose do not select policies.
  Path, suffix and file-header checks complement the known asset digests. Review provenance and
  distribution rights separately.

## Imports

- Tools may import `r2s2r`; `r2s2r` never imports tools.

## Status

See the [collection tools](collect/README.md) and [station image guide](image/README.md) for the supported V1.0 workflows.
