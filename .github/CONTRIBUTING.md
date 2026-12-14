# Contributing

This guide covers code style, checks, branches, reviews and releases. Where things go is defined by the [directory conventions](../skills/r2s2r-directory-conventions/SKILL.md), summarized in [docs/architecture.md](../docs/architecture.md); coding agents start with [AGENTS.md](../AGENTS.md).

## Set up

The package supports Python 3.10 and newer. StarVLA uses Python 3.10. Use Python 3.12 for the reference station, the development environment, CI and Isaac Sim 6.2.

For development, install the tools and the extras exercised by the fast and MuJoCo suites, with uv (pip cannot install the `runtime` extra: it pins jaxls by commit and pyroki asks for jaxls without one).

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev,runtime,piper,mujoco]" -c requirements/dev.txt
pre-commit install
```

## Run the checks

Run every check below before you open a pull request. [CI](workflows/ci.yml) runs static checks, selected CPU regression tests, the clean station install and the StarVLA entry points on each pull request and push to `main`. Include the full local test result in the pull request.

| Check | Command | What it enforces |
|---|---|---|
| Format | `ruff format .` | One code style, line length 100 |
| Lint | `ruff check .` | Errors, import order, naming, pathlib, simplifications, no `print` in `src/`, no pickle |
| Dependency layers | `lint-imports` | The five layers; independent stage modules; station packages free of torch, policies, training, serving and the code-policy harness; contracts and dataset I/O free of torch and simulators |
| CPU regression tests | the `cpu-regressions` job in `ci.yml` | Source archives, dependency registry, asset checks, evaluation identity, report privacy and simulated server requests |
| Full local test suites | `pytest -m "fast or mujoco"` | Tests that need no Isaac, GPU or robot |
| Repository conventions | `python tools/repo_checks.py all` | Directory READMEs and names, forbidden paths, file sizes, no pickles, no secrets or internal links, Markdown links, the third-party registry |
| Clean station install | the `station` job in `ci.yml` | `.[runtime,piper]` installs and imports without torch |

`pre-commit` runs formatting, linting and the repository checks before each commit. `pre-commit run --all-files` runs them on everything.

## Code style

- Python 3.10-compatible syntax, but type aliases and generics without PEP 695 (`type X = ...`, `class C[T]`): ruff's UP040, UP046 and UP047 are off, because the `type` statement makes a `TypeAliasType` at run time. Type hints on public functions; Google-style docstrings on public modules, classes and functions (not enforced by CI yet).
- `logging` instead of `print` in `src/`; `print` is fine in `tools/`, `tests/` and `examples/`.
- `pathlib` instead of `os.path`.
- Absolute imports; no relative imports that climb out of a package.
- No pickle anywhere: weights in safetensors, messages and files in JSON or msgpack.
- Import heavy dependencies (Isaac, MuJoCo, torch, StarVLA, robot SDKs) inside the function or module that needs them.
- English for code, identifiers, comments, docstrings, log and error messages. Strings that are data (dataset fields, manifest keys and values such as `label_zh`, instruction templates) keep their language.

## Tests

- Every test carries an environment marker: `fast` (CPU only), `mujoco`, `isaac`, `gpu` or `real`. A test without one fails collection.
- Run all `fast` and `mujoco` tests locally before every pull request. Run `isaac`, `gpu` and `real` tests on internal machines and record real-robot results in `docs/results/`.
- `tests/unit/` mirrors `src/r2s2r/`: tests for `src/r2s2r/<pkg>/<module>.py` go in `tests/unit/<pkg>/test_<module>.py`. Package-wide checks sit directly in `tests/unit/`.
- Fixtures stay tiny and are never `.pkl`.

## Branches, commits and pull requests

- Branch names: `<area>/<topic>`, for example `collect/lighting-randomizer`.
- Commit messages: imperative English, optionally prefixed with the area, for example `collect: add lighting randomizer`.
- One concern per pull request. Fill in the pull request template, including how you verified the change; write "not run" for anything you did not run.
- Request review from each [affected area owner](../skills/r2s2r-directory-conventions/SKILL.md#91-ownership-by-area) manually. [CODEOWNERS](CODEOWNERS) is a commented template. If the reviewer is unclear, ask the integration owner to route the PR.
- Merge after owner review, CI and local tests pass. Prefer squash merges.
- Never skip, re-mark or ignore a failing check to get CI green. Changes to the checks themselves (`.github/workflows/`, the Import Linter, Ruff and pytest settings in `pyproject.toml`, `tools/repo_checks.py`, `.pre-commit-config.yaml`) go in their own pull request, reviewed by the integration owner. Details: directory conventions, section 9.5.
- Do not rewrite the history of `main` once others have pulled it.

## Dependencies and licenses

1. Add the dependency to the extra of the machine role that needs it in `pyproject.toml`. Keep the core dependencies empty or tiny; never add torch to `runtime` or `piper`.
2. Register it in `third_party.yaml` with its license, version, source and PyPI name, then run `python tools/repo_checks.py third-party --write-md`.
3. Record versions that passed the checks in `requirements/<role>.txt`.

Default configurations use only components whose licenses allow commercial use and redistribution.

## Releases

Record the reviewed commit before tagging a source release.

- [ ] Match the tag, `__version__` in `src/r2s2r/__init__.py`, the root README and the [release notes](../CHANGELOG.md). For V1.0, `r2s2r --version` must print `r2s2r V1.0`.
- [ ] Run the [repository checks](#run-the-checks) and the [desktop quickstart](../README.md#desktop-quickstart) from a clean checkout. Record skipped tests and confirm that CI passed on the reviewed commit.
- [ ] Check the source ZIP against the [release scope](../CHANGELOG.md#external-inputs-and-redistribution). Verify its checksum, licenses and notices. Keep local assets, recorded episodes, weights and trial bundles out of the archive.
- [ ] Open the [technical report](../docs/InSpatio-R2S2R.pdf) from the root README in the extracted ZIP. Check [CITATION.cff](../CITATION.cff) and the release notes against the intended repository and tag.
- [ ] Review the report and [documentation media](../docs/assets/README.md) for redistribution rights and sensitive details. Keep the approval record with the release evidence, outside the public tree.
- [ ] For a public source snapshot, export only the reviewed files into a new repository without development history. Verify that the public tree matches the approved snapshot.
- [ ] Review the [PiPER hardware release checks](../examples/02_piper_workcell/README.md#hardware-release-checks) for the candidate revision and reference station configuration. Record the evidence reference, tested revision, conditions and outcome for each check. Flag gaps for the deployment owner. Both checks must pass before public release. Keep raw logs and station identifiers outside Git.

Push the exact version tag (for example, `V1.0`) to the intended release repository only after approval. Review the [release workflow](workflows/release.yml) output and attached source files before publishing the draft.

## Real-robot safety

Never weaken or bypass station-side protection, including for demos. New policies go through staged release: shadow (compute only), then low-speed supervised, then normal.
