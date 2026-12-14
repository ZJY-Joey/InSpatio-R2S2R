# `requirements/patches/`

Our changes to pinned upstream projects that are not merged upstream yet.

## Purpose

Carries the few changes we need on top of an upstream commit pinned in [`upstreams.yaml`](../upstreams.yaml), so that the upstream project itself is never copied into this repository (AGENTS.md rule 14). `python tools/upstreams.py install <name>` applies them.

The StarVLA patches include upstream context. [NOTICE](../../NOTICE) lists the file-specific
credits for each patch and the full StarVLA license at the [pinned revision](../upstreams.yaml).
The [Apache-2.0 text](../../LICENSE) applies to the upstream files identified as Apache-2.0
in those notices.

New external checkouts fetch the pinned commit and its parent. Applying the patches leaves
those commits separate. Existing verified checkouts are reused without changing their history.

## Put here

- One file per change, named `<name>-<NNNN>-<topic>.patch`: `<name>` is the entry in `upstreams.yaml`, `<NNNN>` the order in which the patches apply.
- `starvla-0001-piper-deployment.patch`: optional training-time state dropout, ACT's `action_horizon` for policy servers, a CosmoPredict2PI configuration fix. The dual-Piper data config, policy server and guide it used to add now live in this repository (`src/r2s2r/policies/starvla/`, `src/r2s2r/serve/starvla.py`, `src/r2s2r/train/starvla/`).
- `starvla-0003-shared-cache-visibility.patch`: on the other nodes of a multi-node run, the dataset loader waits for the statistics and step-index caches that rank 0 wrote to become visible on a shared file system (NFS) before it reads them. The number 0002 is taken by the optional patch.
- `optional/`: patches that `tools/upstreams.py` does not apply and that the recorded `tree` does not include (see its README).

## Do not put here

- Copies of upstream files or whole projects.
- Changes to this repository's own code.

## Rules

- A patch starts with a short description (the change, the commit it came from, its upstream status) followed by `git diff` output. `git apply` ignores the description.
- Write patches with `git -c diff.suppressBlankEmpty=true diff`, so that they hold no trailing whitespace for the pre-commit hooks to strip.
- To change or add a patch, run `python tools/upstreams.py prepare <name>`, edit the source it prepares, save `git diff` of your edits as the next patch, then move that source away and prepare again. The command reports the tree id of the new result; record it as `tree` in `upstreams.yaml` only if the change is intended.
- Propose each patch upstream and note the pull request in its description. Delete the patch once the pinned commit contains the change.

## Imports

- Not applicable: this directory holds no Python code.

## Status

V1.0: StarVLA carries two patches, plus one optional patch in `optional/`; none is proposed upstream yet. The recorded `tree` was recomputed on 2026-12-11 for commit `eb4511803ed8` with `starvla-0001` and `starvla-0003` applied. Other files here: the patches above and `optional/`.
