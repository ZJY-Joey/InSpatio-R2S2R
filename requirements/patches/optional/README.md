# `requirements/patches/optional/`

Patches to pinned upstream projects that nothing installs by default.

## Purpose

Keeps changes that only some users want (for example a faster inference path that changes how a model runs) next to the patches that are always applied, without making them part of the pinned source.

## Put here

- `starvla-0002-pi05-cuda-graph-inference.patch`: lossless CUDA Graph inference for single BF16 π0.5 requests. It applies after `../starvla-0001-piper-deployment.patch`; the graph stays off unless `r2s2r serve starvla --cuda-graph` turns it on.

## Do not put here

- Patches every install needs → `requirements/patches/`.
- Copies of upstream files or whole projects.

## Rules

- `tools/upstreams.py` only applies `requirements/patches/<name>-<NNNN>-<topic>.patch`; it never reads this folder, and the `tree` in `requirements/upstreams.yaml` does not include these patches.
- To use one, prepare the source (`python tools/upstreams.py prepare <name>`), then `git apply` the patch in that source before installing it. The result no longer matches the recorded tree, so `prepare` refuses to reuse that directory afterwards; prepare a fresh one to go back.
- The naming and description rules of `requirements/patches/README.md` apply here too.

## Imports

- Not applicable: this directory holds no Python code.

## Status

V1.0: one optional StarVLA patch, not proposed upstream yet. Route A (π0.5) runs eager without it.
