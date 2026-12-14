# `tools/collect/dr_review/reference/`

The reference of the domain randomization review.

## Purpose

Holds the settings and sampled values of every review case, which `compare.py` compares a new review with.

## Put here

- `sampled_values.json`: written by `review.py --update-reference`.

## Do not put here

- Images, physics readbacks or anything machine-specific (paths are normalised by `compare.py`).

## Rules

- Change it only by regenerating it after an intended randomization change; review the images first.

## Imports

- Not applicable: this directory holds no Python code.

## Status

V1.0: `sampled_values.json` records the randomization samples used for regression checks.
