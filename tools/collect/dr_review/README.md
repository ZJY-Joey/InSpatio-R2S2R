# `tools/collect/dr_review/`

Domain randomization review: render every randomization case and check the sampled values.

## Purpose

Turns randomization terms on group by group in Isaac Lab, renders the three cameras, reads physics back and checks the results against a reference, so a refactor cannot change sampling unnoticed (guide: [`docs/collect/tools.md`](../../../docs/collect/tools.md)).

## Put here

- `cases.py`: the review cases (no simulator).
- `review.py`: runs the cases in Isaac Sim (`tools/collect/isaac.sh tools/collect/dr_review/review.py`).
- `compare.py`: the checks of a review, and the reference writer (no simulator).
- `reference/`: the recorded sampled values.

## Do not put here

- Randomization code → `src/r2s2r/simulators/isaac/` and the task configs in `src/r2s2r/tasks/`.
- Review output → `runs/dr_review/` (not in git).

## Rules

- Regenerate the reference only after an intended randomization change, with all cases (`review.py --update-reference`).

## Imports

- May import `r2s2r` and `tools.collect.dr_review`; nothing imports this folder.

## Status

V1.0: `review.py` runs the registered cases and writes images and check results.
