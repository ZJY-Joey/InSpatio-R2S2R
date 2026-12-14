# `tools/collect/expert_eval/`

Evaluation harness and diagnostics for data-collection experts.

## Purpose

Measures how often an expert can plan (offline, pinocchio only) and succeed in physics (Isaac Lab) over fixed layouts, and classifies failures.

## Put here

- `run_eval.py`: `tools/collect/isaac.sh -m tools.collect.expert_eval.run_eval offline|physics|summarize ...`.
- `metrics.py`: physical, collision, smoothness and failure diagnostics of recorded trajectories (no simulator).
- `failure_category.py`: the failure category of an episode, from the failure record the collector wrote. It imports only the standard library, so `tests/unit/collect/test_failure_category.py` runs without the assets.

## Do not put here

- Experts → `src/r2s2r/collect/experts/` and `src/r2s2r/tasks/<task>/expert.py`.
- Evaluation output → `runs/expert_eval/` (not in git).

## Rules

- Results quoted elsewhere state successes, attempts and conditions (AGENTS.md rule 22) and are simulation results.

## Imports

- May import `r2s2r` and `tools.collect.expert_eval`; nothing imports this folder.

## Status

V1.0: expert evaluation includes failure categorization for English and historical Chinese log messages.
