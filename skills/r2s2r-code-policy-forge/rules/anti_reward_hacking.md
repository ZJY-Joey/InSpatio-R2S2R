---
name: anti-reward-hacking
trigger: always_on
description: >-
  Prevents modifying task_contract.yaml thresholds, hidden judges, or sealed held-out
  seeds during autonomous policy optimization, and enforces hash-linked ledger integrity.
---

# Anti-Reward-Hacking & Sealed Evaluation Integrity Rules

Inspired by `real2worlds2real/policy_development`, these rules guarantee that passing a gate reflects real physical competence rather than overfitting or gaming the benchmark.

## 1. Contract & Judge Immutability
- **Never weaken `task_contract.yaml` acceptance thresholds, perturbation tiers, or forbidden-behavior checks** to make a struggling policy pass.
- **Never alter object geometry, collision shapes, friction, container size, or hidden success predicates** merely to raise simulator scores. Only adjust simulation parameters when backed by a concrete physical-fidelity discrepancy documented against the real asset/hardware.
- **Never silently fork derivative task folders (such as `epochs/...`, `v2/...`, `relaxed/...`) with modified `backend.py`, altered physics/friction, or weaker safety checks** to bypass `binding.json` integrity! If a genuine simulator bug or physical-fidelity defect is discovered in `backend.py` (for example, an unphysical `0.005 N` contact-noise false positive), **STOP, document the exact evidence for the human operator, obtain explicit human approval**, fix the single authoritative `backend.py` in place, and re-bind cleanly via `r2s2r code-policy validate <task_dir> --rebind`.
- Every evaluation binds to the SHA-256 digest of `task_contract.yaml` and `backend.py` (`binding.json`). If a user legitimately updates requirements, explicitly re-bind via `r2s2r code-policy validate <task_dir> --rebind` and start a clean ledger epoch.

## 2. Strict Dev vs. Sealed Held-Out Separation
- During autonomous policy iteration, iterate ONLY against `--split dev` (open development seeds + adversarial stress regimes).
- **Never inspect, tune per-seed hyperparameters on, or hardcode poses from `--split sealed`.**
- Run `r2s2r code-policy gate <task_dir> --policy <path> --split sealed` only after `--split dev` clears every threshold with margin.
- `r2s2r code-policy freeze` refuses to export a production bundle into `deliverables/` unless:
  1. Contract SHA-256 matches `binding.json`,
  2. Sealed held-out evaluation ran cleanly against the exact candidate file SHA-256,
  3. Every acceptance criterion and safety invariant passed (`100%` container/safety invariants, latency budget `ms/step`, aggregate & per-regime pass rates).
- **Supervised Intermediate Trials (`export-trial`)**: if the human operator explicitly asks to preview an intermediate candidate on real hardware while optimization continues, ONLY use `r2s2r code-policy export-trial --allow-unsealed-trial` (which isolates output into `trials/<run_id>_trial/`, requires `100%` safety on tested `dev` episodes, and keeps `deliverables/` and `freeze` 100% untouched). Never claim a `trials/` bundle passed the sealed gate.

## 3. Immutable Evidence & Visual Verification
- Never delete or edit entries in `campaign_ledger.jsonl` (each row is hash-linked to the previous row).
- Numbers alone are insufficient: before calling a policy ready for physical deployment, inspect per-regime failure logs, diagnostic images/point-cloud slices, and rollout videos for edge cases (subtle grazing collisions, rim-straddling placements, slow hesitation, or fragile grasps).
- Always state explicitly in reports which checks ran in simulation vs. on physical hardware.
