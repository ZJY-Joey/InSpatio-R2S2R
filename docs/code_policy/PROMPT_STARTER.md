# Starter prompts for coding agents

Open the repository root in any coding agent that can read files and run shell commands. For your own task, [prepare the inputs](INPUT_SPEC.md) and replace `<task_dir>` with your task directory. Use Template 1A for an initial supervised trial and Template 1B for final acceptance. For the built-in demo, start with Template 3.

## Template 1A — Prepare a Stage 1 policy for a supervised hardware trial

```text
Read `AGENTS.md` at the repository root. Follow `skills/r2s2r-code-policy-forge/SKILL.md` and all rules in `skills/r2s2r-code-policy-forge/rules/`.
My task directory is `<task_dir>/`. It contains `task_contract.yaml`, the robot URDF or MJCF, meshes and camera calibration.

Develop a policy that meets the Stage 1 pass threshold and passes every safety check in simulation. Never send motion or enable commands to physical hardware.

1. Check `src/r2s2r/code_policy/transports/` for a suitable adapter. Use `piper.py` for PiPER. For another arm, follow the transport README and implement the four `RobotDriverHooks` callbacks described in `http_100hz.py` in my task directory. Do not modify the transports or `real_worker.py`.
2. If `backend.py` is missing or still a template, follow Phase 1.5 to build `scene.xml` and the MuJoCo backend. Render on demand with `LazyCameraMap`. Use `ActuatorFidelitySimulator` for gripper rate, physical opening limits and load-dependent droop. Reuse `is_cleanly_inside_container`, `check_container_safety` and `check_end_of_episode_park` from `r2s2r.code_policy.sim_helpers`. Show me the grading criteria and wait for my approval before running `r2s2r code-policy validate <task_dir>` and `r2s2r code-policy audit-assets <task_dir>`.
3. Start from `examples/01_desktop_quickstart/code_policy_6dof/policies/articulated_classical.py`. Reuse the primitives in `r2s2r.policies.code_policy.classical`. With `MuJoCoArmKinematics`, check the tool frame with `verify_tool_geometry()` and use `solve_ik_with_radial_tilt()` to avoid wrist limits. Use `JointArrivalMonitor`, `PhysicalGripperGate`, `sample_diverse_bin_slots`, `verify_release_clears_container`, `BinWaitTracker` and `EmptyTableGuard`. Populate the `phase`, `arm` and `status` fields of `Action.metadata`.
4. For each failing seed, run `r2s2r code-policy diagnose <task_dir> --policy <policy.py> --split dev --seed <id>`. Use the phase timeline and the matches from the 14 troubleshooting cards to find the cause before writing custom debugging scripts.
5. Run `r2s2r code-policy eval <task_dir> --policy <policy.py> --split dev --stage stage1 --workers 4`. Leave `task_contract.yaml` and `binding.json` unchanged. Report the scorecard. Only after the pass threshold and 100% safety requirement are met, and with my explicit approval, run `r2s2r code-policy export-trial <task_dir> --policy <policy.py> --stage stage1 --allow-unsealed-trial`. Give me the operator commands for `--check-only`, `--execute` and recovery with `--home`. Do not run them.
```

## Template 1B — Evaluate all regimes and freeze the policy after the sealed gate

```text
The supervised Stage 1 hardware trial succeeded. Observations and measurements from hardware or `--check-only` follow.
<paste the maximum gripper opening, droop, round-trip latency or edge cases, if any>

Read `AGENTS.md` and follow `skills/r2s2r-code-policy-forge/SKILL.md` and all instructions in `skills/r2s2r-code-policy-forge/rules/`. Do not operate the robot.

1. Update simulation parameters with the hardware measurements and reproduce any observed failures in simulation. Keep the grading criteria and sealed seeds unchanged.
2. Resolve each remaining development failure using `r2s2r code-policy diagnose` and `r2s2r code-policy cards <keyword>`. After each fix, run `r2s2r code-policy eval <task_dir> --policy <policy.py> --split dev --workers 4` and `r2s2r code-policy ledger <task_dir>`. Check for Stage 1 regressions and report progress against the full development criteria.
3. Once all development regimes pass, run `r2s2r code-policy gate <task_dir> --policy <policy.py> --split sealed --workers 4`. Only after the sealed gate passes, run `r2s2r code-policy freeze <task_dir> --policy <policy.py>` to create the immutable bundle in `deliverables/<run_id>/`.
4. Report simulation metrics by regime and latency statistics. Provide the operator commands in order (`--check-only`, `--execute`, `--home`) without running them.
```

---

## Template 2 — Reproduce and fix a hardware failure in simulation

```text
On real hardware, our bundle hit the following edge case:
<describe failure: e.g., slow gripper unwind drags item, PD droop hangs wait_arrived, oblique wall bleed causes rim hit, retiring arm stops after 1 item, or moving bin during lowering>.

Read `AGENTS.md` and `skills/r2s2r-code-policy-forge/SKILL.md`. Follow `skills/r2s2r-code-policy-forge/rules/sim2real_policy_contract.md` throughout the steps below.
1. Do NOT hotfix inside `deliverables/` or `trials/`, and do NOT modify `src/r2s2r/code_policy/transports/` or `real_worker.py`.
2. Search `r2s2r code-policy cards <keyword>`, reproduce the failure in MuJoCo (`sim_helpers.py`), diagnose with `r2s2r code-policy diagnose`, and fix the shared policy using `r2s2r.policies.code_policy.classical` primitives.
3. Verify full `dev` regression -> `r2s2r code-policy gate --split sealed` -> `r2s2r code-policy freeze` (or `export-trial --stage stage1`).
```

---

## Template 3 — Run the built-in 6-DOF articulated arm demo

```text
Read `AGENTS.md` and `skills/r2s2r-code-policy-forge/SKILL.md` before running the built-in 6-DOF articulated-arm example `examples/01_desktop_quickstart/code_policy_6dof` end-to-end.
`r2s2r code-policy validate` -> `audit-assets` -> `diagnose --seed 201` -> `eval --stage stage1` -> `eval --split dev --workers 2` -> `gate --split sealed --workers 2` -> `freeze` -> `deploy --check-only`,
and explain how `MuJoCoArmKinematics`, `JointArrivalMonitor`, `PhysicalGripperGate`, and `sim_helpers.py` work together.
```
