# New task starter folder (created by `r2s2r code-policy init`)

Fill in your raw robot & task files following `docs/code_policy/INPUT_SPEC.md` of the InSpatio-R2S2R repository:

1. Place your robot model (`assets/robot.urdf` or `assets/robot.xml`) and object/container meshes under `assets/meshes/`.
2. Copy `camera_calibration.example.json` -> `assets/camera_calibration.json` and `items_catalog.example.json` -> `assets/items_catalog.json` with your real parameters.
3. Edit `task_contract.yaml` (robot limits, `park_rest_q_deg`, task description, disjoint `dev_regimes` & `sealed_regimes`, hard `acceptance_criteria`, and `hardware`).
4. Open the repository root in any coding agent that can read files and run shell commands. Give it the path to this task directory and ask it to read `AGENTS.md` and `skills/r2s2r-code-policy-forge/SKILL.md`.
5. If you have no `backend.py` yet, ask the agent to follow Phase 1.5 to build the MuJoCo scene and `backend.py`. Review and approve the grading criteria before the agent binds the task. Iterate on the development split and run `r2s2r code-policy freeze` only after the sealed gate passes.
