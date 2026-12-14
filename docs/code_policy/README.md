# `docs/code_policy/`

Code-as-policy: let your own coding agent write a manipulation policy and gate it in MuJoCo.

## Purpose

You describe a task once (robot model, meshes, camera calibration, task and acceptance criteria). Any coding agent that can read files and run shell commands can follow the workflow skill, write a zero-privilege Python policy and test it against a fixed MuJoCo evaluation. The policy must pass both the development and sealed held-out splits before freezing. The frozen bundle runs the same policy file on the robot. The harness runs locally. You choose and configure the model in your agent.

Start here:

Run the commands below from the repository root. You can use the harness directly or follow the [coding agent guide](CLI_AND_MODEL_GUIDE.md#using-a-coding-agent).

1. Install: `pip install -e ".[mujoco]"`, then `r2s2r code-policy doctor`.
2. Try the worked example: [`examples/01_desktop_quickstart/code_policy_6dof/`](../../examples/01_desktop_quickstart/code_policy_6dof/README.md).
3. Create your task outside this repository: `r2s2r code-policy init <task_dir>`, and fill it in following [INPUT_SPEC.md](INPUT_SPEC.md).
4. Open the repository root in your coding agent. Ask it to read [`AGENTS.md`](../../AGENTS.md) and [`r2s2r-code-policy-forge`](../../skills/r2s2r-code-policy-forge/SKILL.md), then paste a prompt from [PROMPT_STARTER.md](PROMPT_STARTER.md).
5. On hardware a person runs `--check-only` first, then `--execute`; `--home` recovers. See the transports in [`src/r2s2r/code_policy/transports/`](../../src/r2s2r/code_policy/transports/README.md).

## Put here

- [`INPUT_SPEC.md`](INPUT_SPEC.md) describes the required inputs.
- `PROMPT_STARTER.md`: prompts to paste into an agent.
- [`CLI_AND_MODEL_GUIDE.md`](CLI_AND_MODEL_GUIDE.md) covers the commands and agent setup.

## Do not put here

- The agent workflow itself → `skills/r2s2r-code-policy-forge/`.
- Know-how cards → `src/r2s2r/code_policy/assets/cards/` (they ship with the package; `r2s2r code-policy cards <keyword>`).

## Rules

- Keep the commands here identical to what `r2s2r code-policy --help` accepts.

## Imports

- Not applicable: this directory holds no Python code.

## Status

V1.0: brought over from the InSpatio sim2real policy station (v0.2.0). The simulation loop is exercised by the tests. Running a frozen bundle on the PiPER station was verified with the original repository and has not been repeated from this one.
