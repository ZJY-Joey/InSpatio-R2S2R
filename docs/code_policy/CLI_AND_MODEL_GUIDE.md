# Code-policy commands and agent setup

The harness runs locally in Python, NumPy, SciPy and MuJoCo. The `r2s2r code-policy` commands need no model API key. Their text or JSON output works with text-only agents. The same contract binding and sealed gate apply whichever agent or model you choose.

## Commands

```bash
r2s2r code-policy doctor                                                   # environment, cards, transports
r2s2r code-policy init <task_dir> --name my_task                           # scaffold a task directory (outside this repository)
r2s2r code-policy validate <task_dir>                                      # validate the contract, write runs/binding.json (--rebind only with human approval)
r2s2r code-policy audit-assets <task_dir>                                  # STL normals, MJCF load
r2s2r code-policy diagnose <task_dir> --policy <policy.py> --split dev --seed 101     # one episode: phase timeline and matched cards
r2s2r code-policy eval <task_dir> --policy <policy.py> --split dev --seeds 101 --fail-fast
r2s2r code-policy eval <task_dir> --policy <policy.py> --split dev --stage stage1 --workers 4
r2s2r code-policy eval <task_dir> --policy <policy.py> --split dev --workers 4 --episode-timeout 120
r2s2r code-policy cards <keyword>                                          # search the know-how cards
r2s2r code-policy ledger <task_dir>                                        # verify the hash-linked run ledger
r2s2r code-policy export-trial <task_dir> --policy <policy.py> --stage stage1 --allow-unsealed-trial --vel-scale 0.75
r2s2r code-policy gate <task_dir> --policy <policy.py> --split sealed --workers 4
r2s2r code-policy freeze <task_dir> --policy <policy.py>                   # deliverables/<run_id>/
r2s2r code-policy deploy <task_dir>/deliverables/<run_id> --check-only     # a person runs this, then --execute
```

## Tips

- **Rendering.** On a headless machine set `MUJOCO_GL=egl` (GPU) or `MUJOCO_GL=osmesa` (CPU only, needs `libosmesa6`).
- **Speed.** In `backend.py`, pass cameras as `LazyCameraMap({role: render_fn})` so steps that never read a camera render nothing. Run one `--workers` pool at a time, with at most half of the CPU cores.
- **Latency.** Watch `max_step_ms` and `[SLOW ACT WARN]`: never run brute-force IK grids inside `act()`.
- **Judge bugs.** If the simulator or judge is wrong after binding, show the evidence to the user, fix the one `backend.py`, and rebind with `validate --rebind`. Never keep a private copy.

## Using a coding agent

Open the repository root in any coding agent that can read files and run shell commands. Ask it to read [`AGENTS.md`](../../AGENTS.md) and the [code-policy skill](../../skills/r2s2r-code-policy-forge/SKILL.md). Then choose a [starter prompt](PROMPT_STARTER.md) and replace `<task_dir>` with the path to your task directory.

Configure any local or hosted model in the agent itself. The harness handles simulation, scoring and packaging. You can also run the commands above directly from a shell.
