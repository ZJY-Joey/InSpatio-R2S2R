# `examples/01_desktop_quickstart/code_policy_6dof/`

## Purpose

A synthetic six-joint arm with a spherical wrist and parallel-jaw gripper picks items into a bin. The [reference policy](policies/README.md) uses RGB-D, joint observations and robot kinematics. To adapt it to another robot, replace `assets/`, `task_contract.yaml` and the camera calibration.

Run from the repository root. Use a temporary copy to keep `runs/` and `deliverables/` out of the checkout. On headless systems, set `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa` before evaluation.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[mujoco]" -c requirements/desktop.txt
task_dir="$(mktemp -d)/code_policy_6dof"
cp -r examples/01_desktop_quickstart/code_policy_6dof "$task_dir"
r2s2r code-policy validate "$task_dir"
r2s2r code-policy audit-assets "$task_dir"
r2s2r code-policy diagnose "$task_dir" --policy policies/articulated_classical.py --split dev --seed 201
r2s2r code-policy eval "$task_dir" --policy policies/articulated_classical.py --split dev --stage stage1
r2s2r code-policy eval "$task_dir" --policy policies/articulated_classical.py --split dev --workers 2
r2s2r code-policy gate "$task_dir" --policy policies/articulated_classical.py --split sealed --workers 2
r2s2r code-policy freeze "$task_dir" --policy policies/articulated_classical.py
```

## Put here

- `task_contract.yaml`: the task, its `dev` and `sealed` regimes, a `stage1` milestone and the acceptance criteria.
- `backend.py`: the MuJoCo task backend and its hidden judge, with lazy camera rendering.
- `policies/articulated_classical.py`: the reference policy, built from `r2s2r.policies.code_policy.classical`.
- `hardware_mock_bridge.py`: a mock transport so that `deploy --check-only` runs without a robot.
- `assets/`: the robot-only MJCF the policy uses for kinematics, and the scene.

## Do not put here

- Run outputs (`runs/`, `deliverables/`, `trials/`).

## Rules

- Use only `Observation` for runtime inputs. Never import `backend.py` from the policy.

## Imports

- `r2s2r.policies.code_policy` and, in `backend.py`, `r2s2r.code_policy.sim_helpers`.

## Status

V1.0 includes this example from the InSpatio sim2real policy station (v0.2.0). The [local MuJoCo test](../../../tests/unit/code_policy/test_primitives_and_workflow.py) `test_articulated_6dof_demo_full_two_stage_pipeline` exercises the Python workflow. Run the commands above to verify the CLI.
