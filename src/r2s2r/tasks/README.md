# `src/r2s2r/tasks/`

Isaac Lab task families and the standalone UR10e insertion pilot.

- **Module:** Tasks, layer 5

## Purpose

Keep each task family in one package. A family can expose several named configurations. For example, [`pick_place_basket/`](pick_place_basket/README.md#task-configs) provides both `pick_place_basket_train` and `pick_place_basket_eval_object_ood`. Pass the registered name to `r2s2r collect plan --task`.

The [UR10e insertion pilot](ur10e_insertion/README.md) has a separate Isaac Sim 5.1 entry point. It consumes a prepared USD station and does not register an Isaac Lab task.

## Put here

- [`registry.py`](registry.py) maps registered names to task configuration classes.
- Each family defines its configurations in `task_cfg.py`. Keep its expert in `expert.py` and its task-specific layout and success functions in `mdp/`.

## Do not put here

- Run outputs, logs or real-robot results. Publish approved real-robot results in `docs/results/`.
- World packages and asset data. Register external resources in [`manifests/`](../../../manifests/README.md).
- MuJoCo code-policy tasks. Create those outside the checkout with [`r2s2r code-policy init`](../../../docs/code_policy/README.md).

## Rules

### Add a task or variant

1. For a variant of an existing family, add a class in its `task_cfg.py`. For a new family, create a lowercase `snake_case` package under `src/r2s2r/tasks/` with `__init__.py`, `README.md` and `task_cfg.py`. Follow the [layout change procedure](../../../skills/r2s2r-directory-conventions/SKILL.md#10-changing-the-layout).
2. Use [`BaseTaskCfg`](../simulators/isaac/base_cfg.py) and the [basket example](pick_place_basket/task_cfg.py) to define the scene, actions, observations, variants, randomization and success check. Set `expert` to the default `module:function` entry point. If evaluation uses a separate criterion, define `eval_success()`.
3. Import `register_task` from `r2s2r.tasks.registry`. Put `@register_task("unique_task_name")` above `@configclass` on each public top-level configuration class. Use a unique string literal so both discovery paths can read it.
4. Add tests under `tests/unit/tasks/`. Check source discovery from the repository root with the package installed. Substitute your registered name in this example.

```bash
python -c 'from r2s2r.tasks.registry import task_entry; print(task_entry("pick_place_basket_train"))'
```

The example returns `r2s2r.tasks.pick_place_basket.task_cfg:PickPlaceBasketTrainCfg`. In the Isaac Lab environment, check that `get_task(name)` resolves the same class.

Keep success criteria fixed for a task version. Version changes to the training reward separately. Pass task definitions into the engines from layer 5.

## Imports

- Tasks may import layers 1–4. Engines must not import `r2s2r.tasks`.
- Both discovery paths scan `*/task_cfg.py`, including directories starting with `_`. Keep unrelated helper files under other names.
- `task_entry(name)` reads the source and returns `module:Class` without importing Isaac Lab. `list_tasks()` imports the configuration modules in Isaac Sim's Python. `get_task(name)` looks up a class and triggers discovery if needed.

## Status

V1.0 includes the basket family with six registered configurations. The registry does not register Gym IDs.
