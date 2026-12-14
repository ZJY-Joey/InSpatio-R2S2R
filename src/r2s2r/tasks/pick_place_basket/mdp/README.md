# `src/r2s2r/tasks/pick_place_basket/mdp/`

The MDP terms that only `pick_place_basket` uses: the layout reset event and the success checks of collection and evaluation.

- **Module:** Tasks, layer 5

## Purpose

Samples where the object and the basket start, and decides whether the object ended up in the basket.

## Put here

- Events, observations and success terms that only this task uses.

## Do not put here

- Terms that a second task also needs → `src/r2s2r/simulators/isaac/common/mdp/`.
- Ranges and other settings of the task → `task_cfg.py` in the parent folder.

## Rules

- The ranges live in `task_cfg.py`; this package samples within them and filters by geometry.
- Reach is checked here only by distance: an expert that cannot plan a layout raises `LayoutInfeasible`, and the collector moves on to the next layout.

## Imports

- May import: As for `src/r2s2r/tasks/`; inside this task, `tall_round.py`.
- Dependencies: numpy and scipy; Isaac Lab through the robot and scene configs that `layout.py` imports, and torch inside one function, so the package runs only in Isaac Sim's Python.

## Status

V1.0: Files: `__init__.py` (exports the terms), `layout.py` (samples the poses of the object and the basket over a wide area, and the resting face of boxed items), `success.py` (the collection check `object_in_container`, which also rejects an object resting on the rim, and the evaluation check `object_placed_in_container`). The layout record keeps one Chinese string (`screen=` in `layout.py`) because it is data written into the episode report.
