# `src/r2s2r/simulators/isaac/assets/scenes/workcell_sh/mdp/`

MDP terms of the reference workcell: appearance randomization of the table texture, lights and decorations, and the contact material of the table.

- **Module:** Shared, layer 3

## Purpose

Varies how the scene looks between episodes, including the strong-light and strong-surface modes, and gives the table collider its friction.

## Put here

- `appearance.py`: the appearance events.
- `table.py`: the event that binds the table's contact material when the environment is built.

## Do not put here

- Physics and layout randomization → `src/r2s2r/simulators/isaac/common/mdp/events/` or the task's `mdp/`.

## Rules

- Decorations and wall-image panels have no rigid body and no collider.
- The table's contact material is fixed, not randomized. A scene file that binds a physics material to the table collider keeps it; otherwise `scene_cfg.TABLE_CONTACT` is bound. Either way the material and its source are in every episode's record (`table_contact`).
- Tasks with an empty `look_walls` (every collection task) draw the same look for the same seed as before wall images existed: `sample_look` draws the room last and only when `look_walls` is set.
- A light preset may give `RANDOM_RGB` instead of color temperatures: one random RGB color per light.
- The first reset checks every configured table, basket and wall texture. Missing files raise an error naming them and the import tool.

## Imports

- May import: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators.isaac.common`; Isaac Lab, torch and warp where the module runs in Isaac Sim.
- Must not import: `r2s2r.simulators.isaac.base_cfg`, layers 4 and 5.

## Status

V1.0: Files: `__init__.py`, `appearance.py`, `table.py`.
