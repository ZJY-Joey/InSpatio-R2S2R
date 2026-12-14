"""MDP components for the reference PiPER dual-arm workcell scene: the appearance randomization
event (table texture, lighting, decor behind the table) and the contact material of the table.

Tasks use it in their own config:
    appearance = EventTermCfg(func=mdp.randomize_appearance, mode="reset", params={"keep_clear": ...})   # field must be named appearance
For each episode with appearance randomization, first call mdp.sample_look(dr, seed) in
configure_episode to draw a look. Ranges are read from the task's dr, with defaults in
scene_cfg.AppearanceRandomizationCfg.
The table gets its contact material once, when the environment is built:
    table_contact = mdp.table_contact_term()   # values in scene_cfg.TABLE_CONTACT
"""

from .appearance import randomize_appearance, sample_look
from .table import bind_table_material, table_contact_term

__all__ = ["bind_table_material", "randomize_appearance", "sample_look", "table_contact_term"]
