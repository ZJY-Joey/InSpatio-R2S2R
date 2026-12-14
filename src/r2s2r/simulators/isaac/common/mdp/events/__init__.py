"""Randomization events and utilities reusable across tasks, scenes and robots. Tasks pick and
register them in their own EventsCfg; ranges go in the task's dr.

- physics: mass, center of mass, friction; entity name as parameter;
- placement: building blocks for writing placement events;
- base: RNG streams, reporting, USD poses.
Events specific to a robot or a scene live in their own directories: camera extrinsics and imaging
in assets/robots/<robot>/mdp/, appearance (tabletop, lighting, decorations) in
assets/scenes/<scene>/mdp/.
"""

from .physics import ContactRandomization, com_term, contact_term, mass_term
from .placement import framed_on_table, write_rigid_pose, yaw_pose

__all__ = [
    "ContactRandomization",
    "com_term",
    "contact_term",
    "framed_on_table",
    "mass_term",
    "write_rigid_pose",
    "yaw_pose",
]
