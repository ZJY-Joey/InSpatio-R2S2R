"""ROBOT_REGISTRY: the registry every robot model in ``robots/models/zoo`` registers into.

Build a robot with ``ROBOT_REGISTRY.build("agilex_piper", ...)`` after importing
``r2s2r.deploy.robots.models`` (which registers every zoo robot).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from r2s2r.deploy.core.registry import Registry

if TYPE_CHECKING:
    from r2s2r.deploy.robots.models.base import Robot

ROBOT_REGISTRY: Registry[Robot] = Registry("robot")
