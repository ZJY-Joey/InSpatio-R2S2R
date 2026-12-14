# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Isolated whole-episode URDF transform computation.

The console process has ROS, camera streams, polling handlers, and the recorder all
sharing the Python GIL. A dedicated process keeps the CPU-heavy yourdfpy frame loop
from starving those real-time threads and reuses its parsed URDF between episodes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_SCENES: dict[tuple[str, float | None, float | None], Any] = {}


def build_transform_blob(
    robot_type: str,
    gripper_open: float | None,
    gripper_close: float | None,
    qpos: np.ndarray,
) -> bytes:
    """Build an INSPXFM1 blob in a worker process, caching the parsed URDF scene."""
    import r2s2r.deploy.robots.models  # noqa: F401  (register robot types in this fresh process)
    from r2s2r.deploy.robots.models.utils import UrdfScene
    from r2s2r.deploy.robots.registry import ROBOT_REGISTRY

    key = (robot_type, gripper_open, gripper_close)
    scene = _SCENES.get(key)
    if scene is None:
        scene = UrdfScene(
            ROBOT_REGISTRY.build(robot_type),
            gripper_open=gripper_open,
            gripper_close=gripper_close,
        )
        _SCENES[key] = scene
    return scene.all_transforms_blob(np.asarray(qpos, dtype=np.float32))
