# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Robots package — one self-contained ``Robot`` subclass per bundled robot.

Each robot lives in its own directory under ``zoo/`` as a single ``__init__.py``
holding a ``Robot`` subclass (declarative structure + ``build_kinematics``) decorated
with ``@ROBOT_REGISTRY.register(name)``, alongside its ``assets/``. Importing each
subpackage below triggers its registration.
"""

from __future__ import annotations

from r2s2r.deploy.robots.models.zoo import (
    agilex_piper,  # noqa: F401
    ur5e,  # noqa: F401
)
