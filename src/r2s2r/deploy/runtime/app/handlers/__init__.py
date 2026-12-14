# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""CLI action handlers — observation building, policy connection, action publishing,
inference loop management, and setup/reset/run workflows for the InSpatio interactive client.

Split across four modules by responsibility; this package re-exports the full surface
so ``from r2s2r.deploy.runtime.app.handlers import <name>`` keeps working for run.py / console.server /
tests unchanged:

  ``utils``      — path/diagnostic formatting + stateless session/strategy/IK resets.
  ``recording``  — observation building + episode/collection recording.
  ``io``         — policy connection, inference fetch, IK solving, dataset replay.
  ``control``    — publishing, gripper control, motion polling, setup/reset/run/mode.
"""

from __future__ import annotations

from r2s2r.deploy.runtime.app.handlers.control import *  # noqa: F403
from r2s2r.deploy.runtime.app.handlers.io import *  # noqa: F403
from r2s2r.deploy.runtime.app.handlers.recording import *  # noqa: F403
from r2s2r.deploy.runtime.app.handlers.teleop import *  # noqa: F403
from r2s2r.deploy.runtime.app.handlers.utils import *  # noqa: F403
