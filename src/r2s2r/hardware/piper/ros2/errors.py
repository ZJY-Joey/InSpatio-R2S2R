# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Exceptions and small constants shared by the controller, homing and following."""

from .protocol import GRIP_STATE, JOINT_STATES

STATE_IDS = (*JOINT_STATES, GRIP_STATE)


class FollowError(RuntimeError):
    pass


class FollowersNotReady(FollowError):
    """Healthy feedback is present, but a configured follow prerequisite is not met."""
