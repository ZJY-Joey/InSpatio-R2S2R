"""Connect policies of other forms to run(ctx)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from .context import ExpertContext, Obs, WorldState, wants_cameras


class ReactivePolicy(Protocol):
    """A policy called once per row. Learned policies and evaluated models have this form."""

    def reset(self, ctx: ExpertContext) -> None:
        """Called once at the start of an episode; may read the instruction and the robot information."""

    def act(self, obs: Obs, state: WorldState) -> np.ndarray | None:
        """Return a 14-dimensional action, or None when the episode is done. A policy that uses only
        what the real robot provides ignores `state`."""


def reactive(policy: ReactivePolicy) -> Callable[[ExpertContext], None]:
    """Wrap a reset/act policy as run(ctx). The current phase name is policy.phase (empty without it).

    When the policy declares needs_cameras = True, the wrapped run declares it too.
    """

    def run(ctx: ExpertContext) -> None:
        policy.reset(ctx)
        obs = ctx.obs()
        while (action := policy.act(obs, ctx.state())) is not None:
            obs = ctx.step(action, getattr(policy, "phase", ""))

    run.needs_cameras = wants_cameras(policy)
    return run


class OpenLoopPolicy:
    """A reactive policy that plays a fixed sequence of actions, for interface tests and replays of
    existing trajectories."""

    def __init__(self, actions, phases=None):
        self.actions = np.asarray(actions, dtype=np.float32)
        self.phases = list(phases) if phases is not None else ["replay"] * len(self.actions)
        self.phase = ""
        self._index = 0

    def reset(self, ctx: ExpertContext) -> None:
        self._index = 0

    def act(self, obs: Obs, state: WorldState):
        if self._index >= len(self.actions):
            return None
        self.phase = self.phases[self._index]
        action = self.actions[self._index]
        self._index += 1
        return action
