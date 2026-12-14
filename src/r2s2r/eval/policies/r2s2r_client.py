"""A model behind a policy server, run in the simulation through the station's own client and model
file (the same ones the real PiPER station uses). This module only adds the simulation side: read
the cameras, execute chunk by chunk, stop early on success.

- Client: as on the station, ``Config.fromfile(<model file>)`` and ``POLICY_REGISTRY.build``.
- Steps per chunk: execute_horizon of the model file's synchronous strategy (BaseInferStrategy).
- Synchronous execution: the simulation does not advance while images are read and the model
  infers. After execute_horizon rows of a chunk the next images are read and the next chunk is
  requested. The task's evaluation check runs before every request; on success the episode
  ends and rollout lets it settle for settle_s before the final check.
- Images as in the dataset: appearance and camera randomization are applied on reset
  (rollout(stage="render")); the imaging recipe of each camera is applied to every frame with the
  render stage's transform_rgb, its noise seeded by the row index.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from r2s2r.datasets import schema

# Simulator camera name -> the name the dataset and the station use (cam_high, cam_left_wrist, ...).
STATION_CAMERAS = dict(schema.CAMERAS)
CONNECT_RETRIES = 120  # about two minutes for a server that is still starting

logger = logging.getLogger(__name__)


def station_config_path(config: str) -> Path:
    """A station model file, absolute or relative to the r2s2r package directory."""
    import r2s2r

    path = Path(config)
    if not path.is_absolute():
        path = Path(r2s2r.__file__).resolve().parent / config
    if not path.is_file():
        raise FileNotFoundError(f"station model file {config} not found (looked at {path})")
    return path


def load_station_config(config: str, backend_options: dict | None = None):
    """Load a station model file and apply the model config's backend_options overrides."""
    from r2s2r.deploy.core.cfg import Config

    cfg = Config.fromfile(str(station_config_path(config)))
    cfg.policy.backend_options.update(backend_options or {})
    return cfg


def sync_execute_horizon(cfg) -> int | None:
    """execute_horizon of the model file's BaseInferStrategy (None: the whole chunk)."""
    for strategy in cfg.inference_strategies.values():
        if strategy.type == "BaseInferStrategy":
            return (strategy.get("args") or {}).get("execute_horizon")
    raise ValueError(
        "the station model file has no synchronous strategy (type BaseInferStrategy); the "
        "simulation evaluation executes chunks synchronously and needs its execute_horizon"
    )


class R2s2rPolicy:
    """A reset/act policy (r2s2r.collect.experts.adapters.ReactivePolicy) whose inference is done by
    the station client of the model file `config` (relative to the r2s2r package directory, for
    example deploy/runtime/configs/piper/models/pi05_basket_20hz.py). backend_options override the
    file's; host and port address the policy server."""

    def __init__(
        self,
        config: str,
        backend_options: dict | None = None,
        *,
        host: str = "127.0.0.1",
        port: int,
        connect_retries: int = CONNECT_RETRIES,
    ):
        # Importing the package registers every station client.
        from r2s2r.deploy.runtime.policy_client import PolicyBuildContext
        from r2s2r.deploy.runtime.registry import POLICY_REGISTRY

        cfg = load_station_config(config, backend_options)
        cfg.policy.host, cfg.policy.port = host, int(port)
        if POLICY_REGISTRY.get(cfg.policy.type) is None:
            raise ValueError(f"no station policy client {cfg.policy.type!r}")
        self.config = config
        self.execute_steps = sync_execute_horizon(cfg)
        chunk_steps = cfg.policy.backend_options.get("execute_steps")
        if chunk_steps is not None and self.execute_steps != chunk_steps:
            raise ValueError(
                f"{config}: the synchronous strategy executes {self.execute_steps} steps per "
                f"chunk but backend_options.execute_steps is {chunk_steps}; they must agree"
            )
        from r2s2r.eval.rates import config_rates

        self.config_rates = config_rates(cfg)
        self.client = POLICY_REGISTRY.build(
            cfg.policy.type,
            cfg.policy,
            PolicyBuildContext(retry_until_connected=True, max_retries=connect_retries),
        )
        self.handshake = dict(self.client.metadata or {})
        self.fatal: BaseException | None = None  # a client error: the server, not the policy
        self.ctx = None
        self.queue: list[np.ndarray] = []

    @classmethod
    def static_rates(cls, config: str, backend_options: dict | None = None) -> dict[str, float]:
        """The rates the model file states, without connecting to a server."""
        from r2s2r.eval.rates import config_rates

        return config_rates(load_station_config(config, backend_options))

    def deployment(self) -> dict:
        """What the experiment record keeps about the deployment."""
        return {
            "client": {"config": self.config},
            "execute_steps": self.execute_steps,
        }

    def reset(self, ctx) -> None:
        self.ctx, self.queue = ctx, []
        self.client.reset()

    def act(self, obs, state):
        if not self.queue:
            if self.ctx.steps and self.ctx.success().success:
                return None  # done: end the episode; rollout settles it and checks again
            images = {
                STATION_CAMERAS[name]: self._sensor_rgb(name, image.rgb)
                for name, image in self.ctx.images().items()
            }
            try:
                reply = self.client.infer(
                    {"state": obs.qpos, "images": images, "prompt": self.ctx.instruction}
                )
            except Exception as error:
                self.fatal = error
                raise
            actions = np.asarray(reply["actions"], dtype=np.float32)
            self.queue = list(actions[: self.execute_steps])
        return self.queue.pop(0)

    def _sensor_rgb(self, name: str, rgb: np.ndarray) -> np.ndarray:
        """One camera's image of this row with its imaging recipe (none: unchanged)."""
        profile = getattr(self.ctx.env, "sensor_profiles", {}).get(name)
        if not profile:
            return rgb
        from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp import transform_rgb

        return transform_rgb(rgb, profile, self.ctx.steps)
