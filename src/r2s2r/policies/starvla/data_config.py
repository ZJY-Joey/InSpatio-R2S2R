"""StarVLA data configuration of the dual-arm PiPER with absolute joint-position actions.

``piper_dual_qpos_20hz_h30`` reads a 20 Hz LeRobot v2.1 dataset at
``<data_root_dir>/piper_dual`` in 30-step chunks (1.5 s), so the model must predict 30 steps too.
The name of that setting depends on the framework: ``framework.action_horizon: 30`` for π0 and
π0.5, ``framework.chunk_size: 30`` for ACT, ``framework.action_model.action_horizon: 30`` for the
others; ``r2s2r.train.starvla.cli train`` sets all three. Per arm, the first six values are joint
positions in radians and the seventh is the gripper opening in metres; the recorded values and
the left-then-right order are kept as they are.

Moved from the Piper example of ``requirements/patches/starvla-0001-piper-deployment.patch``
(``examples/realRobots/Piper/train_files/data_registry/data_config.py``). StarVLA discovers data
configs only under its own ``examples/``; ``register()`` adds this one to StarVLA's registries in
the process that trains or serves. StarVLA is imported only inside the functions that need it.
"""

from __future__ import annotations

from typing import ClassVar

from r2s2r.datasets import schema

DATASET_NAME = "piper_dual"  # folder name under data_root_dir: the local view of a dataset
ROBOT_TYPE = "piper_dual_qpos_20hz_h30"
CONTROL_HZ = 20
ACTION_HORIZON = 30

# Named parts of the 14-dimensional state and action, as (start, end) columns. They match the
# meta/modality.json of the existing InSpatio datasets, so mixtures with them stay consistent.
SPLITS = {
    "left_joints": (0, 6),
    "left_gripper": (6, 7),
    "right_joints": (7, 13),
    "right_gripper": (13, 14),
}
STATE_DIM = ACTION_DIM = SPLITS["right_gripper"][1]
VIDEO_NAMES = tuple(schema.CAMERAS.values())  # head, left wrist, right wrist: the request order
VIDEO_KEYS = [f"video.{name}" for name in VIDEO_NAMES]
STATE_KEYS = [f"state.{name}" for name in SPLITS]
ACTION_KEYS = [f"action.{name}" for name in SPLITS]
STATE_KEY_DIMS = {f"state.{name}": end - start for name, (start, end) in SPLITS.items()}
ACTION_KEY_DIMS = {f"action.{name}": end - start for name, (start, end) in SPLITS.items()}
LANGUAGE_KEYS = ["annotation.human.action.task_description"]


class PiperAbsoluteQposConfig:
    """The StarVLA ``DataConfig`` of ``ROBOT_TYPE``: q99-normalised state and action chunks."""

    video_keys = VIDEO_KEYS
    state_keys = STATE_KEYS
    action_keys = ACTION_KEYS
    state_key_dims = STATE_KEY_DIMS
    action_key_dims = ACTION_KEY_DIMS
    language_keys = LANGUAGE_KEYS
    observation_indices: ClassVar[list[int]] = [0]

    def __init__(self, action_horizon: int):
        if action_horizon < 1:
            raise ValueError("action_horizon must be at least 1")
        self.action_indices = list(range(action_horizon))

    @property
    def embodiment_tag(self):
        """StarVLA's ``EmbodimentTag.NEW_EMBODIMENT`` (read by its registry)."""
        from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag

        return EmbodimentTag.NEW_EMBODIMENT

    def modality_config(self) -> dict:
        from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig

        def config(indices, keys):
            return ModalityConfig(delta_indices=indices, modality_keys=keys)

        return {
            "video": config(self.observation_indices, self.video_keys),
            "state": config(self.observation_indices, self.state_keys),
            "action": config(self.action_indices, self.action_keys),
            "language": config(self.observation_indices, self.language_keys),
        }

    def transform(self):
        from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
        from starVLA.dataloader.gr00t_lerobot.transform.state_action import (
            StateActionToTensor,
            StateActionTransform,
        )

        def q99(keys):
            return StateActionTransform(
                apply_to=keys, normalization_modes=dict.fromkeys(keys, "q99")
            )

        return ComposedModalityTransform(
            transforms=[
                StateActionToTensor(apply_to=self.state_keys + self.action_keys),
                q99(self.state_keys),
                q99(self.action_keys),
            ]
        )


ROBOT_TYPE_CONFIG_MAP = {ROBOT_TYPE: PiperAbsoluteQposConfig(action_horizon=ACTION_HORIZON)}
DATASET_NAMED_MIXTURES = {ROBOT_TYPE: [(DATASET_NAME, 1.0, ROBOT_TYPE)]}


def register(registry=None) -> None:
    """Add ``ROBOT_TYPE`` to StarVLA's registries (``starVLA.dataloader.gr00t_lerobot.registry``,
    or ``registry`` in tests). The dictionaries are updated in place, so modules that imported them
    earlier see the entry too. Registering twice is harmless."""
    if registry is None:
        from starVLA.dataloader.gr00t_lerobot import registry
    registry.ROBOT_TYPE_CONFIG_MAP.update(ROBOT_TYPE_CONFIG_MAP)
    registry.DATASET_NAMED_MIXTURES.update(DATASET_NAMED_MIXTURES)
    tags = getattr(registry, "ROBOT_TYPE_TO_EMBODIMENT_TAG", None)
    if tags is not None:
        tags.update({name: cfg.embodiment_tag for name, cfg in ROBOT_TYPE_CONFIG_MAP.items()})
