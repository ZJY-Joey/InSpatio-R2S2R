"""MDP components for the dual-arm Piper: actions, observations, state readout, and the two
randomization events for camera extrinsics and imaging.

Tasks pick what they need in their own config:
    actions = mdp.ActionsCfg()
    observations = mdp.ObservationsCfg()
    camera = EventTermCfg(func=mdp.randomize_camera, mode="reset")    # field must be named camera
    sensor = EventTermCfg(func=mdp.sample_sensor, mode="reset")       # field must be named sensor
Both events find themselves in dr.active_terms by field name; ranges are read from the task's dr,
with defaults in robot_cfg.CameraRandomizationCfg.
"""

from . import state
from .actions import ACTION_NAMES, ActionsCfg, DualArmJointAction, DualArmJointActionCfg
from .camera import randomize_camera
from .observations import ObservationsCfg
from .sensor import sample_sensor, transform_rgb

__all__ = [
    "ACTION_NAMES",
    "ActionsCfg",
    "DualArmJointAction",
    "DualArmJointActionCfg",
    "ObservationsCfg",
    "randomize_camera",
    "sample_sensor",
    "state",
    "transform_rgb",
]
