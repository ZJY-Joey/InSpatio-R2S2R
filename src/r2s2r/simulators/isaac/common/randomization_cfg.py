"""Randomization config skeleton.

At reset, events read two kinds of things from env.cfg.dr:
- What this episode uses: seed, retry count, enabled terms. Written by the task config's
  configure_episode from the EpisodeSpec.
- Sampling ranges. The robot and the scene each provide defaults; the task overrides them in its
  own config.

A task's dr is one class that inherits and merges the range classes it uses (all fields at one
level):
- the robot's camera and imaging ranges, e.g. CameraRandomizationCfg in
  assets/robots/piper_dual/robot_cfg.py;
- the scene's appearance ranges, e.g. AppearanceRandomizationCfg in
  assets/scenes/workcell_sh/scene_cfg.py;
- the task's own ranges (placement, etc.), written directly in the subclass.
All of them inherit DomainRandomizationCfg defined here. For an example see RandomizationCfg in
tasks/pick_place_basket/task_cfg.py.
"""

from isaaclab.envs import mdp as native
from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass


@configclass
class DomainRandomizationCfg:
    """Per-episode randomization state. Fields are written by BaseTaskCfg.configure_episode; tasks
    do not fill them by hand."""

    seed: int = 0
    episode: int = 0  # currently always 0; it feeds RNG-stream derivation and is kept so
    # the same seed yields the same samples
    attempt: int = 0  # retry index within the same episode (new placement after the expert fails)
    active_terms: tuple = ()  # event names enabled for this episode; terms not listed revert to the
    # asset's authored values


@configclass
class EventsCfg:
    """Skeleton of reset events: first restore the scene to its default state. Subclasses append
    their own events in execution order.

    Order matters: fields added by subclasses come after the fields here. Isaac Lab native mass and
    center-of-mass terms draw from the same RNG stream in registration order, so
    inserting a new term between existing ones changes the values sampled by later terms; add new
    terms at the end.
    """

    restore_scene = EventTermCfg(
        func=native.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
    )
