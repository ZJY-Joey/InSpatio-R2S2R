"""Policy observations: dual-arm Piper proprioception, in the same 14-D layout as the action."""

from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass

from . import state


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        qpos = ObservationTermCfg(func=state.qpos14)
        qvel = ObservationTermCfg(func=state.qvel14)
        concatenate_terms = False

    policy = PolicyCfg()
