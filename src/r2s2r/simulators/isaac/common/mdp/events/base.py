"""Small shared utilities for randomization events: derive per-episode RNG streams, locate each
env's prim, and record the values actually sampled.

Events read env.cfg.dr (see simulators/isaac/common/randomization_cfg.py). Before each episode
the collector calls the task config's configure_episode to write the EpisodeSpec into
env.cfg.dr, then calls env.reset(). Only a single env is supported for now: these settings are global.
"""

import hashlib
import random

import numpy as np


def seed_for(*values) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, values)).encode()).digest()[:4], "big")


def rng_for(env, term: str, index=0) -> random.Random:
    """One independent RNG stream per event and per env, so placement retries do not change the
    appearance samples."""
    return random.Random(seed_for(env.cfg.dr.seed, env.cfg.dr.episode, term, index))


def workcell_roots(env, env_ids):
    """Yield (env index, workcell prim path) for each env."""
    ids = range(env.num_envs) if env_ids is None or isinstance(env_ids, slice) else env_ids.tolist()
    for i in ids:
        yield i, f"/World/envs/env_{i}/Workcell"


def report(env, key: str, value) -> None:
    """Record the values actually sampled in this reset into env.dr_report, saved with the data."""
    if not hasattr(env, "dr_report"):
        env.dr_report = {}
    env.dr_report[key] = value


def report_fixed(env, key: str, value) -> None:
    """Record a value that is set once when the environment is built and then holds for every
    episode (for example a material bound before physics starts). The collector copies these into
    the record of each episode."""
    if not hasattr(env, "dr_fixed"):
        env.dr_fixed = {}
    env.dr_fixed[key] = value


def set_prim_pose(prim, matrix) -> None:
    """Set the node's local pose to a 4x4 matrix.

    If the node already has exactly one matrix transform, write it directly regardless of its name
    (the one on the camera rig in the scene is xformOp:transform:cameraRig);
    otherwise replace the transform stack with a single matrix transform. Skip the write when the
    value is unchanged, to avoid needlessly triggering physics and render updates.
    """
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xformable(prim)
    ops = xform.GetOrderedXformOps()
    if len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform:
        op = ops[0]
        if np.allclose(local_pose(prim), matrix, rtol=0.0, atol=1e-12):
            return
    else:
        xform.ClearXformOpOrder()
        attribute = prim.GetAttribute("xformOp:transform")
        op = UsdGeom.XformOp(attribute) if attribute else xform.AddTransformOp()
        xform.SetXformOpOrder([op])
    op.Set(Gf.Matrix4d(*np.asarray(matrix, float).T.ravel().tolist()))


def local_pose(prim) -> np.ndarray:
    """Pose of the node relative to its parent."""
    from pxr import UsdGeom

    return np.array(UsdGeom.Xformable(prim).GetLocalTransformation()).T


def prim_pose(prim) -> np.ndarray:
    from pxr import Usd, UsdGeom

    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
