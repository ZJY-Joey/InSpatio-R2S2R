"""Kinematics of the arm and the two pad contact meshes, in metres and radians."""

import math

import numpy as np
from scipy.optimize import brentq, root
from scipy.spatial.transform import Rotation as Rot

from r2s2r.tasks.ur10e_insertion.io_utils import load
from r2s2r.tasks.ur10e_insertion.task_cfg import Station


def frame(p=(0, 0, 0), rotation=None):
    t = np.eye(4)
    t[:3, 3] = p
    if rotation is not None:
        t[:3, :3] = rotation
    return t


def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    if axis == "Z":
        return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    assert axis == "Y"
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.0]])


class Kinematics:
    """Use USD joint frames in mechanical order, including both mimic linkages."""

    def __init__(self, task: Station):
        body = self.body = task.readconfig("drives")["bodies"]
        nodes = self.nodes = load(task.manifests / "chain.json")
        self.items = [
            (k, np.array(v["a"]), np.array(v["b"]), v["axis"], v["parent"], v["ratio"])
            for k, v in nodes.items()
        ]
        self.arm_j = [k for k, *_ in self.items if nodes[k]["ratio"] is None]
        self.base = np.array(body["base_link_inertia"]["pose"])

        joints = [body[k]["joint"] for k in self.arm_j]
        if (
            joints != task.readconfig("task")["action_joint_order"]
            or [it[0] for it in self.items[:6]] != self.arm_j
        ):
            raise ValueError("Unexpected arm joint order in chain.json")

    def fk(self, q):
        cur = self.base
        for i in range(6):
            _k, a, b, axis, _, _ = self.items[i]
            cur = cur @ a @ rot(axis, q[i]) @ b
        return cur

    def ik(self, target, seed):
        def err(u):
            m = self.fk(u)
            return np.r_[
                m[:3, 3] - target[:3, 3],
                Rot.from_matrix(m[:3, :3].T @ target[:3, :3]).as_rotvec(),
            ]

        r = root(err, seed, tol=1.0e-9)
        if np.max(np.abs(err(r.x))) > 1e-7 or not all(
            self.body[k]["limits"][0] < x < self.body[k]["limits"][1]
            for k, x in zip(self.arm_j, r.x, strict=True)
        ):
            raise ValueError("Failed continuous IK")
        return r.x

    def pads(self, angle):
        pos = {"wrist_3_link": np.eye(4)}
        for k, a, b, axis, parent, ratio in self.items[6:]:
            pos[k] = pos[parent] @ a @ rot(axis, angle * ratio) @ b
        return [
            np.array(self.nodes[k]["vertices"]) @ pos[k][:3, :3].T + pos[k][:3, 3]
            for k in ("minus_tip", "plus_tip")
        ]

    def axis_gap(self, t):
        p, q = self.pads(t)
        v = q.mean(0) - p.mean(0)
        v[2] = 0
        v /= np.linalg.norm(v)
        return v, (q @ v).min() - (p @ v).max()

    def contact(self):
        a = brentq(lambda t: self.axis_gap(t)[1] - 0.0297, 0, 0.75)
        e = self.axis_gap(a)[0]
        p, q = self.pads(a)
        z = np.array([0.0, 0.0, 1.0])
        y = np.cross(z, e)
        mid = 0.5 * ((p @ e).max() + (q @ e).min()) * e + 0.5 * ((p @ y).min() + (p @ y).max()) * y
        bottom = max((p @ z).max(), (q @ z).max())
        return a, frame(mid + z * bottom, np.array([e, y, z]).T)
