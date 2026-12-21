"""Single-motor mimic linkage and causal binary gripper velocity limits."""

import math
from numbers import Integral

import numpy as np

from r2s2r.tasks.ur10e_insertion.io_utils import _log
from r2s2r.tasks.ur10e_insertion.task_cfg import Station


class Rate:
    def __init__(self, task: Station, arm):
        self.v = arm._articulation_view
        self.names = [
            x["joint"]
            for x in task.readconfig("drives")["bodies"].values()
            if x.get("gripper_ratio") is not None
        ]
        self.gi = np.array([arm.dof_names.index(n) for n in self.names])
        self.old = self.v.get_joint_max_velocities().copy()
        assert len(self.gi) == 6
        np.testing.assert_allclose(self.old[0, self.gi], 0.5, atol=1e-6)
        self.log = []

    def set(self, rate):
        self.v.set_max_joint_velocities(
            np.full((1, 6), rate, dtype=np.float32), joint_names=self.names
        )
        expected = self.old.copy()
        expected[0, self.gi] = rate
        got = self.v.get_joint_max_velocities()
        np.testing.assert_allclose(got, expected, atol=1e-6)
        self.log.append(got[0].copy())


def apply_linkage(task: Station, stage):
    """Apply passive mimic joints to the session layer, retaining the master drive."""
    import xml.etree.ElementTree as ET

    from pxr import PhysxSchema, UsdPhysics

    spec = task.readconfig("drives")["bodies"]
    root = ET.parse(task.assets / "urdf/robotiq_2f_85_macro.urdf.xacro")
    ref = "plus_knuckle"
    arm = "/World/Arm/"
    ref_joint = stage.GetPrimAtPath(arm + spec[ref]["joint"])
    log = {}
    for key, info in spec.items():
        if info.get("gripper_ratio") is None or key == ref:
            continue
        name = (
            key.replace("plus_", "left_").replace("minus_", "right_").replace("_tip", "_finger_tip")
            + "_joint"
        )
        j = next(x for x in root.iter("joint") if x.get("name", "").endswith("robotiq_85_" + name))
        m = j.find("mimic")
        assert m.get("joint").endswith("robotiq_85_left_knuckle_joint")
        ratio = float(m.get("multiplier", "1"))
        assert ratio == info["gripper_ratio"] / spec[ref]["gripper_ratio"]
        follower = stage.GetPrimAtPath(arm + info["joint"])
        assert follower.GetAttribute("physics:axis").Get() == "Y"
        # A passive follower receives no motor torque. Keep the existing master and all joint limits intact.
        drive = UsdPhysics.DriveAPI.Get(follower, "angular")
        drive.GetStiffnessAttr().Set(0.0)
        drive.GetDampingAttr().Set(0.0)
        api = PhysxSchema.PhysxMimicJointAPI.Apply(follower, UsdPhysics.Tokens.rotY)
        api.GetReferenceJointRel().AddTarget(ref_joint.GetPath())
        api.GetReferenceJointAxisAttr().Set(UsdPhysics.Tokens.rotY)
        api.GetGearingAttr().Set(-ratio)
        api.GetOffsetAttr().Set(0.0)
        log[key] = ratio
    assert len(log) == 5
    _log("Passive mimic ratios", log)


class ClosureDrive:
    def __init__(self, profile, set_limit, physics_hz=240):
        cfg = profile["selected"]
        if physics_hz != profile["physics_hz"] or physics_hz != 240 or profile["control_hz"] != 30:
            raise ValueError("Calibrated for 240 Hz substeps")
        self.n = cfg["startup_steps"]
        self.start = cfg["startup_rad_s"]
        self.travel = cfg["travel_rad_s"]
        self.opening = profile["opening_rad_s"]
        self.rest = profile["initial_rad_s"]
        if (
            type(self.n) is not int
            or self.n <= 0
            or not all(
                math.isfinite(x) and x > 0
                for x in (self.start, self.travel, self.opening, self.rest)
            )
            or self.start >= self.travel
        ):
            raise ValueError("Invalid motion profile")
        self.set_limit = set_limit
        self.closed = False
        self.run = 0
        self.has_moved = False
        self.active = None

    def substep(self, bit):
        if not isinstance(bit, Integral) or bit not in (0, 1):
            raise ValueError("Pass the debounced open/close bit at each physics substep")
        if bit != self.closed:
            self.run = 0
            self.closed = bool(bit)
            self.has_moved = True
        if self.closed:
            rate = self.start if self.run < self.n else self.travel
        else:
            rate = self.opening if self.has_moved else self.rest
        if self.active != rate:
            self.set_limit(rate)
            self.active = rate
        self.run = min(self.n, self.run + 1)
        return rate
