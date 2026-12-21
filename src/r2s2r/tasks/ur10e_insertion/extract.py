"""Extract a numeric joint chain and contact vertices from an external USD stage."""

import json

from r2s2r.tasks.ur10e_insertion.io_utils import _log
from r2s2r.tasks.ur10e_insertion.task_cfg import Station


def extract(task: Station) -> None:
    import numpy as np
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    s = Usd.Stage.Open(str((task.assets / "scene/driven.usdc").absolute()))
    b = task.readconfig("drives")["bodies"]

    def pose(q, t):
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
        m[:3, 3] = t
        return m

    chain = {}
    for k, item in b.items():
        if "joint" not in item:
            continue
        a = s.GetPrimAtPath("/World/Arm/" + item["joint"])

        def get(name, joint=a):
            return joint.GetAttribute("physics:local" + name).Get()

        local0, local1 = [pose(get("Rot" + i), get("Pos" + i)) for i in "01"]
        assert (
            a.GetRelationship("physics:body0").GetTargets()[0].pathString
            == b[item["parent"]]["path"]
        )
        assert a.GetRelationship("physics:body1").GetTargets()[0].pathString == item["path"]
        chain[k] = {
            "axis": item["axis"],
            "parent": item["parent"],
            "a": local0.tolist(),
            "b": np.linalg.inv(local1).tolist(),
            "ratio": item.get("gripper_ratio"),
        }
    for name in ["minus_tip", "plus_tip"]:
        prim = s.GetPrimAtPath(b[name]["path"] + "/PadContact")
        m = np.array(UsdGeom.Xformable(prim).GetLocalTransformation()).T
        pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        chain[name]["vertices"] = (pts @ m[:3, :3].T + m[:3, 3]).tolist()
    with (task.manifests / "chain.json").open("x", encoding="utf-8") as stream:
        json.dump(chain, stream, indent=1)
    _log("model joints", len(chain))
