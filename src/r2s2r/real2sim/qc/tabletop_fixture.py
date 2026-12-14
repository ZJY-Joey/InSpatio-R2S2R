"""Instrumented MuJoCo tabletop fixture for the rigid-product work order (SI units)."""

import copy
import xml.etree.ElementTree as ET

import numpy as np

HZ = 480
DROP_COLUMNS = ["time_s", "x_m", "y_m", "z_m", "bottom_m", "top_m", "speed_m_s", "table_n"]
GRIP_COLUMNS = [
    "time_s",
    "z_m",
    "tilt_deg",
    "left_n",
    "right_n",
    "table_n",
    "max_neighbor_drift_so_far_mm",
    "loaded_or_penetrating_neighbor",
]


def vec(values):
    return " ".join(format(float(v), ".17g") for v in values)


def entry(path):
    root = ET.parse(path).getroot()
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(timestep=str(1 / HZ), gravity="0 0 -9.81")
    ET.SubElement(
        root.find("worldbody"),
        "geom",
        name="bench",
        type="plane",
        size="1 1 .02",
        friction=".5 .001 .0002",
    )
    return root


def native(root):
    import mujoco

    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def cloud(model, data):
    """Return vertices of mesh or box colliders at the reference pose for the drop gauge."""
    import mujoco

    mujoco.mj_forward(model, data)
    points = []
    for geom in np.flatnonzero(
        (model.geom_bodyid == model.body("Product").id)
        & ((model.geom_contype | model.geom_conaffinity) != 0)
    ):
        kind = model.geom_type[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            signs = np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1
            vertices = signs * model.geom_size[geom]
        else:
            raise ValueError("the built-in drop gauge supports convex meshes and boxes")
        points.append(vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
    if not points:
        raise ValueError("no contact geometry on the free product")
    return np.vstack(points)


def _forces(model, data, body):
    import mujoco

    forces = {}
    for i, contact in enumerate(data.contact):
        a, b = contact.geom
        if model.geom_bodyid[b] == body:
            a, b = b, a
        if model.geom_bodyid[a] != body or model.geom_bodyid[b] == body or contact.efc_address < 0:
            continue
        wrench = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, wrench)
        name = model.geom(b).name
        forces[name] = forces.get(name, 0.0) + max(0.0, float(wrench[0]))
    return forces


def _tilt(data, body):
    return float(np.rad2deg(np.arccos(np.clip(data.xmat[body, 8], -1, 1))))


def motion(model, points, tilt, *, gap):
    import mujoco
    from scipy.spatial.transform import Rotation

    data = mujoco.MjData(model)
    body = model.body("Product").id
    rotation = Rotation.from_rotvec([0, np.deg2rad(tilt), 0])
    rotated = rotation.apply(points)
    data.qpos[2] = gap - rotated[:, 2].min()
    data.qpos[3:7] = np.roll(rotation.as_quat(), 1)
    trace = np.empty((4 * HZ, len(DROP_COLUMNS)))
    for step in range(len(trace)):
        mujoco.mj_step(model, data)
        rotation = data.xmat[body].reshape(3, 3)
        heights = data.xpos[body, 2] + points @ rotation[2]
        trace[step] = [
            data.time,
            *data.xpos[body],
            heights.min(),
            heights.max(),
            np.linalg.norm(data.qvel[:3]),
            _forces(model, data, body).get("bench", 0.0),
        ]
    tail = trace[-HZ:]
    drift = float(np.linalg.norm(tail[:, 1:3] - tail[0, 1:3], axis=1).max() * 1000)
    support = float(tail[:, 7].mean() / (model.body_mass[body] * 9.81))
    forces = _forces(model, data, body)
    return {
        "tilt_deg": _tilt(data, body),
        "travel_mm": float(np.linalg.norm(data.qpos[:2]) * 1000),
        "active_contacts": sum(f > 1e-6 for f in forces.values()),
        "table_load_n": forces.get("bench", 0.0),
        "speed": float(np.linalg.norm(data.qvel[:3])),
        "duration_s": 4,
        "tail_drift_mm": drift,
        "tail_support_weight_ratio": support,
        "tail_lowest_range_mm": [float(tail[:, 4].min() * 1000), float(tail[:, 4].max() * 1000)],
        "tail_peak_speed_m_s": float(tail[:, 6].max()),
        "minimum_gap_during_drop_mm": float(trace[:, 4].min() * 1000),
        "_trace": trace,
        "settled": bool(
            drift <= 1
            and np.abs(tail[:, 4]).max() <= 0.001
            and tail[:, 6].max() <= 0.01
            and trace[:, 5].min() >= 0
            and 0.9 <= support <= 1.1
            and not data.warning.number.sum()
        ),
        "warnings": int(data.warning.number.sum()),
    }


def pinch(root, gauge, axis, force, observe, *, height_fraction, lateral_fraction):
    """Close two force-driven sliders, lift 60 mm and measure their independent normal forces."""
    import mujoco

    scene = copy.deepcopy(root)
    span = np.ptp(gauge, axis=0)
    world = scene.find("worldbody")
    for name, sign in (("left", -1), ("right", 1)):
        pos = gauge.mean(axis=0)
        pos[axis] += sign * (0.5 * span[axis] + 0.008)
        pos[2] = gauge[0, 2] + height_fraction * span[2]
        pos[1 - axis] += lateral_fraction * span[1 - axis]
        jaw = ET.SubElement(world, "body", name=name, pos=vec(pos))
        direction = np.eye(3)[axis] * -sign
        ET.SubElement(
            jaw,
            "joint",
            name=name,
            type="slide",
            axis=vec(direction),
            damping="5",
            limited="true",
            range=vec([-0.006, span[axis] * 0.48]),
        )
        ET.SubElement(jaw, "joint", name=name + "_lift", type="slide", axis="0 0 1", damping="8")
        ET.SubElement(jaw, "inertial", pos="0 0 0", mass=".12", diaginertia="3e-5 3e-5 3e-5")
        half = np.array([0.008, 0.008, 0.010])
        half[axis] = 0.004
        ET.SubElement(jaw, "geom", name=name, type="box", size=vec(half), friction=".65 .001 .0002")
    model = native(scene)
    data = mujoco.MjData(model)
    body = model.body("Product").id
    data.qpos[2] = 0.001 - gauge[0, 2]
    close_dofs = [model.joint(j).dofadr[0] for j in ("left", "right")]
    lift = [model.joint(j + "_lift") for j in ("left", "right")]
    dofs = [j.dofadr[0] for j in lift]
    coords = [j.qposadr[0] for j in lift]
    reference_z = None
    trace = np.empty((920, 6))
    for step in range(920):
        time = step / HZ
        data.qfrc_applied[close_dofs] = force * min(1, max(0, (time - 0.25) / 0.2))
        height = 0.06 * min(1, max(0, (time - 0.68) / 0.65))
        data.qfrc_applied[dofs] = (
            8000 * (height - data.qpos[coords]) - 12 * data.qvel[dofs] + 0.12 * 9.81
        )
        mujoco.mj_step(model, data)
        observe(model, data, step)
        if step == 315:
            reference_z = float(data.xpos[body, 2])
        loads = _forces(model, data, body)
        trace[step] = [
            data.time,
            data.xpos[body, 2],
            _tilt(data, body),
            *(loads.get(j, 0.0) for j in ("left", "right", "bench")),
        ]
    loads = trace[-HZ // 4 :, 3:6]
    lift_mm = float((data.xpos[body, 2] - reference_z) * 1000)
    tilt = _tilt(data, body)
    warnings = int(data.warning.number.sum())
    hold = trace[-len(loads) :]
    min_lift_mm = float((hold[:, 1].min() - reference_z) * 1000)
    sustained = bool(
        (loads[:, :2] > 1e-6).all()
        and (loads[:, 2] <= 1e-6).all()
        and min_lift_mm > 50
        and hold[:, 2].max() < 10
    )
    return {
        "force_N": force,
        "lift_mm": lift_mm,
        "tilt_deg": tilt,
        "warnings": warnings,
        "contacts": list(_forces(model, data, body)),
        "hold_samples": len(loads),
        "minimum_hold_lift_mm": min_lift_mm,
        "maximum_hold_tilt_deg": float(hold[:, 2].max()),
        "minimum_hold_jaw_force_n": loads[:, :2].min(axis=0).tolist(),
        "peak_hold_table_force_n": float(loads[:, 2].max()),
        "_trace": trace,
        "passed": bool(lift_mm > 50 and tilt < 10 and sustained and not warnings),
    }
