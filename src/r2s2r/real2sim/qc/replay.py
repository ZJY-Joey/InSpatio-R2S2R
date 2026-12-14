"""Replay one recorded episode in Isaac Sim: the recorded commands, the world's physics.

``prepare`` turns an episode log into what the simulator needs: per arm the joint targets with
their times (each finger joint at its factor times the commanded gripper opening). ``run`` is
the Isaac Sim side: both arms start at their first measured row, the objects at their registered
poses; the world settles for ``settle_s`` holding that state; then each arm follows its
commands, zero-order hold on the log's clock, with gravity on. The trace keeps, at about 125 Hz,
the time, joint positions and targets, each object's pose and speed, and what each object
touches (PhysX contact reports). Nothing is tuned here: a replay that fails is a finding.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TRACE_HZ = 125.0


def prepare(station, log, path: str | Path) -> Path:
    """Write the replay's commands (``.npz``) from an episode log and the station's arms."""
    arrays = {"t_start": log.start, "t_end": max(float(t[-1]) for t, _ in log.command.values())}
    for name, arm in station.arms.items():
        times, rows = log.command[name]
        arrays[f"{name}.times"] = np.asarray(times, float)
        arrays[f"{name}.targets"] = arm.targets(rows)
        arrays[f"{name}.initial"] = arm.targets(log.commanded(name, log.start - 1.0))[0]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def run(
    world: str,
    station: str,
    commands: str,
    out_dir: str,
    objects: list[str],
    physics_hz: int,
    settle_s: float = 0.5,
    tail_s: float = 1.5,
) -> dict:
    """Replay inside Isaac Sim; writes ``trace.npz`` and ``replay.json`` into ``out_dir``."""
    import carb
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.types import ArticulationAction
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    record = json.loads(Path(station).read_text(encoding="utf-8"))
    data = np.load(commands)
    t_start, t_end = float(data["t_start"]), float(data["t_end"]) + tail_s
    arms = list(record["arms"])
    robot_prim = {arm: record["prims"]["robots"][arm]["prim"] for arm in arms}
    dof = {arm: [*record["arms"][arm]["joints"], *record["arms"][arm]["fingers"]] for arm in arms}
    fingers = {arm: record["arms"][arm]["finger_links"] for arm in arms}
    open_stage(str(Path(world).resolve()))
    sim = World(physics_dt=1 / physics_hz, rendering_dt=1 / physics_hz, stage_units_in_meters=1.0)
    handles = {
        a: sim.scene.add(SingleArticulation(prim_path=robot_prim[a], name=f"arm_{a}")) for a in arms
    }
    bodies = {
        n: sim.scene.add(SingleRigidPrim(prim_path=f"/World/Objects/{n}", name=f"object_{n}"))
        for n in objects
    }
    sim.reset()
    index = {a: np.array([handles[a].get_dof_index(name) for name in dof[a]]) for a in arms}

    def target_at(arm: str, time: float) -> np.ndarray:
        k = int(np.searchsorted(data[f"{arm}.times"], time, side="right")) - 1
        return data[f"{arm}.initial"] if k < 0 else data[f"{arm}.targets"][k]

    for arm, handle in handles.items():
        first = target_at(arm, t_start - 1.0)
        handle.set_joint_positions(first, joint_indices=index[arm])
        handle.set_joint_velocities(np.zeros(len(first)), joint_indices=index[arm])
        handle.apply_action(ArticulationAction(joint_positions=first, joint_indices=index[arm]))

    def who(path: str) -> str:
        for name in objects:
            if path == f"/World/Objects/{name}" or path.startswith(f"/World/Objects/{name}/"):
                return name
        for arm in arms:
            if path.startswith(robot_prim[arm] + "/"):
                return next((f"{arm}:{link}" for link in fingers[arm] if f"/{link}" in path), arm)
        return "table" if path.startswith("/World/Table") else "other"

    keys = [
        "table",
        *objects,
        *(f"{a}:{link}" for a in arms for link in fingers[a]),
        *arms,
        "other",
    ]
    physx = get_physx_simulation_interface()
    keep = max(1, round(physics_hz / TRACE_HZ))
    settle_steps, steps = int(settle_s * physics_hz), int((t_end - t_start) * physics_hz)
    rows = {"t": [], "q": [], "target": [], "pos": [], "quat": [], "speed": [], "contact": []}
    sys.stdout.write(f"REPLAY START {t_end - t_start:.1f} s at {physics_hz} Hz\n")
    for k in range(-settle_steps, steps):
        time = t_start + max(k, 0) / physics_hz
        asked = {a: target_at(a, time if k >= 0 else t_start - 1.0) for a in arms}
        for arm, handle in handles.items():
            handle.apply_action(
                ArticulationAction(joint_positions=asked[arm], joint_indices=index[arm])
            )
        sim.step(render=False)
        headers, _ = physx.get_contact_report()
        touch = np.zeros((len(objects), len(keys)), bool)
        for header in headers:
            first, second = (
                who(str(PhysicsSchemaTools.intToSdfPath(a))) for a in (header.actor0, header.actor1)
            )
            for one, other in ((first, second), (second, first)):
                if one in objects:
                    touch[objects.index(one), keys.index(other)] = True
        if k % keep:
            continue
        rows["t"].append(time - t_start if k >= 0 else k / physics_hz)
        rows["q"].append(
            np.stack([handles[a].get_joint_positions(joint_indices=index[a]) for a in arms])
        )
        rows["target"].append(np.stack([asked[a] for a in arms]))
        poses = [bodies[n].get_world_pose() for n in objects]
        rows["pos"].append(np.stack([p for p, _ in poses]))
        rows["quat"].append(np.stack([q for _, q in poses]))
        rows["speed"].append(
            np.array([np.linalg.norm(bodies[n].get_linear_velocity()) for n in objects])
        )
        rows["contact"].append(touch)
        if k > 0 and k % (5 * physics_hz) == 0:
            sys.stdout.write(f"t {time - t_start:.1f}\n")
            sys.stdout.flush()
    np.savez_compressed(
        out / "trace.npz",
        **{name: np.asarray(values) for name, values in rows.items()},
        t_start=t_start,
        contact_keys=np.array(keys),
        objects=np.array(objects),
        arms=np.array(arms),
        joint_names=np.array([dof[a] for a in arms]),
    )
    settings = carb.settings.get_settings()
    meta = {
        "world": str(world),
        "physics_hz": physics_hz,
        "settle_s": settle_s,
        "tail_s": tail_s,
        "t_start": t_start,
        "duration_s": t_end - t_start,
        "command_rule": "zero-order hold of the recorded commands on the log's clock",
        "simulator": f"{settings.get('/app/name')} {settings.get('/app/version')}",
        "final_positions_m": {n: rows["pos"][-1][i].tolist() for i, n in enumerate(objects)},
    }
    (out / "replay.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta
