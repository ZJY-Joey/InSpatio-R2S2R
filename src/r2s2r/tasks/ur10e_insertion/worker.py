"""Headless Isaac Sim 5.1 worker. Load Kit extensions only after starting SimulationApp."""

import json
import time
from pathlib import Path

from r2s2r.tasks.ur10e_insertion.io_utils import _log, load
from r2s2r.tasks.ur10e_insertion.io_utils import digest as sha
from r2s2r.tasks.ur10e_insertion.task_cfg import Station


def run(task: Station, run_dir: Path, mode: str, gpu: int) -> None:
    """Start one isolated process per stage and finish all its episodes."""
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "active_gpu": gpu,
            "physics_gpu": gpu,
            "width": 640,
            "height": 480,
            "anti_aliasing": 2,
        }
    )
    try:
        _batch(task, run_dir, mode, app)
    except BaseException:
        import logging

        logging.getLogger(__name__).exception("Isaac batch failed")
        raise
    finally:
        # Keep error propagation under Python's control after shutdown.
        app.close()


def _batch(task: Station, run_dir: Path, mode: str, app) -> None:
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import RigidPrim, SingleArticulation, SingleRigidPrim
    from isaacsim.core.utils.stage import open_stage
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    from scipy.spatial.transform import Rotation

    from r2s2r.real2sim.assembly.station_layer import author_camera

    cfg = task.readconfig("case")
    spec = task.readconfig("drives")
    keys = list(spec["bodies"])
    cal = task.readconfig("calibration")["cameras"]
    scene = task.assets / "scene"
    assert sha(scene / "driven.usdc") == cfg["stage_sha256"] == cfg["source_stage_sha256"]
    assert not cfg["changed_attrs"] and cfg["effective_open_mm"] == 82.5

    def setup(e, physical):
        rep.orchestrator.set_capture_on_play(False)
        assert open_stage(str(scene / ("split.usda" if physical else "render.usda")))
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        init = load(run_dir / e / "scene.json")
        t = np.array(init["world_opst"])
        views = {"wrist_cam": {"path": "/World/Arm/wrist_3_link/wrist_cam"}}
        author_camera(
            stage,
            "/World/opst_cam",
            {"pose": t, "size": [640, 480], "K": cal["front"]["intrinsics"]["K"]},
        )
        author_camera(
            stage,
            views["wrist_cam"]["path"],
            {
                "pose": cal["arm"]["T_wrist_3_link_camera"]["matrix"],
                "size": [640, 480],
                "K": cal["arm"]["intrinsics"]["K"],
            },
        )
        for key in ["block", "tray"]:
            init[key] = np.asarray(init[key])
        task.apply_reset(stage, init)
        return stage, init

    def targets(arm, q, g):
        vals = task.drive_targets(q, g)
        return np.array([vals[k] for k in arm.dof_names])

    def simulate(e):
        stage, init = setup(e, True)
        from r2s2r.tasks.ur10e_insertion.actuator import apply_linkage

        apply_linkage(task, stage)

        joint = UsdPhysics.DriveAPI.Get(
            stage.GetPrimAtPath("/World/Arm/plus_knuckle_joint"), "angular"
        )
        np.testing.assert_allclose(
            [
                joint.GetStiffnessAttr().Get(),
                joint.GetDampingAttr().Get(),
                joint.GetMaxForceAttr().Get(),
            ],
            [5.6, 0.067, 5.0],
        )
        for part, fn in [
            ("tip", "Arm/minus_tip/PadContact"),
            ("tip", "Arm/plus_tip/PadContact"),
            ("wall", "tray/Long_0"),
            ("cloth", "ClothBack"),
            ("block", "block/Collider"),
            ("rubber", "tray/Pad_00"),
        ]:
            mat = UsdShade.MaterialBindingAPI(
                stage.GetPrimAtPath("/World/" + fn)
            ).ComputeBoundMaterial("physics")[0]
            mapi = UsdPhysics.MaterialAPI(mat.GetPrim())
            np.testing.assert_allclose(
                [
                    mapi.GetStaticFrictionAttr().Get(),
                    mapi.GetDynamicFrictionAttr().Get(),
                ],
                ([0.6, 0.4] if part == "rubber" else [0.5, 0.5]),
            )

        f = run_dir / e / "targets.npz"
        assert sha(f) == init["targets_sha256"]
        with np.load(f, allow_pickle=False) as src:
            q = src["q"]
            command = src["closure"]
        assert q.shape == (len(command), 6) and np.isfinite(q).all()
        dt = 1 / 240
        sim = World(physics_dt=dt, rendering_dt=1 / 60, stage_units_in_meters=1.0)
        arm = sim.scene.add(SingleArticulation(prim_path="/World/Arm", name="arm"))
        block = sim.scene.add(SingleRigidPrim(prim_path="/World/block", name="block"))
        sim.reset()
        _log(
            "DEVICE",
            sim.device,
        )
        assert abs(block.get_mass() - 0.0176) < 1e-8
        arm.set_joint_positions(targets(arm, q[0], 0))
        arm.set_joint_velocities(np.zeros(12))
        task.apply_action(arm, q[0], 0)
        return replay(e, stage, sim, arm, block, q, command)

    def replay(e, stage, sim, arm, block, q, command):
        out = run_dir / e / "physics.npz"
        dt = 1 / 240
        links = {}
        for key in keys:
            link = RigidPrim(
                prim_paths_expr=spec["bodies"][key]["path"],
                name="probe_" + key,
                reset_xform_properties=False,
            )
            link.initialize()
            links[key] = link
        tray_view = RigidPrim(
            prim_paths_expr="/World/tray",
            name="moving_tray",
            reset_xform_properties=False,
        )
        tray_view.initialize()
        assert abs(tray_view.get_masses()[0] - 2.0) < 1e-6
        contact = RigidPrim(
            prim_paths_expr="/World/block",
            reset_xform_properties=False,
            name="probe_contacts",
            track_contact_forces=True,
            disable_stablization=False,
            contact_filter_prim_paths_expr=[
                "/World/Arm/minus_tip",
                "/World/Arm/plus_tip",
                "/World/ClothBack",
                "/World/tray",
            ],
        )
        contact.initialize()
        order = [arm.dof_names.index(k) for k in task.readconfig("task")["action_joint_order"]]

        def pose_of(link):
            p, q = link.get_world_poses()
            return np.concatenate((p[0], q[0]))

        def tray():
            return np.array(
                UsdGeom.Xformable(stage.GetPrimAtPath("/World/tray")).GetLocalTransformation()
            ).T

        data = {
            k: []
            for k in [
                "dof",
                "vel",
                "block",
                "v",
                "omega",
                "tips",
                "wrist",
                "contact",
                "net",
                "links",
                "tray",
            ]
        }
        initial_tray = tray()
        data["tray_dynamic"] = []
        from r2s2r.tasks.ur10e_insertion.actuator import Rate

        assert set(np.unique(command)) == {0, 1}
        active = Rate(task, arm)
        from r2s2r.tasks.ur10e_insertion.actuator import ClosureDrive

        limit_history = []
        driver = ClosureDrive(task.readconfig("profile"), active.set)
        frames = len(q)
        for i in range(-15, frames):
            j = max(i, 0)
            # A single target for each 8-substep interval. No qd feed-forward or object override.
            bit = 0 if i < 0 else int(command[j])
            task.apply_action(arm, q[j], bit)
            for _ in range(8):
                limit_history.append(driver.substep(bit))
                sim.step(render=False)
                data["tray_dynamic"].append(pose_of(tray_view))
                data["dof"].append(arm.get_joint_positions().copy())
                data["vel"].append(arm.get_joint_velocities().copy())
                data["block"].append(np.concatenate(block.get_world_pose()))
                data["v"].append(block.get_linear_velocity().copy())
                data["omega"].append(block.get_angular_velocity().copy())
                data["wrist"].append(pose_of(links["wrist_3_link"]))
                data["tips"].append([pose_of(links[k + "_tip"]) for k in ["minus", "plus"]])
                data["net"].append(contact.get_net_contact_forces(dt=dt)[0].copy())
                data["contact"].append(contact.get_contact_force_matrix(dt=dt)[0].copy())
            data["links"].append([pose_of(link) for link in links.values()])
            data["tray"].append(initial_tray)
            if i == 0:
                _log(
                    "STEP",
                    i,
                    data["block"][-1][:3],
                    data["contact"][-1].shape,
                )
        for name, v in data.items():
            assert np.isfinite(v).all(), name
        assert len(data["block"]) == 120 + 8 * frames
        np.savez(
            out.with_suffix(".part.npz"),
            case="split",
            episode=e,
            scene_sha=sha(scene / "split.usda"),
            input_sha=sha(run_dir / e / "targets.npz"),
            initial_sha=sha(run_dir / e / "scene.json"),
            worker_sha=sha(Path(__file__)),
            **data,
            limits=active.log,
            limit_history=limit_history,
            gripper_idx=active.gi,
            keys=keys,
            order=order,
            dof_names=arm.dof_names,
            command=command,
            q_ref=q,
            dt=dt,
            warmup=120,
            steps=8,
            mass=block.get_mass(),
            self_collision=arm.get_enabled_self_collisions(),
        )

        out.with_suffix(".part.npz").replace(out)
        sim.stop()
        sim.clear()
        World.clear_instance()
        omni.usd.get_context().close_stage()
        app.update()

    def view(stage):
        objs = [
            *[spec["bodies"][k]["path"] for k in keys],
            "/World/block",
            "/World/tray",
        ]
        ops = [UsdGeom.Xformable(stage.GetPrimAtPath(p)).GetOrderedXformOps()[0] for p in objs]
        streams = []
        for name in ["/World/opst_cam", "/World/Arm/wrist_3_link/wrist_cam"]:
            prod = rep.create.render_product(name, (640, 480))
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach(prod)
            streams.append((prod, rgb))

        def capture(sub):
            rep.orchestrator.step(rt_subframes=sub, delta_time=0.0, wait_for_render=True)
            pair = np.stack([np.asarray(a.get_data())[:, :, :3] for _, a in streams])
            assert pair.shape == (2, 480, 640, 3) and pair.dtype == np.uint8
            assert min(x.std() for x in pair) > 5
            return pair

        return ops, capture

    render_state = None

    def render(e):
        import cv2

        nonlocal render_state
        # State comes from the end of the previous control interval. Action starts now.
        folder = run_dir / e
        result = load(folder / "audit.json")
        assert result["passed"] and result["sha256"] == sha(folder / "physics.npz")
        if render_state is None:
            render_state = view(setup(e, False)[0])
        ops, capture = render_state
        init = load(folder / "scene.json")
        d = np.load(folder / "physics.npz", allow_pickle=False)
        assert list(d["keys"]) == keys and d["steps"] == 8 and d["warmup"] == 120
        frames = init["frames"]
        slots = 119 + np.arange(frames) * 8
        assert len(d["links"][14:-1]) == frames
        poses = np.concatenate(
            (
                d["links"][14:-1],
                d["block"][slots, None],
                d["tray_dynamic"][slots, None],
            ),
            axis=1,
        )
        phases = init["events"]
        indices = [
            0,
            phases["close"] + 18,
            phases["lift"] + 25,
            phases["insert"] + 19,
            phases["release"] + 15,
            frames - 1,
        ]
        full = mode == "render"
        if full and (folder / "render.json").exists() and (folder / "rgb.npy").exists():
            if load(folder / "render.json")["physics"] != result["sha256"]:
                raise RuntimeError("Existing render belongs to a different physics trace")
            return
        if full:
            out = np.lib.format.open_memmap(
                folder / "rgb.partial.npy",
                mode="w+",
                dtype=np.uint8,
                shape=(frames, 2, 480, 640, 3),
            )
        start = time.monotonic()
        for j in range(frames) if full else indices:
            pose = poses[j]
            mats = np.repeat(np.eye(4)[None], len(ops), axis=0)
            mats[:, :3, :3] = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix()
            mats[:, :3, 3] = pose[:, :3]
            for op, t in zip(ops, mats, strict=True):
                op.Set(Gf.Matrix4d(*t.T.ravel()))
            if j == 0 or not full:
                # RTX temporal history survives discontinuous pose changes, including
                # a seated block in the previous episode. Keep the simulation clock
                # frozen while the image converges. Never export these frames.
                for _ in range(40):
                    rep.orchestrator.step(rt_subframes=3, delta_time=0.0, wait_for_render=True)
            z = capture(3 if full else 6)
            if full:
                out[j] = z
            if j in indices:
                name = "key" if full else "preview"
                assert cv2.imwrite(str(folder / f"{name}_{j:04d}.png"), np.hstack(z)[:, :, ::-1])
            if j % 60 == 0:
                _log(
                    "FRAME",
                    e,
                    j,
                    frames,
                    time.monotonic() - start,
                )
        if full:
            out.flush()
            del out
            (folder / "rgb.partial.npy").replace(folder / "rgb.npy")
        meta = {
            "id": e,
            "physics": result["sha256"],
            "timestamps": "before action, substep index 119 + 8 * frame_index",
            "raw": full,
            "frames": frames if full else indices,
            "views": ["opst_cam", "wrist_cam"],
            "shape": [480, 640, 3],
            "time_s": time.monotonic() - start,
            "subframes": 3 if full else 6,
            "static_render_warmup_steps": 40,
            "warmup_delta_time_s": 0.0,
            "engine": "Isaac Sim 5.1 RTX",
            "calibration": "20261219",
            "scene": sha(scene / "render.usda"),
        }
        (folder / (mode + ".json")).write_text(json.dumps(meta, indent=2))
        d.close()

    plan = load(run_dir / "plan.json")
    for entry in plan["episodes"]:
        e = entry["id"]
        if sha(run_dir / e / "scene.json") != entry["scene_sha256"]:
            raise ValueError(f"Scene changed for {e}")
        stamp = time.monotonic()
        if mode == "physics":
            if not (run_dir / e / "physics.npz").exists():
                simulate(e)
        elif mode in ("render", "preview"):
            if load(run_dir / e / "audit.json")["passed"]:
                render(e)
            else:
                _log("excluded", e)
                continue
        else:
            raise ValueError(mode)
        _log("finished", mode, e, round(time.monotonic() - stamp, 2))
    _log("batch complete", mode)
