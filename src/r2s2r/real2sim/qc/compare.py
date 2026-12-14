"""Real against simulated, side by side: the single-frame check that comes before anything long
runs, and the whole-episode multi-view video with its metrics.

Isaac Sim only renders (``render``): the arms and the objects are put where a list of states
says, no physics, one image and one label image per camera and state. Everything that touches
the recording stays outside the simulator: ``check_states`` and ``trace_states`` write those
states (the episode's start, or a replay trace sampled at the real frames), and ``sheet`` and
``video`` put real and rendered frames together.

The render's output is kept proportional to light (the renderer's linear tone-mapping operator:
a filmic one bends colours in a way no camera response undoes). Appearance is then compared
after a per-camera colour response (a gain and an offset per channel), fitted on the table's
pixels of the first state only: the one surface that is measured in both images. Robots and objects are left out, so their colours stay an independent check: the sheet
reports the robots' pixels on their own, which is what a station's robot looks are tuned against.
Metrics per frame: the mean absolute difference of each view (0..255, after the response), and
per object in the front view the overlap (IoU) of its real mask with its rendered label; both
include occlusion by the arms.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from r2s2r.real2sim.assembly import silhouette as sil

BACKGROUND = ("table", "floor")  # label classes besides the robots and the objects
TONEMAP = ("/rtx/post/tonemap/op", 1)  # Omniverse RTX: 1 is the linear operator
RESPONSE_ON = ("table",)  # what the colour response is fitted on


def _states(station, objects: list[str], rows: list[dict]) -> dict:
    arms = list(station.arms)
    return {
        "arms": np.array(arms),
        "objects": np.array(objects),
        "frames": np.array([row["frame"] for row in rows]),
        "q": np.array([[row["q"][arm] for arm in arms] for row in rows], float),
        "pos": np.array([row["pos"] for row in rows], float),
        "quat": np.array([row["quat"] for row in rows], float),
    }


def check_states(station, log, poses: dict) -> dict:
    """One state, the episode's start: each arm at its measured joints at the front camera's
    start frame, each object at its registered pose."""
    frame = log.start_frames()[station.front]
    time = float(log.frame_times[station.front][frame])
    final = {name: entry["final"] for name, entry in poses["objects"].items()}
    half = {name: np.radians(pose["yaw_deg"]) / 2 for name, pose in final.items()}
    row = {
        "frame": frame,
        "q": {name: arm.targets(log.measured(name, time))[0] for name, arm in station.arms.items()},
        "pos": [[final[n]["x"], final[n]["y"], final[n]["z"]] for n in final],
        "quat": [[np.cos(half[n]), 0.0, 0.0, np.sin(half[n])] for n in final],
    }
    return _states(station, list(final), [row])


def trace_states(station, log, trace, stride: int = 1) -> dict:
    """One state per ``stride`` front-camera frames: the replay trace at that frame's time."""
    times = np.asarray(trace["t"], float)
    first = int(np.searchsorted(times, 0.0))
    arms = [str(a) for a in trace["arms"]]
    rows = []
    for frame, stamp in enumerate(log.frame_times[station.front]):
        if frame % stride:
            continue
        i = min(
            max(int(np.searchsorted(times, stamp - float(trace["t_start"]))), first), len(times) - 1
        )
        q = {arm: trace["q"][i, j] for j, arm in enumerate(arms)}
        rows.append({"frame": frame, "q": q, "pos": trace["pos"][i], "quat": trace["quat"][i]})
    return _states(station, [str(n) for n in trace["objects"]], rows)


def render(world: str, station: str, states: str, out_dir: str, subframes: int = 4) -> dict:
    """Render every camera of the station for each state (inside Isaac Sim): ``<out_dir>/<camera>/
    <state>.png`` and ``<state>-labels.png`` (0: unlabelled, otherwise 1 + the index in the
    returned ``classes``)."""
    import carb
    import cv2
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.types import ArticulationAction
    from pxr import Gf, Sdf

    out = Path(out_dir)
    record = json.loads(Path(station).read_text(encoding="utf-8"))
    data = np.load(states)
    arms, objects = [str(a) for a in data["arms"]], [str(n) for n in data["objects"]]
    classes = [*BACKGROUND, "robot", *objects]
    open_stage(str(Path(world).resolve()))
    carb.settings.get_settings().set(*TONEMAP)
    stage = omni.usd.get_context().get_stage()
    prims = {name: stage.GetPrimAtPath(f"/World/Objects/{name}") for name in objects}
    for prim in prims.values():  # posed by hand for the picture: no dynamics
        prim.CreateAttribute("physics:rigidBodyEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    sim = World(physics_dt=1 / 250, rendering_dt=1 / 250, stage_units_in_meters=1.0)
    handles = {}
    for arm in arms:
        prim_path = record["prims"]["robots"][arm]["prim"]
        handles[arm] = sim.scene.add(SingleArticulation(prim_path=prim_path, name=f"arm_{arm}"))
    sim.reset()
    sim.get_physics_context().set_gravity(0.0)
    carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
    dof = {arm: [*record["arms"][arm]["joints"], *record["arms"][arm]["fingers"]] for arm in arms}
    index = {a: np.array([handles[a].get_dof_index(name) for name in dof[a]]) for a in arms}
    rep.orchestrator.set_capture_on_play(False)
    views = {}
    for key, prim_path in record["prims"]["cameras"].items():
        product = rep.create.render_product(prim_path, tuple(record["cameras"][key]["size"]))
        colour = rep.AnnotatorRegistry.get_annotator("rgb")
        labels = rep.AnnotatorRegistry.get_annotator(
            "semantic_segmentation", init_params={"colorize": False}
        )
        colour.attach(product)
        labels.attach(product)
        views[key] = (colour, labels)
        (out / key).mkdir(parents=True, exist_ok=True)
    for k in range(len(data["q"])):
        for j, arm in enumerate(arms):
            q = data["q"][k, j]
            handles[arm].set_joint_positions(q, joint_indices=index[arm])
            handles[arm].set_joint_velocities(np.zeros(len(q)), joint_indices=index[arm])
            handles[arm].apply_action(
                ArticulationAction(joint_positions=q, joint_indices=index[arm])
            )
        for b, name in enumerate(objects):
            prims[name].GetAttribute("xformOp:translate").Set(
                Gf.Vec3d(*[float(v) for v in data["pos"][k, b]])
            )
            prims[name].GetAttribute("xformOp:orient").Set(
                Gf.Quatd(*[float(v) for v in data["quat"][k, b]])
            )
        sim.step(render=False)
        rep.orchestrator.step(
            rt_subframes=subframes, delta_time=0.0, pause_timeline=False, wait_for_render=True
        )
        for key, (colour, labels) in views.items():
            rgb = np.asarray(colour.get_data())[:, :, :3].astype(np.uint8)
            cv2.imwrite(str(out / key / f"{k:06d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            found = labels.get_data()
            ids = np.asarray(found["data"]).astype(np.int64)
            image = np.zeros(ids.shape, np.uint8)
            for number, entry in found["info"]["idToLabels"].items():
                names = str(entry.get("class") if isinstance(entry, dict) else entry).split(",")
                hit = next((n for n in names if n in classes), None)
                if hit is not None:
                    image[ids == int(number)] = 1 + classes.index(hit)
            cv2.imwrite(str(out / key / f"{k:06d}-labels.png"), image)
    settings = carb.settings.get_settings()
    result = {
        "states": len(data["q"]),
        "classes": classes,
        "cameras": list(views),
        "frames": [int(f) for f in data["frames"]],
        "renderer": f"{settings.get('/app/name')} {settings.get('/app/version')}",
        "tonemap": "linear" if settings.get(TONEMAP[0]) == TONEMAP[1] else "other",
    }
    (out / "render.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def colour_response(real, rendered, labels, classes: list[str]) -> np.ndarray:
    """A camera's colour response (4, 3): rendered BGR times a gain plus an offset, per channel
    (no cross-talk, which would turn saturated hues), fitted on the table's pixels. A plain table
    has too little contrast to tell a gain from an offset: a fit outside what a camera plausibly
    does (gain 0.5..2, offset within 32 of 255) is replaced by a gain alone."""
    import cv2

    wanted = [1 + classes.index(name) for name in RESPONSE_ON if name in classes]
    fitted_on = cv2.erode(np.isin(labels, wanted).astype(np.uint8), np.ones((5, 5), np.uint8))
    chosen = fitted_on.astype(bool)
    target, source = real[chosen][::5].astype(float), rendered[chosen][::5].astype(float)
    response = np.zeros((4, 3))
    for channel in range(3):
        s, t = source[:, channel], target[:, channel]
        gain, offset = np.linalg.lstsq(np.c_[s, np.ones(len(s))], t, rcond=None)[0]
        if not (0.5 <= gain <= 2.0 and abs(offset) <= 32.0):
            gain, offset = float(s @ t / max(float(s @ s), 1e-9)), 0.0
        response[channel, channel], response[3, channel] = gain, offset
    return response


def respond(image, response: np.ndarray) -> np.ndarray:
    flat = np.c_[image.reshape(-1, 3).astype(float), np.ones(image.size // 3)] @ response
    return np.clip(flat, 0, 255).reshape(image.shape).astype(np.uint8)


def _titled(image, text: str) -> np.ndarray:
    import cv2

    image = image.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(
        image, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
    )
    return image


def _rendered(folder: Path, key: str, state: int):
    import cv2

    return cv2.imread(str(folder / key / f"{state:06d}.png")), cv2.imread(
        str(folder / key / f"{state:06d}-labels.png"), cv2.IMREAD_GRAYSCALE
    )


def _overlap(task, front: str, real, labels, classes: list[str], frame: int) -> dict:
    out = {}
    for name, item in task.objects.items():
        mask = item.cue.mask(real, front, "front", frame) if item.cue else None
        if mask is None or name not in classes:
            continue
        mask, drawn = sil.filled(mask), labels == 1 + classes.index(name)
        union = int((mask | drawn).sum())
        out[name] = {
            "iou": float((mask & drawn).sum() / union) if union else None,
            "real_px": int(mask.sum()),
            "sim_px": int(drawn.sum()),
        }
    return out


def _on_robots(real, fixed, labels, classes: list[str]) -> dict:
    """Real against rendered on the pixels the render gives to a robot, a few pixels inside its
    outline (at the outline a pixel of misalignment decides): the mean colours (BGR) and the mean
    absolute difference."""
    import cv2

    drawn_as = (labels == 1 + classes.index("robot")).astype(np.uint8)
    inside = cv2.erode(drawn_as, np.ones((5, 5), np.uint8)).astype(bool)
    if not inside.any():
        return {"pixels": 0}
    there, drawn = real[inside].astype(float), fixed[inside].astype(float)
    return {
        "pixels": int(inside.sum()),
        "mae_after_response": float(np.abs(drawn - there).mean()),
        "real_bgr": there.mean(axis=0).tolist(),
        "rendered_bgr": drawn.mean(axis=0).tolist(),
    }


def sheet(station, task, real: dict, folder: str | Path, out_dir: str | Path) -> dict:
    """The single-frame check: per camera the real start frame, the raw render and the render
    after the camera's response, in one picture, with the numbers next to it."""
    import cv2

    folder, out = Path(folder), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((folder / "render.json").read_text(encoding="utf-8"))
    rows, report = [], {"cameras": {}, "objects": {}, "renderer": meta["renderer"]}
    for key in meta["cameras"]:
        rendered, labels = _rendered(folder, key, 0)
        response = colour_response(real[key], rendered, labels, meta["classes"])
        fixed = respond(rendered, response)
        report["cameras"][key] = {
            "mae_raw": float(np.abs(rendered.astype(float) - real[key]).mean()),
            "mae_after_response": float(np.abs(fixed.astype(float) - real[key]).mean()),
            "robots": _on_robots(real[key], fixed, labels, meta["classes"]),
            "response": response.tolist(),
        }
        rows.append(
            np.hstack(
                [
                    _titled(real[key], f"real {key}"),
                    _titled(rendered, "render, raw"),
                    _titled(fixed, "render + camera response (background fit)"),
                ]
            )
        )
        if key == station.front:
            report["objects"] = _overlap(
                task, key, real[key], labels, meta["classes"], meta["frames"][0]
            )
    cv2.imwrite(str(out / "check.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    (out / "check.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def video(station, task, log, folder: str | Path, out_dir: str | Path, caption: str = "") -> dict:
    """The whole episode: real frames on top, renders of the replayed states below (after each
    camera's response), H.264, with per-frame metrics in ``metrics.json``."""
    import av
    import cv2

    from r2s2r.datasets.episode_log import frames as decode

    folder, out = Path(folder), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((folder / "render.json").read_text(encoding="utf-8"))
    keys, classes, wanted = meta["cameras"], meta["classes"], meta["frames"]
    stride = wanted[1] - wanted[0] if len(wanted) > 1 else 1
    readers = {key: enumerate(decode(log.videos[key])) for key in keys}
    width, height = station.views[keys[0]].size
    target = out / "comparison.mp4"
    container = av.open(str(target), "w")
    stream = container.add_stream("h264", rate=Fraction(log.fps / stride).limit_denominator(1000))
    stream.width, stream.height, stream.pix_fmt = width * len(keys), 2 * height + 36, "yuv420p"
    stream.options = {"crf": "20"}
    metrics = {"t_s": [], "mae": {key: [] for key in keys}, "iou": {}}
    responses, stills = (
        {},
        {int(len(wanted) * f) for f in (0.0, 0.25, 0.5, 0.75)} | {len(wanted) - 1},
    )
    start = float(log.frame_times[station.front][wanted[0]])
    for state, frame in enumerate(wanted):
        real = {}
        for key, reader in readers.items():
            real[key] = next(image for index, image in reader if index == frame)
        top, bottom = [], []
        seconds = float(log.frame_times[station.front][frame]) - start
        for key in keys:
            rendered, labels = _rendered(folder, key, state)
            if key not in responses:
                responses[key] = colour_response(real[key], rendered, labels, classes)
            fixed = respond(rendered, responses[key])
            mae = float(np.abs(fixed.astype(float) - real[key]).mean())
            metrics["mae"][key].append(mae)
            top.append(_titled(real[key], f"real {key}  t={seconds:5.2f}s"))
            bottom.append(_titled(fixed, f"replay {key}  MAE {mae:.1f}"))
            if key == station.front:
                for name, row in _overlap(task, key, real[key], labels, classes, frame).items():
                    metrics["iou"].setdefault(name, []).append(
                        row["iou"] if max(row["real_px"], row["sim_px"]) >= 50 else None
                    )
        metrics["t_s"].append(seconds)
        bar = np.zeros((36, width * len(keys), 3), np.uint8)
        overlaps = " ".join(
            f"{n} {v[-1]:.2f}" for n, v in metrics["iou"].items() if v[-1] is not None
        )
        cv2.putText(
            bar,
            f"top: real | bottom: replay of the recorded commands | {caption} | front IoU {overlaps}",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        picture = np.vstack([np.hstack(top), np.hstack(bottom), bar])
        for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format="bgr24")):
            container.mux(packet)
        if state in stills:
            cv2.imwrite(
                str(out / f"still-{seconds:06.2f}s.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 90]
            )
    for packet in stream.encode():
        container.mux(packet)
    container.close()

    def summary(values: list) -> dict | None:
        kept = np.array([v for v in values if v is not None], float)
        return (
            {
                "mean": float(kept.mean()),
                "median": float(np.median(kept)),
                "p10": float(np.percentile(kept, 10)),
                "p90": float(np.percentile(kept, 90)),
                "frames": len(kept),
            }
            if len(kept)
            else None
        )

    report = {
        "video": target.name,
        "frames": len(wanted),
        "stride": stride,
        "renderer": meta["renderer"],
        "caption": caption,
        "mae_after_response": {key: summary(values) for key, values in metrics["mae"].items()},
        "front_object_iou": {name: summary(values) for name, values in metrics["iou"].items()},
        "responses": {key: response.tolist() for key, response in responses.items()},
        "per_frame": metrics,
    }
    (out / "metrics.json").write_text(json.dumps(report) + "\n", encoding="utf-8")
    return {key: value for key, value in report.items() if key != "per_frame"}
