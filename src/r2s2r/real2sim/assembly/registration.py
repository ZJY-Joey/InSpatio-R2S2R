"""Where each object stands at the start of a recorded episode, from RGB only.

Stage 1, the fixed front camera's start frame: every object stands on the table, and its pose
(x, y, yaw; on request its size) is the one whose projected silhouette matches the object's mask
in 120 directions.

Stage 2, the wrist camera of the arm that acts on the object, before anything touches it. The
rules were fixed before any result was looked at; a gripper's recorded motion only bounds time
windows and never enters a position:

1. Untouched frames only. An object a gripper picks up: frames end ``GRASP_LEAD`` before that
   gripper starts closing on it. An object that only supports others: frames end
   ``SUPPORT_LEAD`` before the carrying gripper's final descent to the first release (from where
   its tool point was last ``DESCENT`` above its height at the release), and never later than
   ``SUPPORT_RELEASE`` before the release. Every window also ends ``FIRST_MOVE_LEAD`` before the
   object's first move seen by the front camera (a gripper may push an object before closing).
2. Static camera: at the exposure (frame time plus the measured camera offset) the optical centre
   moves under ``MAX_SPEED`` and turns under ``MAX_TURN``.
3. Only the wrist camera of the arm that acts on the object: its pose comes from the same
   kinematic chain as the fingers that will touch it.
4. The object at rest: a frame is dropped if the front camera at that moment shows the object's
   mask growing beyond its start footprint.
5. Partial silhouettes: of the 120 directions only those whose extreme silhouette point lies clear
   of the image border, of the projected finger collision meshes and of the other objects are
   fitted, and a frame needs enough of them, spread around, a large enough mask and a good fit.
6. The estimate is the median of the closest views; with too few frames, or frames that
   disagree, the front-camera estimate stays and the record says why.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from r2s2r.datasets.episode_log import EpisodeLog
from r2s2r.real2sim.assembly import silhouette as sil
from r2s2r.real2sim.assembly.station_layer import Station, View
from r2s2r.real2sim.assembly.world import Task, WorldObject
from r2s2r.real2sim.importers.robot_description import Arm

POSES_SPEC = "r2s2r.world_start_poses/v0"
GRASP_LEAD, SUPPORT_LEAD, SUPPORT_RELEASE, DESCENT, FIRST_MOVE_LEAD = 0.2, 0.2, 0.5, 0.015, 0.3
MAX_SPEED, MAX_TURN = 0.030, 10.0  # m/s, deg/s
GROW_PX, GROW_MIN, GROW_RING, GROW_FRAMES = 40, 3, 18, 3
EDGE_CLEAR, FINGER_GROW, OTHER_GROW = 4, 15, 7  # px
MIN_DIRS, MAX_GAP_DEG, MIN_AREA, MAX_RMSE, MAX_SIGMA = 30, 150.0, 2500, 3.0, 0.002
MAX_FRAMES, MIN_FRAMES, MAX_SPREAD, MAX_TRIES = 12, 3, 0.005, 40
MIN_START_AREA = 150  # px of an object in the front start frame
FRONT_MARK, FINAL_MARK, HIDDEN_MARK = (0, 0, 255), (0, 255, 0), (0, 255, 255)  # BGR, evidence
PARAMETERS = {
    "grasp_lead_s": GRASP_LEAD,
    "support_lead_s": SUPPORT_LEAD,
    "support_release_s": SUPPORT_RELEASE,
    "descent_m": DESCENT,
    "first_move_lead_s": FIRST_MOVE_LEAD,
    "max_speed_m_s": MAX_SPEED,
    "max_turn_deg_s": MAX_TURN,
    "moved_px": GROW_PX,
    "edge_clear_px": EDGE_CLEAR,
    "finger_grow_px": FINGER_GROW,
    "other_grow_px": OTHER_GROW,
    "min_dirs": MIN_DIRS,
    "max_gap_deg": MAX_GAP_DEG,
    "min_area_px": MIN_AREA,
    "max_rmse_px": MAX_RMSE,
    "max_sigma_m": MAX_SIGMA,
    "max_frames": MAX_FRAMES,
    "min_frames": MIN_FRAMES,
    "max_spread_m": MAX_SPREAD,
}


def gripper_events(log: EpisodeLog, grasp: dict) -> dict[str, dict[str, list[float]]]:
    """Per arm, when its gripper starts closing and when it opens again, from the command alone.
    A closing starts where the command leaves its open plateau on the way below the threshold."""
    events = {}
    for arm, (times, rows) in log.command.items():
        opening = rows[:, -1]
        shut = opening < grasp["closing_below_m"]
        closing: list[float] = []
        for i in np.flatnonzero(shut[1:] & ~shut[:-1]) + 1:
            first = int(np.searchsorted(times, times[i] - 4.0))
            plateau = float(opening[first:i].max())
            j = i
            while j > first and opening[j - 1] < plateau - grasp["plateau_drop_m"]:
                j -= 1
            if not closing or times[j] - closing[-1] > 1.0:
                closing.append(float(times[j]))
        opened = [float(times[i]) for i in np.flatnonzero(~shut[1:] & shut[:-1]) + 1]
        events[arm] = {"closing": closing, "opening": opened}
    return events


def finger_mask(arm: Arm, view: View, opening: float, grow: int) -> np.ndarray:
    """Where the fingers' collision meshes show in an arm's wrist view at a gripper opening,
    grown by ``grow`` pixels."""
    import cv2

    row = np.r_[np.zeros(len(arm.joints)), opening]
    triangles = arm.finger_triangles(row, frame=view.link).reshape(-1, 3)
    in_camera = (np.c_[triangles, np.ones(len(triangles))] @ np.linalg.inv(view.pose).T)[:, :3]
    in_camera = in_camera.reshape(-1, 3, 3)
    in_camera = in_camera[np.all(in_camera[:, :, 2] > 0.005, axis=1)]
    pixels = in_camera.reshape(-1, 3) @ view.kmat.T
    pixels = (pixels[:, :2] / pixels[:, 2:3]).reshape(-1, 3, 2)
    mask = np.zeros((view.size[1], view.size[0]), np.uint8)
    for triangle in np.round(pixels * 8).astype(np.int32):  # one at a time: fillPoly is even-odd
        cv2.fillConvexPoly(mask, triangle, 1, shift=3)
    if grow:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        mask = cv2.dilate(mask, kernel)
    return mask.astype(bool)


def front_fit(station: Station, item: WorldObject, image, frame: int) -> dict:
    """Stage 1 for one object: its pose on the table from the front camera's start frame."""
    import cv2

    view, z = station.views[station.front], station.table_z
    mask = item.cue.mask(image, view.key, "front", frame, value=False)
    blob = sil.largest(mask & station.table_mask(view.key)) if mask is not None else None
    if blob is None or blob.sum() < MIN_START_AREA:
        raise ValueError(f"object {item.name} is not visible on the table in the front start frame")
    observed = sil.extent(sil.outline(blob))
    rows, cols = np.nonzero(blob)
    top = sil.on_plane(view.kmat, view.pose, np.c_[cols, rows], z + sil.height(item.hull))
    yaw0 = float(np.radians(cv2.minAreaRect(top[:, :2].astype(np.float32))[-1]))
    centre = np.median(top[:, :2], axis=0)

    def residual(p: np.ndarray) -> np.ndarray:
        world = sil.place(item.hull, p[0], p[1], p[2], z, p[3] if item.fit_scale else 1.0)
        return sil.extent(sil.project(view.kmat, view.pose, world)[0]) - observed

    best = None
    for quarter in range(max(1, round(item.period / (np.pi / 2)))):  # one start per quarter turn
        start = np.array([centre[0], centre[1], yaw0 + quarter * np.pi / 2, 1.0])
        half = np.array([0.5, 0.5, min(item.period / 2, np.pi / 4), 0.6 if item.fit_scale else 0.0])
        solution = sil.fit_soft_l1(
            residual, start, start - half, start + half, [0.01, 0.01, 0.1, 0.1]
        )
        if best is None or solution[1] < best[1]:
            best = solution
    x, y, yaw, scale = (float(v) for v in best[0])
    size = np.ptp(item.hull, axis=0) * (scale if item.fit_scale else 1.0)
    return {
        "x": x,
        "y": y,
        "yaw_deg": float(np.degrees(yaw) % item.period_deg),
        "size_m": size.tolist(),
        "scale": scale if item.fit_scale else None,
        "silhouette_rmse_px": float(np.sqrt(np.mean(residual(best[0]) ** 2))),
        "pixels": int(blob.sum()),
    }


def footprints(station: Station, task: Task, image, frame: int) -> dict[str, np.ndarray]:
    """Each object's mask in the front start frame (largest component, holes filled)."""
    out = {}
    for name, item in task.objects.items():
        mask = item.cue.mask(image, station.front, "front", frame)
        out[name] = sil.largest(sil.filled(mask)) if mask is not None else None
    return out


def growth(station: Station, task: Task, frames: list, start: dict[str, np.ndarray]) -> dict:
    """Per object and front frame, how many pixels of its mask lie just outside its start
    footprint (None where the cue has no mask). A resting object can only lose pixels to
    occlusion; pixels gained there mean it has moved or tilted."""
    out = {}
    for name, item in task.objects.items():
        if start[name] is None:
            out[name] = None
            continue
        ring = sil.grown(start[name], GROW_RING) & ~sil.grown(start[name], GROW_MIN)
        counts = []
        for k, image in enumerate(frames):
            mask = item.cue.mask(image, station.front, "front", k)
            counts.append(None if mask is None else int((sil.filled(mask) & ring).sum()))
        out[name] = counts
    return out


def first_move(counts: list | None, times: np.ndarray) -> float | None:
    """The time of the first front frame from which the growth stays at ``GROW_PX`` or more for
    ``GROW_FRAMES`` frames in a row. Needs a mask for every frame."""
    if counts is None or any(c is None for c in counts):
        return None
    big = np.array(counts) >= GROW_PX
    for k in range(len(big) - GROW_FRAMES + 1):
        if big[k : k + GROW_FRAMES].all():
            return float(times[k])
    return None


def register(
    station: Station,
    task: Task,
    log: EpisodeLog,
    frames: dict[str, list],
    offsets: dict[str, float],
    out_dir: Path | None = None,
) -> dict:
    """The start poses of one episode. ``frames`` holds every camera's decoded frames, ``offsets``
    each wrist camera's time offset to the joint feedback (``camera_sync``). With ``out_dir``,
    writes one evidence image per camera used."""
    import cv2

    z, front = station.table_z, station.front
    wrist = {arm: station.wrist_view(arm) for arm in station.arms}
    times = log.frame_times
    t0 = min(float(times[view.key][0]) for view in wrist.values())
    start_index = log.start_frames()
    start_image = frames[front][start_index[front]]
    head = {
        n: front_fit(station, item, start_image, start_index[front])
        for n, item in task.objects.items()
    }
    foot = footprints(station, task, start_image, start_index[front])
    grown = growth(station, task, frames[front], foot)
    moves = {name: first_move(grown[name], times[front]) for name in task.objects}
    masks: dict = {}

    def colour(key: str, k: int, name: str):
        if (key, k, name) not in masks:
            role = "front" if key == front else "wrist"
            mask = task.objects[name].cue.mask(frames[key][k], key, role, k)
            masks[key, k, name] = None if mask is None else sil.filled(mask)
        return masks[key, k, name]

    # Time windows, from the gripper commands only.
    windows = gripper_events(log, task.grasp)
    events = []
    for arm, window in windows.items():
        key = wrist[arm].key
        for closing in window["closing"]:
            k = int(np.argmin(np.abs(times[key] - (closing - GRASP_LEAD))))
            best, area = None, 0
            for name in task.objects:  # which object: the largest mask in the lower two thirds
                mask = colour(key, k, name)
                blob = sil.largest(mask) if mask is not None else None
                if blob is None:
                    continue
                blob = blob.copy()
                blob[: blob.shape[0] // 3] = False
                if blob.sum() > area:
                    best, area = name, int(blob.sum())
            if best is None:
                raise ValueError(
                    f"cannot tell which object the {arm} gripper closes on at {closing - t0:.2f} s"
                )
            later = [o for o in window["opening"] if o > closing + 0.5]
            events.append({"arm": arm, "closing_s": closing, "object": best, "area_px": area})
            if later:
                events[-1]["opening_s"] = later[0]
    grasped_first: dict[str, dict] = {}
    for event in sorted(events, key=lambda e: e["closing_s"]):
        grasped_first.setdefault(event["object"], event)
    releases = sorted((e for e in events if "opening_s" in e), key=lambda e: e["opening_s"])
    support = None
    if releases:
        first = releases[0]
        stamps = log.feedback[first["arm"]][0]
        stamps = stamps[(stamps > first["closing_s"]) & (stamps <= first["opening_s"])]
        tool_z = station.arms[first["arm"]].tool(log.measured(first["arm"], stamps))[:, 2]
        above = np.flatnonzero(tool_z >= tool_z[-1] + DESCENT)
        descent = float(stamps[above[-1]]) if len(above) else float(first["closing_s"])
        cutoff = min(descent - SUPPORT_LEAD, first["opening_s"] - SUPPORT_RELEASE)
        support = {
            "arm": first["arm"],
            "release_s": first["opening_s"],
            "descent_s": descent,
            "cutoff_s": cutoff,
        }

    period = 1.0 / log.fps

    def exposure(arm: str, k: int):
        """Camera pose, gripper opening, camera speed and turn rate at a wrist frame's exposure."""
        view = wrist[arm]
        te = float(times[view.key][k]) + offsets.get(view.key, 0.0)
        rows = log.measured(arm, [te - period, te, te + period])
        poses = station.camera_poses(view.key, rows)
        speed = float(np.linalg.norm(poses[2, :3, 3] - poses[0, :3, 3]) / (2 * period))
        cosine = (np.trace(poses[0, :3, :3].T @ poses[2, :3, :3]) - 1) / 2
        turn = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))) / (2 * period))
        return te, poses[1], float(rows[1, -1]), speed, turn

    finger_cache: dict = {}

    def fingers(arm: str, opening: float) -> np.ndarray:
        key = (arm, round(opening * 2000))
        if key not in finger_cache:
            finger_cache[key] = finger_mask(
                station.arms[arm], wrist[arm], key[1] / 2000, FINGER_GROW
            )
        return finger_cache[key]

    def observe(arm: str, k: int, name: str, opening: float, pose, guess):
        """The object's visible silhouette in one wrist frame, and which directions to trust."""
        view, item = wrist[arm], task.objects[name]
        width, height = view.size
        pixels, depth = sil.project(view.kmat, pose, sil.place(item.hull, *guess, z))
        own = colour(view.key, k, name)
        if np.any(depth <= 0.02) or own is None:
            return None
        near = sil.grown(sil.polygon_mask(pixels, (height, width)), 100)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(own.astype(np.uint8))
        keep = [
            i
            for i in range(1, count)
            if stats[i, cv2.CC_STAT_AREA] >= 200 and near[labels == i].any()
        ]
        mask = np.isin(labels, keep)
        if mask.sum() < MIN_AREA:
            return None
        hidden = fingers(arm, opening).copy()
        for other in task.objects:
            other_mask = colour(view.key, k, other) if other != name else None
            if other_mask is not None:
                hidden |= sil.grown(other_mask, OTHER_GROW)
        clear = cv2.distanceTransform((~hidden).astype(np.uint8), cv2.DIST_L2, 5)
        points = sil.outline(mask)
        px, py = points[:, 0].astype(int), points[:, 1].astype(int)
        room = np.minimum(
            np.minimum(points[:, 0], width - 1 - points[:, 0]),
            np.minimum(points[:, 1], height - 1 - points[:, 1]),
        )
        room = np.minimum(room, clear[py, px])
        reach = points @ sil.DIRECTIONS.T
        extent = reach.max(axis=0)
        valid = np.array(
            [
                bool(np.any(room[reach[:, j] >= extent[j] - 0.5] >= EDGE_CLEAR))
                for j in range(len(extent))
            ]
        )
        angles = np.flatnonzero(valid) * (360.0 / len(extent))
        gap = (
            360.0 if len(angles) == 0 else float(np.max(np.diff(np.r_[angles, angles[0] + 360.0])))
        )
        extreme = points[np.argmax(reach, axis=0)]
        return {
            "area": int(mask.sum()),
            "extent": extent + 0.5,
            "valid": valid,
            "gap": gap,
            "hidden": hidden,
            "extreme": extreme,
        }

    def wrist_fit(arm: str, name: str, pose, observed: dict, guess):
        view, item = wrist[arm], task.objects[name]
        dirs, wanted = sil.DIRECTIONS[observed["valid"]], observed["extent"][observed["valid"]]

        def residual(p: np.ndarray) -> np.ndarray:
            world = sil.place(item.hull, p[0], p[1], p[2], z)
            return sil.extent(sil.project(view.kmat, pose, world)[0], dirs) - wanted

        best = None
        for turn in (0.0, item.period / 4, -item.period / 4, item.period / 2):
            start = np.array([guess[0], guess[1], guess[2] + turn])
            half = np.array([0.06, 0.06, item.period / 2])
            solution = sil.fit_soft_l1(
                residual, start, start - half, start + half, [0.01, 0.01, 0.1]
            )
            if best is None or solution[1] < best[1]:
                best = solution
        rmse = float(np.sqrt(np.mean(residual(best[0]) ** 2)))
        try:
            covariance = np.linalg.inv(best[2].T @ best[2]) * max(rmse, 0.5) ** 2
            sigma = np.sqrt(np.clip(np.diag(covariance), 0, None))
        except np.linalg.LinAlgError:
            sigma = np.full(3, np.inf)
        return best[0], rmse, sigma

    def front_residual(name: str, x: float, y: float, yaw: float) -> float:
        view = station.views[front]
        observed = sil.extent(sil.outline(foot[name]))
        pixels = sil.project(
            view.kmat, view.pose, sil.place(task.objects[name].hull, x, y, yaw, z)
        )[0]
        return float(np.sqrt(np.mean((sil.extent(pixels) - observed) ** 2)))

    record = {
        "spec": POSES_SPEC,
        "rules": __doc__,
        "parameters": PARAMETERS,
        "table_z_m": z,
        "time_offset_s": {wrist[arm].key: offsets.get(wrist[arm].key, 0.0) for arm in wrist},
        "start_frames": start_index,
        "events": events,
        "support_window": support,
        "objects": {},
    }
    last = float(max(times[view.key][-1] for view in wrist.values()))
    for name, item in task.objects.items():
        guess = (head[name]["x"], head[name]["y"], np.radians(head[name]["yaw_deg"]))
        if name in grasped_first:
            event = grasped_first[name]
            cutoff, arms, why = (
                event["closing_s"] - GRASP_LEAD,
                [event["arm"]],
                f"{event['arm']} gripper starts closing on it",
            )
        elif support:
            cutoff, arms = support["cutoff_s"], [support["arm"]]
            why = f"{support['arm']} gripper's final descent to the first release"
        else:
            cutoff, arms, why = last, list(wrist), "never acted on"
        moved_at = moves[name]
        if grown[name] is None or any(c is None for c in grown[name]):
            cutoff, why = (
                -np.inf,
                "no mask for every front frame: its first move cannot be ruled out",
            )
        elif moved_at is not None and moved_at - FIRST_MOVE_LEAD < cutoff:
            earlier = why
            cutoff = moved_at - FIRST_MOVE_LEAD
            why = f"{FIRST_MOVE_LEAD} s before its first move in the front camera ({moved_at - t0:.2f} s; earlier than: {earlier})"
        tally = {
            "before_cutoff": 0,
            "static": 0,
            "at_rest": 0,
            "visible": 0,
            "directions": 0,
            "fit": 0,
        }
        candidates = []
        for arm in arms:
            key = wrist[arm].key
            for k in range(min(len(frames[key]), len(times[key]))):
                te, pose, opening, speed, turn = exposure(arm, k)
                if te >= cutoff:
                    continue
                tally["before_cutoff"] += 1
                if speed >= MAX_SPEED or turn >= MAX_TURN:
                    continue
                tally["static"] += 1
                own = colour(key, k, name)
                candidates.append(
                    (0 if own is None else int(own.sum()), arm, k, te, pose, opening, speed, turn)
                )
        candidates.sort(key=lambda c: -c[0])
        estimates, rejected = [], []
        for _, arm, k, te, pose, opening, speed, turn in candidates[:MAX_TRIES]:
            more = grown[name][int(np.argmin(np.abs(times[front] - te)))]
            if more >= GROW_PX:
                rejected.append(
                    {
                        "t_s": te - t0,
                        "why": f"front camera: its mask grew {more} px beyond its start footprint",
                    }
                )
                continue
            tally["at_rest"] += 1
            observed = observe(arm, k, name, opening, pose, guess)
            if observed is None:
                rejected.append({"t_s": te - t0, "why": "not found, or under the minimum area"})
                continue
            tally["visible"] += 1
            directions = int(observed["valid"].sum())
            if directions < MIN_DIRS or observed["gap"] > MAX_GAP_DEG:
                rejected.append(
                    {
                        "t_s": te - t0,
                        "why": f"{directions} trustworthy directions, largest gap {observed['gap']:.0f} deg",
                    }
                )
                continue
            tally["directions"] += 1
            solution, rmse, sigma = wrist_fit(arm, name, pose, observed, guess)
            if rmse > MAX_RMSE or max(sigma[0], sigma[1]) > MAX_SIGMA:
                rejected.append(
                    {
                        "t_s": te - t0,
                        "why": f"fit rmse {rmse:.2f} px, sigma {1000 * sigma[0]:.1f}/{1000 * sigma[1]:.1f} mm",
                    }
                )
                continue
            tally["fit"] += 1
            estimates.append(
                {
                    "camera": wrist[arm].key,
                    "arm": arm,
                    "frame": int(k),
                    "t_s": te - t0,
                    "area_px": observed["area"],
                    "speed_mm_s": 1000 * speed,
                    "turn_deg_s": turn,
                    "directions": directions,
                    "largest_gap_deg": observed["gap"],
                    "front_growth_px": more,
                    "x": float(solution[0]),
                    "y": float(solution[1]),
                    "yaw_deg": float(np.degrees(solution[2]) % item.period_deg),
                    "rmse_px": rmse,
                    "sigma_mm": [1000 * float(sigma[0]), 1000 * float(sigma[1])],
                }
            )
            if len(estimates) >= MAX_FRAMES:
                break
        entry = {
            "front": head[name],
            "first_move_s": None if moved_at is None else moved_at - t0,
            "cutoff_s": cutoff - t0,
            "cutoff_reason": why,
            "cameras": [wrist[arm].key for arm in arms],
            "frame_tally": tally,
            "frames": estimates,
            "rejected": rejected[:20],
            "refined": False,
        }
        x, y, yaw_deg = head[name]["x"], head[name]["y"], head[name]["yaw_deg"]
        if len(estimates) >= MIN_FRAMES:
            xy = np.array([[e["x"], e["y"]] for e in estimates])
            middle = np.median(xy, axis=0)
            entry["spread_m"] = float(np.median(np.linalg.norm(xy - middle, axis=1)))
            if entry["spread_m"] <= MAX_SPREAD:
                fold = round(360.0 / item.period_deg)  # yaws repeat every period
                turned = np.exp(1j * np.radians([e["yaw_deg"] for e in estimates]) * fold)
                yaw_deg = float(np.degrees(np.angle(np.median(turned))) / fold % item.period_deg)
                x, y, entry["refined"] = float(middle[0]), float(middle[1]), True
            else:
                entry["why_not"] = f"frames disagree: spread {1000 * entry['spread_m']:.1f} mm"
        else:
            entry["why_not"] = f"only {len(estimates)} usable static untouched frames"
        entry["shift_mm"] = float(1000 * np.hypot(x - guess[0], y - guess[1]))
        entry["front_residual_px_before"] = front_residual(name, *guess)
        entry["front_residual_px_after"] = front_residual(name, x, y, np.radians(yaw_deg))
        entry["final"] = {"x": x, "y": y, "yaw_deg": yaw_deg, "z": z + sil.origin_height(item.hull)}
        record["objects"][name] = entry
    if out_dir is not None:
        _evidence(station, task, record, frames, wrist, exposure, observe, Path(out_dir))
    return record


def _evidence(station, task, record, frames, wrist, exposure, observe, out: Path) -> None:
    """Pictures for a person to check: the front start frame with every object's front estimate
    and final pose outlined (``FRONT_MARK``, ``FINAL_MARK``); per refined object the closest wrist
    frame used, with the trusted extreme points (``FINAL_MARK``), the dropped ones (grey) and
    the outline of what hides the object (``HIDDEN_MARK``)."""
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    z, view = station.table_z, station.views[station.front]
    image = frames[station.front][record["start_frames"][station.front]].copy()
    for name, entry in record["objects"].items():
        item = task.objects[name]
        for pose, colour in ((entry["front"], FRONT_MARK), (entry["final"], FINAL_MARK)):
            world = sil.place(item.hull, pose["x"], pose["y"], np.radians(pose["yaw_deg"]), z)
            pixels = sil.project(view.kmat, view.pose, world)[0]
            cv2.polylines(
                image, [cv2.convexHull(np.round(pixels).astype(np.int32))], True, colour, 1
            )
    cv2.imwrite(str(out / "start-front.jpg"), image)
    for name, entry in record["objects"].items():
        if not entry["frames"]:
            continue
        item, best = task.objects[name], max(entry["frames"], key=lambda e: e["area_px"])
        arm, k = best["arm"], best["frame"]
        _, pose, opening, _, _ = exposure(arm, k)
        guess = (entry["front"]["x"], entry["front"]["y"], np.radians(entry["front"]["yaw_deg"]))
        seen = observe(arm, k, name, opening, pose, guess)
        image = frames[wrist[arm].key][k].copy()
        contours = cv2.findContours(
            seen["hidden"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )[0]
        cv2.drawContours(image, contours, -1, HIDDEN_MARK, 1)
        for (px, py), ok in zip(seen["extreme"], seen["valid"], strict=True):
            cv2.circle(image, (int(px), int(py)), 3, FINAL_MARK if ok else (128, 128, 128), -1)
        for pose_of, colour in ((entry["front"], FRONT_MARK), (entry["final"], FINAL_MARK)):
            world = sil.place(
                item.hull, pose_of["x"], pose_of["y"], np.radians(pose_of["yaw_deg"]), z
            )
            pixels, depth = sil.project(wrist[arm].kmat, pose, world)
            if np.all(depth > 0):
                cv2.polylines(
                    image, [cv2.convexHull(np.round(pixels).astype(np.int32))], True, colour, 2
                )
        cv2.imwrite(str(out / f"wrist-{name}.jpg"), image)
