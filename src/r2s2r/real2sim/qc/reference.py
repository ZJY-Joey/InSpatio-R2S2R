"""The real final state of an episode, from RGB: the audit's reference.

One frame of the fixed front camera, ``REFERENCE_LEAD`` before the end of the recording (the
rule is fixed, so the frame cannot be chosen per episode). Model ``single_stack``: the objects
still visible stand in one stack on the table. Their order comes from the image (a lower object
shows lower in the frame); then, top object first, each object's pose (x, y, yaw) at its level
maximizes the overlap (IoU) of its mask with its projected hull, less what the objects above it
hide. Positions are in the station frame, through the calibrated camera only: no gripper data.
"""

from __future__ import annotations

import numpy as np

from r2s2r.real2sim.assembly import silhouette as sil
from r2s2r.real2sim.assembly.station_layer import Station
from r2s2r.real2sim.assembly.world import Task

REFERENCE_SPEC = "r2s2r.world_final_state/v0"
REFERENCE_LEAD = 0.1  # seconds before the end of the recording
MIN_AREA = 150  # px of an object's mask for it to count as visible


def reference_frame(frame_count: int, fps: float) -> int:
    return frame_count - round(REFERENCE_LEAD * fps)


def final_state(station: Station, task: Task, image, frame: int) -> dict:
    """The stack in one front-camera frame: its order, and every visible object's pose."""
    if task.final_state != "single_stack":
        raise ValueError(
            f"final-state model {task.final_state!r} is not implemented (single_stack is)"
        )
    view = station.views[station.front]
    shape = image.shape[:2]
    present = {}
    for name, item in task.objects.items():
        mask = item.cue.mask(image, view.key, "front", frame)
        blob = sil.largest(sil.opened(mask)) if mask is not None else None
        if blob is not None and blob.sum() >= MIN_AREA:
            present[name] = blob
    order = sorted(present, key=lambda n: -np.argwhere(present[n])[:, 0].mean())
    support, level = {}, station.table_z
    for name in order:
        support[name] = level
        level += sil.height(task.objects[name].hull)
    above = np.zeros(shape, bool)
    result = {}
    for name in reversed(order):  # the top object first: nothing hides it
        item, mask, base = task.objects[name], present[name], support[name]
        row, column = np.argwhere(mask).mean(axis=0)
        guess = sil.on_plane(
            view.kmat, view.pose, [[column, row]], base + sil.height(item.hull) / 2
        )[0]
        hidden = above.copy()

        def projected(x, y, yaw, item=item, base=base):
            return sil.polygon_mask(
                sil.project(view.kmat, view.pose, sil.place(item.hull, x, y, yaw, base))[0], shape
            )

        def cost(p, mask=mask, hidden=hidden, projected=projected):
            seen = projected(p[0], p[1], p[2]) & ~hidden
            return 1.0 - (seen & mask).sum() / max((seen | mask).sum(), 1)

        best = None
        for yaw in np.radians(item.period_deg * np.array([0.0, 0.25, 0.5, 0.75])):
            simplex = [
                [guess[0], guess[1], yaw],
                [guess[0] + 0.01, guess[1], yaw],
                [guess[0], guess[1] + 0.01, yaw],
                [guess[0], guess[1], yaw + 0.3],
            ]
            found = sil.nelder_mead(cost, simplex)
            if best is None or found[1] < best[1]:
                best = found
        x, y, yaw = (float(v) for v in best[0])
        result[name] = {
            "xyz_m": [x, y, base + sil.origin_height(item.hull)],
            "yaw_deg": float(np.degrees(yaw) % item.period_deg),
            "iou": float(1 - best[1]),
            "silhouette_px": int(mask.sum()),
        }
        above |= projected(x, y, yaw)
    return {
        "spec": REFERENCE_SPEC,
        "model": task.final_state,
        "frame": frame,
        "order_bottom_to_top": order,
        "objects": result,
        "missing": [name for name in task.objects if name not in present],
    }
