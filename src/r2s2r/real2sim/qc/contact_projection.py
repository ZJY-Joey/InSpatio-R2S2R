"""Compare the native product silhouette with a registered held-out foreground mask."""

import itertools
import json
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.station_rig import sha256_file
from r2s2r.real2sim.importers.surface_mesh import pinhole_camera


def check_view(query, path, lo, hi):
    import cv2

    view = json.loads(path.read_text(encoding="utf-8"))
    k, rot, trans = pinhole_camera(view)
    photo, mask_path = (path.parent / view[key] for key in ("photo", "mask"))
    image = cv2.imread(str(photo))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None or mask.shape != image.shape[:2] or not mask.any():
        raise ValueError("expected a registered photo and nonempty mask of the same size")
    corners = np.asarray(list(itertools.product(*zip(lo, hi, strict=True))))
    camera = corners @ rot.T + trans
    if np.any(camera[:, 2] <= 0):
        raise ValueError("the held-out camera must face the complete product")
    proj = camera @ k.T
    pixels = proj[:, :2] / proj[:, 2, None]
    h, w = mask.shape
    x0, y0 = np.clip(np.floor(pixels.min(0)) - 2, [0, 0], [w, h]).astype(int)
    x1, y1 = np.clip(np.ceil(pixels.max(0)) + 3, [0, 0], [w, h]).astype(int)
    prediction = np.zeros(mask.shape, np.uint8)
    eye = tuple((-rot.T @ trans).tolist())
    reach = float(np.linalg.norm(camera, axis=1).max() + 0.02)
    inv = np.linalg.inv(k)
    xs = np.arange(x0, x1)
    for y in range(y0, y1):
        dirs = np.column_stack((xs, np.full(len(xs), y), np.ones(len(xs)))) @ inv.T @ rot
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        for x, direction in zip(xs, dirs, strict=True):
            hit = query.raycast_closest(eye, tuple(direction.tolist()), reach)
            if hit["hit"]:
                prediction[y, x] = 255
    a, b = mask > 0, prediction > 0
    for binary, colour in [(a, (255, 255, 255)), (b, (35, 230, 60))]:
        contours = cv2.findContours(
            binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        cv2.drawContours(image, contours, -1, colour, 2, cv2.LINE_AA)
    overlay = Path("heldout-overlay.png")
    if not cv2.imwrite(str(overlay), image):
        raise OSError("could not save the held-out overlay")
    return {
        "iou": float(np.count_nonzero(a & b) / np.count_nonzero(a | b)),
        "false_positive_px": int(np.count_nonzero(b & ~a)),
        "false_negative_px": int(np.count_nonzero(a & ~b)),
        "photo_sha256": sha256_file(photo),
        "mask_sha256": sha256_file(mask_path),
        "registration_sha256": sha256_file(path),
        "overlay": overlay.name,
        "overlay_sha256": sha256_file(overlay),
    }
