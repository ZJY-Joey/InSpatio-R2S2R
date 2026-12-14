"""Silhouettes of objects standing on a horizontal support, seen by calibrated pinhole cameras.

An object is the hull points of its geometry in its own frame (z up); a pose is (x, y, yaw) on a
support at a given height. Pose fits compare support functions: the extent of a silhouette in 120
image directions, which stays usable when part of the outline is hidden. Also here: the masks that
find an object in an image, and the two small optimizers the fits use (NumPy only).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

DIRECTIONS = np.stack([np.cos(np.arange(120) * np.pi / 60), np.sin(np.arange(120) * np.pi / 60)], 1)


# Geometry ----------------------------------------------------------------------------------


def place(hull, x: float, y: float, yaw: float, support_z: float, scale: float = 1.0) -> np.ndarray:
    """World points of an object standing at (x, y, yaw) on a support at ``support_z``: its lowest
    hull point touches the support. ``scale`` grows the object about the middle of its base."""
    hull = np.asarray(hull, float)
    c, s = np.cos(yaw), np.sin(yaw)
    local = scale * (hull - [0.0, 0.0, hull[:, 2].min()])
    return local @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) + [x, y, support_z]


def origin_height(hull) -> float:
    """Height of the object's origin above the support it stands on."""
    return -float(np.asarray(hull, float)[:, 2].min())


def height(hull) -> float:
    return float(np.ptp(np.asarray(hull, float)[:, 2]))


def project(kmat, world_from_camera, points) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (N, 2) and depths (N,) of world points in an optical frame (x right, y down, z
    forward)."""
    p = (np.c_[points, np.ones(len(points))] @ np.linalg.inv(world_from_camera).T)[:, :3]
    return (p @ np.asarray(kmat, float).T)[:, :2] / p[:, 2:3], p[:, 2]


def on_plane(kmat, world_from_camera, pixels, z: float) -> np.ndarray:
    """World points (N, 3) where the rays through ``pixels`` meet the horizontal plane at ``z``."""
    pixels = np.atleast_2d(np.asarray(pixels, float))
    world_from_camera = np.asarray(world_from_camera, float)
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(kmat).T @ world_from_camera[:3, :3].T
    centre = world_from_camera[:3, 3]
    return centre + rays * ((z - centre[2]) / rays[:, 2])[:, None]


def extent(pixels, dirs=DIRECTIONS) -> np.ndarray:
    """Support function of a point set: how far it reaches in each direction."""
    return np.max(np.asarray(pixels, float) @ dirs.T, axis=0)


def polygon_mask(pixels, shape: tuple[int, int]) -> np.ndarray:
    """The filled convex hull of projected points as a boolean image."""
    import cv2

    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pixels).astype(np.int32)), 1)
    return mask.astype(bool)


def outline(mask) -> np.ndarray:
    """Every point (N, 2) on the outer contours of a mask."""
    import cv2

    found = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return np.concatenate([c[:, 0] for c in found]).astype(float)


# Masks -------------------------------------------------------------------------------------


class Cue:
    """How one object is found in an image.

    ``{"kind": "hsv", "hue": [[lo, hi], ...], "min_saturation": {"front": s, "wrist": s},
    "min_value": v}``: pixels whose OpenCV hue lies strictly inside one of the ranges (0..180; a
    range may start at -1 or end at 181), more saturated than the threshold of the camera's role.

    ``{"kind": "mask_files", "pattern": "masks/{camera}/{frame:06d}.png"}``: masks made elsewhere
    (any segmenter), one image per camera frame, non-zero where the object is. A frame without a
    file has no mask, and the steps that need one skip it.
    """

    def __init__(self, spec: dict, root: Path | None = None):
        if spec.get("kind") not in ("hsv", "mask_files"):
            raise ValueError(f"Unknown cue kind {spec.get('kind')!r}: use 'hsv' or 'mask_files'")
        self.spec, self.root = spec, root or Path()

    def mask(self, bgr, camera: str, role: str, frame: int, value: bool = True):
        """The object's pixels in one frame, or None when this cue has no mask for it. ``value``
        false leaves out the brightness test of the hsv cue."""
        import cv2

        if self.spec["kind"] == "mask_files":
            path = self.root / self.spec["pattern"].format(camera=camera, frame=frame)
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.is_file() else None
            return None if image is None else image > 0
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(int)
        hue = np.zeros(hsv.shape[:2], bool)
        for lo, hi in self.spec["hue"]:
            hue |= (hsv[:, :, 0] > lo) & (hsv[:, :, 0] < hi)
        mask = hue & (hsv[:, :, 1] > self.spec["min_saturation"][role])
        return mask & (hsv[:, :, 2] > self.spec.get("min_value", 60)) if value else mask


def filled(mask) -> np.ndarray:
    """Close small gaps and fill the holes that highlights leave, in every component."""
    import cv2

    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    out = np.zeros_like(closed)
    contours = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    cv2.drawContours(out, contours, -1, 1, -1)
    return out.astype(bool)


def opened(mask) -> np.ndarray:
    """Drop specks and thin bridges (3x3 opening)."""
    import cv2

    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def largest(mask) -> np.ndarray:
    """The largest connected component of a mask (all false if the mask is empty)."""
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 2:
        return np.zeros(mask.shape, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def grown(mask, pixels: int) -> np.ndarray:
    """A mask dilated by ``pixels`` in every direction (square neighbourhood)."""
    import cv2

    size = 2 * pixels + 1
    return cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)


# Optimizers --------------------------------------------------------------------------------


def fit_soft_l1(
    residual: Callable[[np.ndarray], np.ndarray],
    start,
    lower,
    upper,
    scale,
    max_iterations: int = 200,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Least squares with the soft-L1 loss ``2 (sqrt(1 + r^2) - 1)`` inside a box.

    Levenberg-Marquardt on the loss's Gauss-Newton model: the residuals' Jacobian by central
    differences, scaled by the loss the way SciPy's ``least_squares`` scales it. ``scale`` is the
    size of a typical change of each parameter. Returns the solution, its cost (half the summed
    loss) and the scaled Jacobian there, whose ``J^T J`` approximates the cost's Hessian.
    """
    lower, upper, scale = (np.asarray(v, float) for v in (lower, upper, scale))
    x = np.clip(np.asarray(start, float), lower, upper)

    def cost_of(r: np.ndarray) -> float:
        return float(np.sum(np.sqrt(1.0 + r * r) - 1.0))

    def scaled_jacobian(x: np.ndarray, r: np.ndarray) -> np.ndarray:
        jac = np.empty((len(r), len(x)))
        for j, h in enumerate(1e-6 * scale):
            d = np.zeros(len(x))
            d[j] = h
            jac[:, j] = (residual(x + d) - residual(x - d)) / (2.0 * h)
        return jac * ((1.0 + r * r) ** -0.75)[:, None]

    r = residual(x)
    cost, damping = cost_of(r), 1e-3
    for _ in range(max_iterations):
        jac = scaled_jacobian(x, r) * scale
        normal, gradient = jac.T @ jac, jac.T @ (r * (1.0 + r * r) ** 0.25)
        candidate = None
        while damping < 1e12:
            damped = normal + damping * np.diag(np.diag(normal) + 1e-12)
            step = np.linalg.lstsq(damped, -gradient, rcond=None)[0] * scale
            trial = np.clip(x + step, lower, upper)
            trial_r = residual(trial)
            trial_cost = cost_of(trial_r)
            if trial_cost < cost:
                candidate = (trial, trial_r, trial_cost)
                break
            damping *= 4.0
        if candidate is None:
            break
        gain, moved = cost - candidate[2], float(np.max(np.abs(candidate[0] - x) / scale))
        x, r, cost = candidate
        damping = max(damping / 3.0, 1e-12)
        if gain <= 1e-15 * max(cost, 1e-12) or moved < 1e-11:
            break
    return x, cost, scaled_jacobian(x, r)


def nelder_mead(
    cost: Callable[[np.ndarray], float], simplex, xatol: float = 1e-4, fatol: float = 1e-4
) -> tuple[np.ndarray, float]:
    """The Nelder-Mead simplex search from a given initial simplex ((N + 1, N) points).

    The classic coefficients (reflection 1, expansion 2, contraction and shrink 0.5), the same
    order of operations and the same stopping rule as SciPy's ``minimize(method="Nelder-Mead")``,
    so a cost that is not smooth (an overlap of two pixel masks) gives the same answer.
    """
    sim = np.array(simplex, float)
    n = sim.shape[1]
    values = np.array([cost(p) for p in sim])
    evaluations = n + 1
    order = np.argsort(values)
    sim, values = sim[order], values[order]
    iterations = 1
    while evaluations < 200 * n and iterations < 200 * n:
        if (
            np.max(np.abs(sim[1:] - sim[0])) <= xatol
            and np.max(np.abs(values[0] - values[1:])) <= fatol
        ):
            break
        centre = sim[:-1].sum(axis=0) / n
        reflected = 2.0 * centre - sim[-1]
        f_reflected = cost(reflected)
        evaluations += 1
        shrink = False
        if f_reflected < values[0]:
            expanded = 3.0 * centre - 2.0 * sim[-1]
            f_expanded = cost(expanded)
            evaluations += 1
            if f_expanded < f_reflected:
                sim[-1], values[-1] = expanded, f_expanded
            else:
                sim[-1], values[-1] = reflected, f_reflected
        elif f_reflected < values[-2]:
            sim[-1], values[-1] = reflected, f_reflected
        elif f_reflected < values[-1]:
            contracted = 1.5 * centre - 0.5 * sim[-1]
            f_contracted = cost(contracted)
            evaluations += 1
            if f_contracted <= f_reflected:
                sim[-1], values[-1] = contracted, f_contracted
            else:
                shrink = True
        else:
            contracted = 0.5 * centre + 0.5 * sim[-1]
            f_contracted = cost(contracted)
            evaluations += 1
            if f_contracted < values[-1]:
                sim[-1], values[-1] = contracted, f_contracted
            else:
                shrink = True
        if shrink:
            for j in range(1, n + 1):
                sim[j] = sim[0] + 0.5 * (sim[j] - sim[0])
                values[j] = cost(sim[j])
            evaluations += n
        iterations += 1
        order = np.argsort(values)
        sim, values = sim[order], values[order]
    return sim[0], float(values[0])
