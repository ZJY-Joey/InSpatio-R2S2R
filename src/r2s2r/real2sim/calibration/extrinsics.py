"""Station extrinsics from ChArUco corner observations (numpy only).

World frame: the table frame of the calibration board. Its origin is the board's origin corner,
x runs along the board's x axis and z points up out of the table. OpenCV's board frame (z into
the table when seen from above) is this frame turned half a turn about x (``T_BOARD_WORLD``).

Several boards: all lie flat on the same table, so every further board has a position and a
heading in the world's plane z = 0. The world is the table frame of the first board the front
camera sees. The static front camera, the most exact of the three, places the boards
(``solve_layout``); the arms are then fitted to that fixed layout, each on its own, so their
errors cannot move the boards. A board can be kept out of the arms' fits (``without``) to test
how well they predict it.

Rigid model. A board corner ``p`` (world) is seen
- by the front camera at ``pi(K, inv(T_world_front) p)``;
- by the wrist camera of an arm at measured joint angles ``q`` at
  ``pi(K, inv(T_world_base FK(q) T_wrist_camera) p)``,
where FK is the vendor robot description, unchanged, up to the wrist link that carries the camera
(PiPER: ``link6``; the arm's joints and their number come from the description); camera frames
are optical frames (x right, y down, z forward) and ``pi`` is the pinhole projection with the
factory ``K`` (the factory distortion coefficients must be zero, which makes the pinhole
projection exact).

The front camera and each arm are solved separately: a closed-form start
(planar pose from a homography; base and hand-eye from ``A_i = Z B_i X``), then
Levenberg-Marquardt over the fit views with a Huber loss on each corner's pixel error. Only
``skeleton`` and ``fit`` captures are ever fitted. The rigid model is the default. The offset
variant, a diagnostic, also estimates static offsets of some of the joints J2..J(n-1) (offsets of
the first and last joint cannot be told apart from the base pose and the hand-eye), chosen per
arm by cross-validation on the fit captures; they compensate the images only and are never meant
to be written back to the robot description or to the arm's joint zeros.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from r2s2r.real2sim.calibration.charuco import Board, normalise

CALIBRATION_SPEC = "r2s2r.piper_station_calibration/v0"
ROLES = ("front", "left", "right")
ARMS = ("left", "right")
FIT_KINDS = ("skeleton", "fit")
T_BOARD_WORLD = np.diag([1.0, -1.0, -1.0, 1.0])  # its own inverse
CAMERA_BODY = "camera_link"  # D435 body: x forward, y left, z up
SELECTION_TOLERANCE = 0.02  # a smaller candidate within 2 % of the best CV error is preferred
USE = {
    "default": "Default calibration of the station: rigid model, vendor description and factory "
    "intrinsics unchanged.",
    "diagnostic": "Diagnostic only: static joint offsets that compensate the wrist images. Use "
    "them, if at all, as an external visual correction next to this file; never write them back "
    "to the robot description (URDF) or to the arm's joint zeros.",
}
# Optical axes (x right, y down, z forward) in the camera body frame (x forward, y left, z up).
OPTICAL_IN_BODY = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
JACOBIAN_STEP = 1e-6


def offset_joints(dof: int) -> tuple[int, ...]:
    """Zero-based joints whose static offsets are separable: all but the first and the last."""
    return tuple(range(1, dof - 1))


def offset_candidates(dof: int) -> tuple[tuple[int, ...], ...]:
    """Nested offset models: rigid, J2, J2-J3, J2..J(n-1) (PiPER: rigid, J2, J2-J3, J2-J5)."""
    separable = offset_joints(dof)
    out: list[tuple[int, ...]] = []
    for joints in ((), separable[:1], separable[:2], separable):
        if joints not in out:
            out.append(joints)
    return tuple(out)


# Rigid transforms --------------------------------------------------------------------------


def skew(w) -> np.ndarray:
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def rodrigues(w) -> np.ndarray:
    w = np.asarray(w, float)
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3) + skew(w)
    k = skew(w / theta)
    return np.eye(3) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


def angle_deg(rot) -> float:
    """Rotation angle of a rotation matrix, in degrees."""
    s = np.linalg.norm([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    return math.degrees(math.atan2(s / 2.0, (np.trace(rot) - 1.0) / 2.0))


def nearest_rotation(mat) -> np.ndarray:
    u, _, vt = np.linalg.svd(mat)
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


def make_pose(rot, t) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rot, t
    return pose


def inverse(pose) -> np.ndarray:
    pose = np.asarray(pose, float)
    rot_t = np.swapaxes(pose[..., :3, :3], -1, -2)
    out = np.broadcast_to(np.eye(4), pose.shape).copy()
    out[..., :3, :3] = rot_t
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", rot_t, pose[..., :3, 3])
    return out


def look_at(eye, target) -> np.ndarray:
    """Pose (4x4) of an optical frame (x right, y down, z forward) at ``eye`` looking at
    ``target``, its x axis level (frame z up)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return make_pose(np.column_stack([x, np.cross(z, x), z]), eye)


def perturb(pose, d) -> np.ndarray:
    """``pose`` moved by ``d`` = (rotation vector, translation), expressed in its own frame."""
    return pose @ make_pose(rodrigues(d[:3]), d[3:6])


def quaternion_xyzw(rot) -> np.ndarray:
    m, tr = rot, float(np.trace(rot))
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q) / np.linalg.norm(q)
    return -q if q[3] < 0 else q


def pose_record(pose) -> dict:
    return {
        "matrix": [[round(float(x), 9) for x in row] for row in pose],
        "xyz_m": [round(float(x), 6) for x in pose[:3, 3]],
        "quat_xyzw": [round(float(x), 9) for x in quaternion_xyzw(pose[:3, :3])],
    }


# Projection and closed-form starts ---------------------------------------------------------


def project(kmat, cam_from_world, points) -> np.ndarray:
    """Pixels (N, 2) of world points (N, 3) seen from one pose (4, 4) or one pose per point."""
    pc = np.einsum("...ij,...j->...i", cam_from_world[..., :3, :3], points)
    pc = pc + cam_from_world[..., :3, 3]
    uvw = pc @ np.asarray(kmat, float).T
    return uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-9)


def plane_pose(kmat, points, pixels) -> np.ndarray:
    """Camera-from-world pose of points on the plane z = 0, from a homography of their pixels."""
    points, pixels = np.asarray(points, float), np.asarray(pixels, float)
    if len(points) < 4 or np.max(np.abs(points[:, 2])) > 1e-9:
        raise ValueError("A planar pose needs four or more points on the plane z = 0")
    xy = points[:, :2]
    centre = xy.mean(axis=0)
    scale = math.sqrt(2.0) / max(float(np.mean(np.linalg.norm(xy - centre, axis=1))), 1e-12)
    conditioner = np.array(
        [[scale, 0.0, -scale * centre[0]], [0.0, scale, -scale * centre[1]], [0.0, 0.0, 1.0]]
    )
    a = (xy - centre) * scale
    rays = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(kmat).T
    x, y = rays[:, 0] / rays[:, 2], rays[:, 1] / rays[:, 2]
    o, i = np.zeros(len(a)), np.ones(len(a))
    system = np.vstack(
        [
            np.column_stack([a[:, 0], a[:, 1], i, o, o, o, -x * a[:, 0], -x * a[:, 1], -x]),
            np.column_stack([o, o, o, a[:, 0], a[:, 1], i, -y * a[:, 0], -y * a[:, 1], -y]),
        ]
    )
    hom = np.linalg.svd(system)[2][-1].reshape(3, 3) @ conditioner
    lam = 2.0 / (np.linalg.norm(hom[:, 0]) + np.linalg.norm(hom[:, 1]))
    if np.mean(np.column_stack([xy, np.ones(len(xy))]) @ hom[2]) * lam < 0:
        lam = -lam  # the points lie in front of the camera
    r1, r2, t = lam * hom[:, 0], lam * hom[:, 1], lam * hom[:, 2]
    return make_pose(nearest_rotation(np.column_stack([r1, r2, np.cross(r1, r2)])), t)


def robot_world_hand_eye(world_cams, base_wrists) -> tuple[np.ndarray, np.ndarray]:
    """``Z`` and ``X`` with ``A_i = Z B_i X`` (all 4x4), in closed form.

    ``A_i`` (``world_cams``) is a camera pose in the world, ``B_i`` (``base_wrists``) the wrist
    link pose in the arm base frame. Rotations from the null space of the stacked
    ``R_Ai R_X^T = R_Z R_Bi`` (Kronecker form, row-major vec), then both translations by linear
    least squares.
    """
    pairs = list(zip(world_cams, base_wrists, strict=True))
    rows = [
        np.hstack([np.kron(a[:3, :3], np.eye(3)), -np.kron(np.eye(3), b[:3, :3].T)])
        for a, b in pairs
    ]
    v = np.linalg.svd(np.vstack(rows))[2][-1]
    rot_xt, rot_z = v[:9].reshape(3, 3), v[9:].reshape(3, 3)
    scale = np.cbrt(np.linalg.det(rot_xt))
    rot_x, rot_z = nearest_rotation(rot_xt / scale).T, nearest_rotation(rot_z / scale)
    lhs = np.vstack([np.hstack([rot_z @ b[:3, :3], np.eye(3)]) for _, b in pairs])
    rhs = np.concatenate([a[:3, 3] - rot_z @ b[:3, 3] for a, b in pairs])
    t = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return make_pose(rot_z, t[3:]), make_pose(rot_x, t[:3])


# Robust least squares ----------------------------------------------------------------------


def huber_cost(errors, delta: float) -> float:
    e = np.asarray(errors)
    return float(np.sum(np.where(e <= delta, e**2, 2.0 * delta * e - delta**2)))


def least_squares(
    state,
    size: int,
    step: Callable,
    residual: Callable,
    delta: float,
    max_iterations: int = 100,
) -> tuple[object, dict]:
    """Levenberg-Marquardt on ``residual(state)`` (N, 2) pixel errors with a Huber loss per
    corner (iteratively reweighted); ``step(state, d)`` applies a parameter update ``d``."""
    r = residual(state)
    cost = huber_cost(np.linalg.norm(r, axis=1), delta)
    lam, converged, iteration = 1e-3, False, 0
    for iteration in range(1, max_iterations + 1):
        jac = np.empty((r.size, size))
        for j in range(size):
            d = np.zeros(size)
            d[j] = JACOBIAN_STEP
            jac[:, j] = (residual(step(state, d)) - residual(step(state, -d))).ravel()
        jac /= 2.0 * JACOBIAN_STEP
        e = np.linalg.norm(r, axis=1)
        w = np.repeat(np.sqrt(np.where(e <= delta, 1.0, delta / np.maximum(e, 1e-12))), 2)
        jac_w = jac * w[:, None]
        normal, gradient = jac_w.T @ jac_w, jac_w.T @ (r.ravel() * w)
        while True:
            damped = normal + lam * np.diag(np.diag(normal) + 1e-12)
            dx = np.linalg.lstsq(damped, -gradient, rcond=None)[0]
            candidate = step(state, dx)
            rc = residual(candidate)
            cc = huber_cost(np.linalg.norm(rc, axis=1), delta)
            if np.isfinite(cc) and cc <= cost:
                break
            lam *= 4.0
            if lam > 1e10:
                return state, {"iterations": iteration, "converged": True, "cost": cost}
        gain = cost - cc
        state, r, cost = candidate, rc, cc
        lam = max(lam / 3.0, 1e-12)
        if gain <= 1e-10 * max(cost, 1e-12):
            converged = True
            break
    return state, {"iterations": iteration, "converged": converged, "cost": cost}


# Observations ------------------------------------------------------------------------------


def world_corners(board_record: dict) -> np.ndarray:
    """A board's corners (N, 3) in its own table frame (z up), by corner id; for the board that
    defines the world this is the world frame."""
    return Board.from_record(board_record).corners() @ T_BOARD_WORLD[:3, :3].T


@dataclass(frozen=True)
class CameraViews:
    """The views of one camera (one per capture) and their corners."""

    camera: str
    labels: tuple[str, ...]  # "<recording>/<capture label>"
    kinds: tuple[str, ...]
    images: tuple[str, ...]  # first frame, "<recording>/<path in the recording>"
    q: np.ndarray  # (V, DOF) measured joint angles of the arm that moved
    view: np.ndarray  # (N,) view of each corner
    ids: np.ndarray  # (N,)
    points: np.ndarray  # (N, 3) in the table frame of the corner's own board
    pixels: np.ndarray  # (N, 2)
    board: np.ndarray  # (N,) index of the corner's board in the board names used

    def __len__(self) -> int:
        return len(self.labels)

    def world(self, layout=None) -> np.ndarray:
        """Corner positions (N, 3) in the world for the boards' poses ``layout`` (K, 4, 4,
        world from each board's table frame); with one board they are ``points`` themselves."""
        if layout is None or len(layout) == 1:
            return self.points
        pose = np.asarray(layout)[self.board]
        return np.einsum("nij,nj->ni", pose[:, :3, :3], self.points) + pose[:, :3, 3]

    def subset(self, keep) -> CameraViews:
        keep = np.asarray(keep, bool)
        renumber, corner = np.cumsum(keep) - 1, keep[self.view]
        pick = [i for i, k in enumerate(keep) if k]
        return CameraViews(
            self.camera,
            tuple(self.labels[i] for i in pick),
            tuple(self.kinds[i] for i in pick),
            tuple(self.images[i] for i in pick),
            self.q[keep],
            renumber[self.view[corner]],
            self.ids[corner],
            self.points[corner],
            self.pixels[corner],
            self.board[corner],
        )


def board_names(observations: dict) -> tuple[str, ...]:
    """The boards the front camera saw in a fitted capture, in the board set's order: these can
    be placed. The first one is the world frame."""
    observations = normalise(observations)
    seen = {
        name
        for v in observations["views"]
        if v["camera"] == "front" and v["kind"] in FIT_KINDS
        for name in v["corners"]
    }
    return tuple(name for name in observations["boards"] if name in seen)


def camera_views(observations: dict, camera: str, kinds, names=None, use=None) -> CameraViews:
    """The views of ``camera`` in captures of ``kinds`` with the corners of the boards ``use``
    (default: all of ``names``); ``names`` (default: ``board_names``) fixes the board indices.
    Views left without a corner are dropped."""
    observations = normalise(observations)
    names = board_names(observations) if names is None else tuple(names)
    use = set(names) if use is None else set(use) & set(names)
    local = {name: world_corners(observations["boards"][name]) for name in names}
    rows = []
    for v in observations["views"]:
        if v["camera"] == camera and v["kind"] in kinds:
            boards = [name for name in names if name in use and name in v["corners"]]
            if boards:
                rows.append((v, boards))
    if not rows:
        empty = np.zeros(0, int)
        nothing = (np.zeros((0, 3)), np.zeros((0, 2)), empty)
        return CameraViews(camera, (), (), (), np.zeros((0, 0)), empty, empty, *nothing)
    parts = [(i, name, v["corners"][name]) for i, (v, boards) in enumerate(rows) for name in boards]
    ids = [np.asarray(c["ids"], int) for _, _, c in parts]
    return CameraViews(
        camera,
        tuple(f"{v['session']}/{v['label']}" for v, _ in rows),
        tuple(v["kind"] for v, _ in rows),
        tuple(f"{v['session']}/{v['image']}" for v, _ in rows),
        np.array([v["q_rad"] for v, _ in rows], float).reshape(len(rows), -1),
        np.concatenate([np.full(len(k), i) for (i, _, _), k in zip(parts, ids, strict=True)]),
        np.concatenate(ids),
        np.concatenate([local[name][k] for (_, name, _), k in zip(parts, ids, strict=True)]),
        np.concatenate([np.asarray(c["pixels"], float).reshape(-1, 2) for _, _, c in parts]),
        np.concatenate(
            [np.full(len(k), names.index(name)) for (_, name, _), k in zip(parts, ids, strict=True)]
        ),
    )


def intrinsics(observations: dict) -> dict[str, np.ndarray]:
    """Factory K of each camera; refuses distortion the pinhole model would ignore."""
    observations = normalise(observations)
    out = {}
    for role in ROLES:
        cam = observations["cameras"][role]
        if any(float(x) != 0.0 for x in cam["D"]):
            raise ValueError(f"{role}: non-zero distortion {cam['D']} is not modelled")
        out[role] = np.array(cam["K"], float)
    return out


# Solving -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmPose:
    T_world_base: np.ndarray
    T_wrist_camera: np.ndarray  # optical frame in the wrist link (PiPER: link6)
    offsets: np.ndarray  # (DOF,) rad, added to the measured joint angles

    def cameras(self, chain, q) -> np.ndarray:
        """World-from-camera poses (V, 4, 4) at measured joint angles ``q`` (V, DOF)."""
        fk = chain.frames(np.asarray(q, float) + self.offsets, (chain.wrist,))[chain.wrist]
        return self.T_world_base @ fk @ self.T_wrist_camera


def _spread(points) -> bool:
    if len(points) < 4:
        return False
    s = np.linalg.svd(points[:, :2] - points[:, :2].mean(axis=0), compute_uv=False)
    return bool(s[-1] > 0.1 * s[0])


def view_pose(kmat, points, pixels, delta: float) -> np.ndarray:
    """Camera-from-world pose of one view: homography start, then robust refinement."""
    pose, _ = least_squares(
        plane_pose(kmat, points, pixels),
        6,
        perturb,
        lambda p: project(kmat, p, points) - pixels,
        delta,
        max_iterations=30,
    )
    return pose


def solve_front(views: CameraViews, kmat, delta: float) -> tuple[np.ndarray, dict]:
    """World-from-camera pose of the static front camera from all its views."""
    if not len(views):
        raise ValueError("No front camera views to fit")
    best = int(np.argmax(np.bincount(views.view, minlength=len(views))))
    m = views.view == best
    start = view_pose(kmat, views.points[m], views.pixels[m], delta)
    pose, info = least_squares(
        start, 6, perturb, lambda p: project(kmat, p, views.points) - views.pixels, delta
    )
    return inverse(pose), info


def flat(pose) -> np.ndarray:
    """``pose`` laid into the plane z = 0: its position in the plane and its heading about z."""
    heading = math.atan2(pose[1, 0], pose[0, 0])
    return make_pose(rodrigues([0.0, 0.0, heading]), [pose[0, 3], pose[1, 3], 0.0])


def solve_layout(
    views: CameraViews, kmat, delta: float, boards: int
) -> tuple[np.ndarray, np.ndarray, dict]:
    """World-from-camera pose of the static front camera and where every board lies on the
    table, from the front views: ``layout`` (K, 4, 4) holds the world-from-board poses of the
    boards' table frames, the first one the identity. The boards lie flat on one table, so each
    further board has two coordinates and a heading in the plane z = 0."""
    if boards == 1:
        pose, info = solve_front(views, kmat, delta)
        return pose, np.eye(4)[None], info
    if not len(views):
        raise ValueError("No front camera views to fit")

    def best(b: int) -> np.ndarray:
        """The corners of board ``b`` in the view that shows most of them."""
        counts = np.bincount(views.view[views.board == b], minlength=len(views))
        return (views.board == b) & (views.view == int(np.argmax(counts)))

    m = best(0)
    cam_from_world = view_pose(kmat, views.points[m], views.pixels[m], delta)
    layout = [np.eye(4)]
    for b in range(1, boards):
        m = best(b)
        cam_from_board = view_pose(kmat, views.points[m], views.pixels[m], delta)
        layout.append(flat(inverse(cam_from_world) @ cam_from_board))

    def step(s, d):
        placed = s[1].copy()
        for b in range(1, boards):
            dx, dy, turn = d[3 + 3 * b : 6 + 3 * b]
            placed[b] = placed[b] @ make_pose(rodrigues([0.0, 0.0, turn]), [dx, dy, 0.0])
        return perturb(s[0], d[:6]), placed

    def residual(s):
        return project(kmat, s[0], views.world(s[1])) - views.pixels

    start = (cam_from_world, np.array(layout))
    (cam_from_world, placed), info = least_squares(
        start, 6 + 3 * (boards - 1), step, residual, delta
    )
    return inverse(cam_from_world), placed, info


def solve_arm(
    views: CameraViews, kmat, chain, delta: float, offsets: tuple[int, ...] = (), layout=None
) -> tuple[ArmPose, dict]:
    """Base pose, hand-eye (and static offsets of the zero-based ``offsets`` joints) of one arm
    from its wrist camera views of boards lying as ``layout`` says (one board: the world)."""
    joints = list(offsets)
    if not set(joints) <= set(offset_joints(chain.dof)):
        raise ValueError(f"Only offsets of J2..J{chain.dof - 1} are separable, not {offsets}")
    if not len(views):
        raise ValueError(f"{views.camera}: no views, need three or more")
    if views.q.shape[1] != chain.dof:
        raise ValueError(
            f"{views.camera}: {views.q.shape[1]} joint angles per capture; the description's "
            f"chain to the wrist camera has {chain.dof} joints"
        )
    fk = chain.frames(views.q, (chain.wrist,))[chain.wrist]
    points = views.world(layout)
    world_cams, base_wrists = [], []
    for v in range(len(views)):
        m = views.view == v
        if _spread(points[m]):
            world_cams.append(inverse(view_pose(kmat, points[m], views.pixels[m], delta)))
            base_wrists.append(fk[v])
    if len(world_cams) < 3:
        raise ValueError(f"{views.camera}: {len(world_cams)} usable views, need three or more")
    world_base, wrist_cam = robot_world_hand_eye(world_cams, base_wrists)

    def step(s: ArmPose, d) -> ArmPose:
        o = s.offsets.copy()
        o[joints] += d[12:]
        return ArmPose(perturb(s.T_world_base, d[:6]), perturb(s.T_wrist_camera, d[6:12]), o)

    def residual(s: ArmPose) -> np.ndarray:
        cam_from_world = inverse(s.cameras(chain, views.q))
        return project(kmat, cam_from_world[views.view], points) - views.pixels

    start = ArmPose(world_base, wrist_cam, np.zeros(chain.dof))
    return least_squares(start, 12 + len(joints), step, residual, delta)


@dataclass(frozen=True)
class Calibration:
    T_world_front: np.ndarray
    arms: dict[str, ArmPose]
    fit: dict  # per camera: iterations, converged, cost, views, corners
    offsets: dict[str, tuple[int, ...]]  # zero-based joints with a fitted offset, per arm
    huber_px: float
    wrist: str = "link6"  # the description's link that carries the wrist cameras
    boards: tuple[str, ...] = ("A",)  # the boards placed; the first one is the world frame
    layout: np.ndarray = field(default_factory=lambda: np.eye(4)[None])  # world from each board

    def views(self, observations: dict, camera: str, kinds, use=None) -> CameraViews:
        """``camera_views`` with this calibration's boards, so that ``layout`` applies."""
        return camera_views(observations, camera, kinds, self.boards, use)

    def camera_poses(self, camera: str, views: CameraViews, chain) -> np.ndarray:
        if camera == "front":
            return np.broadcast_to(self.T_world_front, (len(views), 4, 4))
        return self.arms[camera].cameras(chain, views.q)

    def residuals(self, camera: str, views: CameraViews, kmat, chain) -> np.ndarray:
        """Reprojected minus measured pixels (N, 2) of every corner of ``views``."""
        if not len(views):
            return np.zeros((0, 2))
        cam_from_world = inverse(self.camera_poses(camera, views, chain))
        return project(kmat, cam_from_world[views.view], views.world(self.layout)) - views.pixels


def calibrate(
    observations: dict,
    chain,
    huber_px: float = 3.0,
    offsets: dict | None = None,
    without: str | None = None,
) -> Calibration:
    """Fit the station on the ``skeleton`` and ``fit`` captures only; ``offsets`` names the
    zero-based joints of each arm with a static offset (none: the rigid model). The front camera
    places every board; the arms are fitted to the boards other than ``without``."""
    observations = normalise(observations)
    offsets = {arm: tuple((offsets or {}).get(arm, ())) for arm in ARMS}
    kmats = intrinsics(observations)
    names = board_names(observations)
    fit: dict = {}
    front = camera_views(observations, "front", FIT_KINDS, names)
    world_front, layout, fit["front"] = solve_layout(front, kmats["front"], huber_px, len(names))
    fit["front"].update(views=len(front), corners=len(front.ids))
    use = [name for name in names if name != without]
    arms = {}
    for arm in ARMS:
        views = camera_views(observations, arm, FIT_KINDS, names, use)
        arms[arm], fit[arm] = solve_arm(views, kmats[arm], chain, huber_px, offsets[arm], layout)
        fit[arm].update(views=len(views), corners=len(views.ids))
    return Calibration(world_front, arms, fit, offsets, huber_px, chain.wrist, names, layout)


def folds_of(labels, folds: int) -> np.ndarray:
    """Fold of each view: views in label order dealt round-robin (deterministic)."""
    out = np.empty(len(labels), int)
    out[np.argsort(labels, kind="stable")] = np.arange(len(labels)) % folds
    return out


def joints_name(joints) -> str:
    return "rigid" if not joints else "offsets " + ",".join(f"J{j + 1}" for j in joints)


def cross_validate(
    observations: dict,
    chain,
    huber_px: float = 3.0,
    folds: int = 5,
    candidates=None,
) -> dict:
    """K-fold errors of each offset candidate (default: ``offset_candidates``) on the fit
    captures of each arm only."""
    observations = normalise(observations)
    candidates = offset_candidates(chain.dof) if candidates is None else candidates
    kmats = intrinsics(observations)
    names = board_names(observations)
    front = camera_views(observations, "front", FIT_KINDS, names)
    layout = solve_layout(front, kmats["front"], huber_px, len(names))[1]
    out: dict = {"folds": folds, "arms": {}}
    for arm in ARMS:
        views = camera_views(observations, arm, FIT_KINDS, names)
        fold = folds_of(views.labels, folds)
        result = {}
        for joints in candidates:
            errors = []
            for k in range(folds):
                train, test = views.subset(fold != k), views.subset(fold == k)
                pose, _ = solve_arm(train, kmats[arm], chain, huber_px, joints, layout)
                cam_from_world = inverse(pose.cameras(chain, test.q))
                points = test.world(layout)
                r = project(kmats[arm], cam_from_world[test.view], points) - test.pixels
                errors.append(np.linalg.norm(r, axis=1))
            e = np.concatenate(errors)
            result[joints_name(joints)] = {
                "joints": [j + 1 for j in joints],
                "rms_px": round(float(np.sqrt(np.mean(e**2))), 4),
                "corners": len(e),
            }
        out["arms"][arm] = result
    return out


def choose_offsets(cv: dict, tolerance: float = SELECTION_TOLERANCE) -> dict[str, tuple[int, ...]]:
    """Per arm, the smallest candidate whose cross-validated RMS is within ``tolerance`` of the
    best one (candidates are nested, so smaller means fewer offsets)."""
    chosen = {}
    for arm, result in cv["arms"].items():
        best = min(r["rms_px"] for r in result.values())
        fits = [r for r in result.values() if r["rms_px"] <= best * (1.0 + tolerance)]
        chosen[arm] = tuple(j - 1 for j in min(fits, key=lambda r: len(r["joints"]))["joints"])
    return chosen


# Output ------------------------------------------------------------------------------------


def table_plane(world_from_frame) -> dict:
    """The table plane ``n . p = d`` in another frame (unit normal pointing up)."""
    n = world_from_frame[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    return {
        "normal": [round(float(x), 9) for x in n],
        "d_m": round(-float(world_from_frame[2, 3]), 6),
    }


def record(cal: Calibration, observations: dict, inputs: dict) -> dict:
    """The ``r2s2r.piper_station_calibration/v0`` contract."""
    observations = normalise(observations)
    cams, boards = observations["cameras"], observations["boards"]
    left, right = cal.arms["left"].T_world_base, cal.arms["right"].T_world_base
    front_from_world = inverse(cal.T_world_front)
    rigid = not any(cal.offsets.values())
    placed = {}
    for name, pose in zip(cal.boards, cal.layout, strict=True):
        centre = pose[:3, :3] @ world_corners(boards[name]).mean(axis=0) + pose[:3, 3]
        placed[name] = {
            **boards[name],
            "T_world_board": pose_record(pose @ T_BOARD_WORLD),
            "centre_world_m": [round(float(x), 6) for x in centre],
            "heading_deg": round(math.degrees(math.atan2(pose[1, 0], pose[0, 0])), 4),
        }
    return {
        "spec": CALIBRATION_SPEC,
        "use": USE["default" if rigid else "diagnostic"],
        "model": {arm: joints_name(cal.offsets[arm]) for arm in ARMS},
        "conventions": {
            "transforms": "T_a_b maps coordinates in frame b to frame a; 4x4, metres.",
            "camera_frames": "Optical frames: x right, y down, z forward (OpenCV).",
            "world": "Board table frame: origin at the board's origin corner, x along the board "
            "x axis, z up out of the table; the board lies in z = 0. With several boards it is "
            "the frame of the first one in `boards`; all lie flat in z = 0.",
            "projection": "Pinhole with the factory K; the factory distortion coefficients are "
            "all zero, so no distortion is applied.",
            "robot": f"Wrist ({cal.wrist}) poses from the vendor URDF, unchanged; joint angles "
            "as measured plus joint_offsets_rad.",
        },
        "board": {
            **boards[cal.boards[0]],
            "T_board_world": pose_record(T_BOARD_WORLD),
            "table_plane_world": {"normal": [0.0, 0.0, 1.0], "d_m": 0.0},
        },
        "boards": placed,
        "cameras": {
            "front": {
                "intrinsics": cams["front"],
                "parent": "world",
                "T_world_camera": pose_record(cal.T_world_front),
            },
            **{
                arm: {
                    "intrinsics": cams[arm],
                    "parent": f"{arm} arm {cal.wrist}",
                    f"T_{cal.wrist}_camera": pose_record(cal.arms[arm].T_wrist_camera),
                }
                for arm in ARMS
            },
        },
        "arms": {
            arm: {
                "T_world_base": pose_record(cal.arms[arm].T_world_base),
                "joint_offsets_rad": [round(float(x), 9) for x in cal.arms[arm].offsets],
                "offset_joints": [j + 1 for j in cal.offsets[arm]],
            }
            for arm in ARMS
        },
        "derived": {
            "T_front_base": {
                "left": pose_record(front_from_world @ left),
                "right": pose_record(front_from_world @ right),
            },
            "T_leftbase_rightbase": pose_record(inverse(left) @ right),
            "table_plane": {
                "front": table_plane(cal.T_world_front),
                "left_base": table_plane(left),
                "right_base": table_plane(right),
            },
        },
        "fit": {
            "splits": {"fit": list(FIT_KINDS), "not_fitted": ["holdout", "repeat"]},
            "loss": {"kind": "huber", "delta_px": cal.huber_px},
            "per_camera": cal.fit,
        },
        "inputs": inputs,
    }
