"""Smooth calibration tours for the PiPER dual-arm station.

Reads the vendor robot description (never modified) and the station geometry
(`stations/piper_dual/station.json`); never moves the robot. For each arm it picks wrist-camera
views of a table point, orders them into a short tour from home and back, and checks every
straight joint-space move against the table, the front-camera pillar, the walls the station
file lists (a partition beside the table, for example), the other arm (parked at home) and the
arm itself. The runtime reads the result (`r2s2r.piper_tour/v0`) from disk. The planner knows
only the obstacles of the station file: whatever else stands within the arms' reach must be
added there first.

The arm's joints, their number and limits come from the description: the movable joints on the
path from the base link to the wrist camera (``Chain``). Every view is a capture stop with an id;
a seeded share of them is marked ``holdout``, for evaluation only, before anything is measured.
With several targets (one per calibration board on the table) the views and the holdout views
are shared out evenly among them, and each view names its target. A board an arm's wrist camera
cannot view (fewer than ``MIN_POOL`` candidate views) is left to the other arm and listed as
``out_of_view``.

Collision geometry is a set of spheres along the kinematic chain, sized to enclose the links;
it is deliberately coarse and conservative. Moves are sampled at most ``CHECK_STEP_DEG`` of any
joint apart.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

PLAN_SPEC = "r2s2r.piper_tour/v0"
STATION_SPEC = "r2s2r.piper_dual_station/v0"
ARMS = ("left", "right")
BASE_LINK = "base_link"
CAMERA_LINK = "camera_link"  # D435 body frame: +x is the optical axis
MOVABLE = ("revolute", "prismatic")
CHECK_STEP_DEG = 1.0
LIMIT_MARGIN_DEG = 3.0  # views and via poses stay this far inside the joint limits
ROLL_JOINTS = (3, 5)  # zero-based: PiPER's wrist rolls J4 and J6
ROLL_JOINTS_DEG = 90.0  # J4 and J6 views stay within this: image roll varies, no wrist wind-up
MIN_POOL = 40  # candidate views an arm needs of one of several targets to take views of it

# Collision spheres: (name, frame A, frame B, count, radius in metres, moves).
# Points are spread evenly from A to B (a point when A is B). "tip" is the gripper tip, 0.17 m
# along the gripper base z axis. Fixed spheres sit on the J1 axis and never move.
SPHERES = (
    ("column", "base_low", "base_high", 2, 0.06, False),
    ("shoulder", "link2", "link2", 1, 0.06, False),
    ("upper_arm", "link2", "link3", 6, 0.045, True),
    ("forearm", "link3", "link4", 5, 0.04, True),
    ("wrist", "link4", "link6", 3, 0.04, True),
    ("hand", "gripper_base", "tip", 4, 0.045, True),
    ("camera", CAMERA_LINK, CAMERA_LINK, 1, 0.055, True),
)
SELF_PAIRS = (
    ("hand", "column"),
    ("hand", "shoulder"),
    ("camera", "column"),
    ("camera", "shoulder"),
)
TIP_OFFSET = (0.0, 0.0, 0.17)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rpy(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    rx = np.array([[1.0, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1.0, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    return rz @ ry @ rx


def _frame(xyz, rpy) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = _rpy(rpy), xyz
    return t


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4
    axis: np.ndarray | None
    limits: tuple[float, float] | None


class Chain:
    """Forward kinematics of one arm from its URDF, vectorised over configurations.

    The arm's joints are the movable (revolute or prismatic) joints on the path from ``base`` to
    the wrist camera link ``tip``, base first: their number is the arm's DOF, and the wrist link
    (the camera's carrier) is the child of the last one. Movable joints off that path, such as a
    gripper's fingers, stay at zero.
    """

    def __init__(self, joints: dict[str, Joint], base: str = BASE_LINK, tip: str = CAMERA_LINK):
        self.by_child, self.base, self.tip = joints, base, tip
        path, link = [], tip
        while link != base:
            if link not in joints:
                raise ValueError(f"The description has no chain from {base} to {tip}")
            path.append(joints[link])
            link = joints[link].parent
        path.reverse()
        odd = [j.name for j in path if j.kind not in (*MOVABLE, "fixed")]
        moving = [j for j in path if j.kind in MOVABLE]
        if odd or not moving or any(j.limits is None for j in moving):
            raise ValueError(
                f"The chain from {base} to {tip} needs revolute or prismatic joints with limits"
            )
        self.joints = tuple(j.name for j in moving)
        self.index = {name: k for k, name in enumerate(self.joints)}
        self.dof = len(self.joints)
        self.wrist = moving[-1].child
        self.limits = np.array([j.limits for j in moving], float)

    @classmethod
    def load(cls, path: str | Path, base: str = BASE_LINK, tip: str = CAMERA_LINK) -> Chain:
        root = ET.parse(path).getroot()
        joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            a, lim = j.find("axis"), j.find("limit")
            axis = np.array([float(v) for v in a.get("xyz").split()]) if a is not None else None
            limits = (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else None
            child = j.find("child").get("link")
            joints[child] = Joint(
                j.get("name"),
                j.get("type"),
                j.find("parent").get("link"),
                child,
                _frame(xyz, rpy),
                axis,
                limits,
            )
        if tip not in joints:
            raise ValueError(f"Not an arm description with a wrist camera: no {tip} (D435 frame)")
        return cls(joints, base, tip)

    def frames(self, qs: np.ndarray, links) -> dict[str, np.ndarray]:
        """Poses (N, 4, 4) of ``links`` in the arm base frame for configurations ``qs`` (N, DOF)."""
        qs = np.atleast_2d(np.asarray(qs, float))
        if qs.shape[1] != self.dof:
            raise ValueError(f"{self.dof} joint values expected, not {qs.shape[1]}")
        out: dict[str, np.ndarray] = {self.base: np.broadcast_to(np.eye(4), (len(qs), 4, 4))}

        def pose(link: str) -> np.ndarray:
            if link in out:
                return out[link]
            if link not in self.by_child:
                raise ValueError(f"{link} is not below {self.base}")
            joint = self.by_child[link]
            t = pose(joint.parent) @ joint.origin
            k = self.index.get(joint.name)
            if k is not None:
                t = t @ _joint_motions(joint, qs[:, k])
            out[link] = t
            return t

        return {link: pose(link) for link in links}


def _joint_motions(joint: Joint, q: np.ndarray) -> np.ndarray:
    """The motions (N, 4, 4) of a revolute or prismatic joint at positions ``q`` (N,)."""
    a = joint.axis / np.linalg.norm(joint.axis)
    out = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    if joint.kind == "prismatic":
        out[:, :3, 3] = q[:, None] * a
        return out
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s, c = np.sin(q)[:, None, None], np.cos(q)[:, None, None]
    out[:, :3, :3] = np.eye(3) + s * k + (1 - c) * (k @ k)
    return out


@dataclass(frozen=True)
class Pillar:
    axis_xy: tuple[float, float]
    z_range: tuple[float, float]
    keep_out: float


@dataclass(frozen=True)
class Wall:
    """A plane the arms stay on one side of: through ``point``, the unit ``normal`` pointing
    into the free space (station frame)."""

    name: str
    point: tuple[float, float, float]
    normal: tuple[float, float, float]


@dataclass(frozen=True)
class Station:
    bases: dict[str, np.ndarray]  # arm base frame in the station frame (4x4)
    home: np.ndarray
    lift: np.ndarray
    pillar: Pillar
    table: float
    other_arm: float
    self_gap: float
    walls: tuple[Wall, ...] = ()
    wall: float = 0.03  # clearance kept from every wall

    @classmethod
    def load(cls, path: str | Path) -> Station:
        data = json.loads(Path(path).read_text())
        if data.get("spec") != STATION_SPEC:
            raise ValueError(f"Not a {STATION_SPEC} file: {path}")
        bases = {}
        for side in ARMS:
            arm = data["arms"][side]
            bases[side] = _frame(arm["base_xyz"], (0.0, 0.0, math.radians(arm["base_yaw_deg"])))
        p = data["obstacles"]["front_camera_pillar"]
        c = data["clearance"]
        walls = []
        for w in data["obstacles"].get("walls", []):
            normal = np.array(w["normal_xyz"], float)
            if not np.linalg.norm(normal) > 0.0:
                raise ValueError(f"Wall {w.get('name')!r} of {path} has no normal")
            unit = tuple(float(x) for x in normal / np.linalg.norm(normal))
            walls.append(Wall(str(w["name"]), tuple(float(x) for x in w["point_xyz"]), unit))
        return cls(
            bases=bases,
            home=np.radians(data["home_deg"]),
            lift=np.radians(data["lift_deg"]),
            pillar=Pillar(tuple(p["axis_xy"]), tuple(p["z_range"]), float(p["keep_out_radius"])),
            table=float(c["table"]),
            other_arm=float(c["other_arm"]),
            self_gap=float(c["self"]),
            walls=tuple(walls),
            wall=float(c.get("wall", 0.03)),
        )


class ArmModel:
    """One arm placed in the station: collision spheres and camera pose in the station frame."""

    def __init__(self, chain: Chain, base: np.ndarray):
        self.chain, self.base = chain, base
        self.radii = np.concatenate([np.full(n, r) for _, _, _, n, r, _ in SPHERES])
        self.groups: dict[str, slice] = {}
        self.moving = np.zeros(len(self.radii), bool)
        k = 0
        for name, _, _, n, _, moves in SPHERES:
            self.groups[name] = slice(k, k + n)
            self.moving[k : k + n] = moves
            k += n

    def spheres(self, qs: np.ndarray) -> np.ndarray:
        """Sphere centres (N, M, 3) in the station frame."""
        qs = np.atleast_2d(qs)
        f = self.chain.frames(qs, ("link2", "link3", "link4", "link6", "gripper_base", CAMERA_LINK))
        tip = f["gripper_base"] @ _frame(TIP_OFFSET, (0, 0, 0))
        n = len(qs)
        anchors = {
            "base_low": np.broadcast_to(np.array([0.0, 0.0, 0.03]), (n, 3)),
            "base_high": np.broadcast_to(np.array([0.0, 0.0, 0.09]), (n, 3)),
            "tip": tip[:, :3, 3],
            **{k: v[:, :3, 3] for k, v in f.items()},
        }
        parts = []
        for _, a, b, count, _, _ in SPHERES:
            t = np.linspace(0.0, 1.0, count) if count > 1 else np.zeros(1)
            pa, pb = anchors[a], anchors[b]
            parts.append(pa[:, None, :] + t[None, :, None] * (pb - pa)[:, None, :])
        local = np.concatenate(parts, axis=1)
        return local @ self.base[:3, :3].T + self.base[:3, 3]

    def camera(self, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Camera positions (N, 3) and optical axes (N, 3) in the station frame."""
        t = self.chain.frames(np.atleast_2d(qs), (CAMERA_LINK,))[CAMERA_LINK]
        t = self.base @ t
        return t[:, :3, 3], t[:, :3, 0]


class Checker:
    """Clearance of one arm's configurations while the other arm rests at home."""

    def __init__(self, station: Station, side: str, chain: Chain):
        self.station, self.side = station, side
        self.arm = ArmModel(chain, station.bases[side])
        other = "right" if side == "left" else "left"
        self.other = ArmModel(chain, station.bases[other])
        self.other_spheres = self.other.spheres(station.home[None])[0]
        self.home_spheres = self.arm.spheres(station.home[None])[0]
        # The folded home pose itself may sit inside the coarse spheres' margins (the hand next
        # to the shoulder): moves next to home may come that close, never closer.
        home = self.terms(station.home[None], relaxed=False)
        self.home_floor = {k: min(0.0, float(v[0]) - 0.005) for k, v in home.items()}

    def clearance(self, qs: np.ndarray, relaxed: bool = False) -> np.ndarray:
        """Smallest clearance (metres, negative when violated) of each configuration.

        ``relaxed``: moves next to home, where the folded arm sits inside the table margin and
        close to itself, may not bring any sphere lower, or any pair closer, than at home.
        """
        qs = np.atleast_2d(np.asarray(qs, float))
        if len(qs) > 2048:
            return np.concatenate(
                [self.clearance(qs[k : k + 2048], relaxed) for k in range(0, len(qs), 2048)]
            )
        terms = self.terms(qs, relaxed)
        if relaxed:
            for key in ("pillar", "walls", "other", "own"):
                terms[key] = terms[key] - self.home_floor[key]
        return np.minimum.reduce(list(terms.values()))

    def terms(self, qs: np.ndarray, relaxed: bool) -> dict[str, np.ndarray]:
        """Clearance per constraint: table, pillar, walls, other arm and own body (metres)."""
        s = self.station
        c = self.arm.spheres(qs)
        r = self.arm.radii
        moving = self.arm.moving
        z_floor = np.full(len(r), s.table) + r
        if relaxed:
            z_floor = np.minimum(z_floor, self.home_spheres[:, 2] - 0.005)
        table = (c[:, moving, 2] - z_floor[moving]).min(axis=1)
        px, py = s.pillar.axis_xy
        d_axis = np.hypot(c[..., 0] - px, c[..., 1] - py)
        in_height = (c[..., 2] - r < s.pillar.z_range[1]) & (c[..., 2] + r > s.pillar.z_range[0])
        pillar = np.where(in_height, d_axis - s.pillar.keep_out - r, np.inf).min(axis=1)
        walls = np.full(len(c), np.inf)
        for wall in s.walls:
            inside = (c - np.array(wall.point)) @ np.array(wall.normal)
            walls = np.minimum(walls, (inside - r - s.wall).min(axis=1))
        o = self.other_spheres
        gaps = np.linalg.norm(c[:, :, None, :] - o[None, None, :, :], axis=-1)
        other = (gaps - r[None, :, None] - self.other.radii[None, None, :] - s.other_arm).min(
            axis=(1, 2)
        )
        own = np.full(len(c), np.inf)
        g = self.arm.groups
        for a, b in SELF_PAIRS:
            d = np.linalg.norm(c[:, g[a], None, :] - c[:, None, g[b], :], axis=-1)
            d -= r[g[a]][:, None] + r[g[b]][None, :] + s.self_gap
            own = np.minimum(own, d.min(axis=(1, 2)))
        return {"table": table, "pillar": pillar, "walls": walls, "other": other, "own": own}

    def free(self, qs: np.ndarray, relaxed: bool = False) -> np.ndarray:
        return self.clearance(qs, relaxed) >= 0.0

    def segment_clearance(self, a, b, relaxed: bool = False) -> float:
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, math.ceil(np.degrees(np.abs(b - a).max()) / CHECK_STEP_DEG) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        return float(self.clearance(a + t * (b - a), relaxed).min())

    def segment_free(self, a, b, relaxed: bool = False) -> bool:
        return self.segment_clearance(a, b, relaxed) >= 0.0


@dataclass(frozen=True)
class ViewSpec:
    look_at: tuple[float, float, float] = (0.0, 0.30, 0.0)
    distance: tuple[float, float] = (0.25, 0.60)
    max_off_axis_deg: float = 15.0
    # The optical axis and the line of sight to the target point at least this much downward
    # (their -z component): 35 deg below the horizontal, so a board on the table is seen at
    # 55 deg from its normal or less. Seen more obliquely, ChArUco corners are found poorly.
    min_down: float = 0.574
    min_height: float = 0.12
    # Spacing of the selected views: azimuth and elevation around the target, distance, roll.
    spacing: tuple[float, float, float, float] = (30.0, 15.0, 0.10, 30.0)  # deg, deg, m, deg


def sample_views(
    checker: Checker,
    spec: ViewSpec,
    rng: np.random.Generator,
    want: int,
    batch: int = 40_000,
    batches: int = 12,
) -> np.ndarray:
    """Collision-free configurations whose wrist camera looks at ``spec.look_at``."""
    limits = checker.arm.chain.limits
    m = math.radians(LIMIT_MARGIN_DEG)
    lo, hi = limits[:, 0] + m, limits[:, 1] - m
    roll = math.radians(ROLL_JOINTS_DEG)
    for j in ROLL_JOINTS:
        if j < len(lo):
            lo[j], hi[j] = max(lo[j], -roll), min(hi[j], roll)
    target = np.asarray(spec.look_at, float)
    found = []
    total = 0
    for _ in range(batches):
        qs = lo + rng.random((batch, len(lo))) * (hi - lo)
        pos, axis = checker.arm.camera(qs)
        v = target - pos
        dist = np.linalg.norm(v, axis=1)
        cos = np.einsum("ij,ij->i", axis, v) / dist
        ok = (dist >= spec.distance[0]) & (dist <= spec.distance[1])
        ok &= cos >= math.cos(math.radians(spec.max_off_axis_deg))
        ok &= -axis[:, 2] >= spec.min_down
        ok &= -v[:, 2] >= spec.min_down * dist
        ok &= pos[:, 2] >= spec.min_height
        qs = qs[ok]
        if len(qs):
            qs = qs[checker.free(qs)]
        found.append(qs)
        total += len(qs)
        if total >= want:
            break
    return np.concatenate(found) if found else np.zeros((0, len(lo)))


def describe(checker: Checker, qs: np.ndarray, spec: ViewSpec) -> np.ndarray:
    """View descriptors (N, 4): azimuth and elevation of the camera around the target (deg),
    its distance (m) and the image roll about the optical axis (deg)."""
    t = checker.arm.base @ checker.arm.chain.frames(np.atleast_2d(qs), (CAMERA_LINK,))[CAMERA_LINK]
    pos, axis, left = t[:, :3, 3], t[:, :3, 0], t[:, :3, 1]
    v = pos - np.asarray(spec.look_at, float)
    dist = np.linalg.norm(v, axis=1)
    azimuth = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    elevation = np.degrees(np.arcsin(np.clip(v[:, 2] / dist, -1.0, 1.0)))
    # Roll: the camera's left axis against the horizontal direction perpendicular to the axis.
    side = np.cross(np.array([0.0, 0.0, 1.0]), axis)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(axis, side)
    roll = np.degrees(
        np.arctan2(np.einsum("ij,ij->i", left, up), np.einsum("ij,ij->i", left, side))
    )
    return np.column_stack([azimuth, elevation, dist, roll])


def spread(descriptors: np.ndarray, n: int, spacing) -> list[int]:
    """Indices of ``n`` views far apart in descriptor space (farthest-point order)."""
    pts = descriptors / np.asarray(spacing, float)
    d = np.full(len(pts), np.inf)
    picked = [int(np.argmin(np.abs(pts[:, 0] - np.median(pts[:, 0]))))]
    for _ in range(min(n, len(pts)) - 1):
        d = np.minimum(d, np.abs(pts - pts[picked[-1]]).max(axis=1))
        picked.append(int(np.argmax(d)))
    return picked


def hop(a, b) -> float:
    """Time proxy of a synchronised straight move: its largest joint step (radians)."""
    return float(np.abs(np.asarray(b) - np.asarray(a)).max())


class Tour:
    """Orders views into a short tour; a blocked straight move gets one via pose."""

    def __init__(self, checker: Checker, pool: np.ndarray):
        self.checker, self.pool = checker, pool
        self._links: dict[tuple[int, int], tuple[float, np.ndarray | None]] = {}

    def link(self, nodes: list[np.ndarray], i: int, j: int) -> tuple[float, np.ndarray | None]:
        """Cost and via pose (or None) of the move from node i to node j; inf if blocked."""
        key = (i, j)
        if key not in self._links:
            a, b = nodes[i], nodes[j]
            if self.checker.segment_free(a, b):
                self._links[key] = (hop(a, b), None)
            else:
                self._links[key] = self._via(a, b)
            self._links[(j, i)] = self._links[key]
        return self._links[key]

    def _via(self, a, b) -> tuple[float, np.ndarray | None]:
        if not len(self.pool):
            return math.inf, None
        cost = np.abs(self.pool - a).max(axis=1) + np.abs(self.pool - b).max(axis=1)
        for k in np.argsort(cost)[:40]:
            v = self.pool[k]
            if self.checker.segment_free(a, v) and self.checker.segment_free(v, b):
                return float(cost[k]), v
        return math.inf, None

    def order(self, start: np.ndarray, views: np.ndarray) -> tuple[list[int], list[np.ndarray]]:
        """Cheapest feasible insertion of each view (in the given order), then 2-opt; returns
        the route over node indices (0: ``start``, at both ends) and the nodes. A view that no
        clear move (straight, or through one via pose) can join is left out."""
        nodes = [start, *views]
        route = [0, 0]
        for j in range(1, len(nodes)):
            best = None
            for k in range(len(route) - 1):
                a, b = route[k], route[k + 1]
                c1, c2 = self.link(nodes, a, j)[0], self.link(nodes, j, b)[0]
                if math.isinf(c1) or math.isinf(c2):
                    continue
                added = c1 + c2 - self.link(nodes, a, b)[0]
                if best is None or added < best[0]:
                    best = (added, k)
            if best is not None:
                route.insert(best[1] + 1, j)

        def total(r):
            return sum(self.link(nodes, x, y)[0] for x, y in itertools.pairwise(r))

        best = total(route)
        improved = True
        while improved:
            improved = False
            for i in range(1, len(route) - 2):
                for k in range(i + 1, len(route) - 1):
                    cand = route[:i] + route[i : k + 1][::-1] + route[k + 1 :]
                    t = total(cand)
                    if t < best - 1e-9:
                        route, best, improved = cand, t, True
        return route, nodes


def table_point(point) -> tuple[float, float, float]:
    """A point on the table from (x, y) or (x, y, z), in the station frame."""
    x, y, *z = (float(v) for v in point)
    return x, y, z[0] if z else 0.0


def plan_arm(
    chain: Chain,
    station: Station,
    side: str,
    n_views: int,
    spec: ViewSpec,
    rng: np.random.Generator,
    n_holdout: int = 0,
    holdout_rng: np.random.Generator | None = None,
    targets=None,
) -> dict:
    """The tour of one arm: home, lift, views (with via poses where needed), lift, home. Views
    are capture stops; ``n_holdout`` of them, drawn with ``holdout_rng``, are holdout captures.
    ``targets`` ((name, table point) pairs; default: ``spec.look_at``) share the views; of
    several targets, those this arm's wrist camera cannot view are left out (``out_of_view``)."""
    checker = Checker(station, side, chain)
    home, lift = station.home, station.lift
    if len(home) != chain.dof or len(lift) != chain.dof:
        raise ValueError(f"The station's home and lift poses need {chain.dof} joint values")
    if not 0 <= n_holdout <= n_views - 3:
        raise ValueError("Holdout views must leave at least three views to fit")
    targets = list(targets) if targets else [(None, spec.look_at)]
    if n_views < len(targets):
        raise ValueError(f"{len(targets)} targets need at least as many views")
    holdout_rng = holdout_rng or np.random.default_rng(0)

    def shares(total: int, parts: int) -> list[int]:
        return [total // parts + (k < total % parts) for k in range(parts)]

    if not checker.segment_free(home, lift, relaxed=True):
        raise ValueError(f"The {side} lift move collides")
    want = max(40 * shares(n_views, len(targets))[0], 400)
    pools = []
    for name, point in targets:
        aim = replace(spec, look_at=table_point(point))
        pools.append((name, aim, sample_views(checker, aim, rng, want=want)))
    usable = [t for t in pools if len(t[2]) >= MIN_POOL] if len(pools) > 1 else pools
    if not usable:
        raise ValueError(f"The {side} wrist camera can view none of the targets; move the boards")
    counts = shares(n_views, len(usable))
    held, first = set(), 0
    for n, n_held in zip(counts, shares(n_holdout, len(usable)), strict=True):
        picks = holdout_rng.choice(n, size=min(n, n_held), replace=False)
        held |= {first + int(k) for k in picks}
        first += n
    chosen, aims = [], []
    for (name, aim, found), n in zip(usable, counts, strict=True):
        if len(found) < n:
            what = f" of {name}" if name else ""
            raise ValueError(f"Only {len(found)} {side} views{what} found; widen the view spec")
        chosen.append(found[spread(describe(checker, found, aim), n, spec.spacing)])
        aims += [name] * n
    views = np.concatenate(chosen)
    candidates = np.concatenate([found for _, _, found in pools])
    tour = Tour(checker, candidates)
    order, nodes = tour.order(lift, views)
    route = [{"q_rad": _rounded(lift), "kind": "lift", "stop": False}]
    clearances = [checker.segment_clearance(home, lift, relaxed=True)]
    for x, y in itertools.pairwise(order):
        via = tour.link(nodes, x, y)[1]
        a, b = nodes[x], nodes[y]
        if via is not None:
            route.append({"q_rad": _rounded(via), "kind": "via", "stop": False})
            clearances += [checker.segment_clearance(a, via), checker.segment_clearance(via, b)]
        else:
            clearances.append(checker.segment_clearance(a, b))
        if y != 0:
            seen = sum(w["kind"] == "view" for w in route)
            view = {
                "q_rad": _rounded(b),
                "kind": "view",
                "stop": True,
                "id": f"{side[0].upper()}-V{seen + 1:02d}",
                "capture": "holdout" if y - 1 in held else "fit",
            }
            if aims[y - 1] is not None:
                view["target"] = aims[y - 1]
            route.append(view)
    route.append({"q_rad": _rounded(lift), "kind": "lift", "stop": False})
    route.append({"q_rad": _rounded(home), "kind": "home", "stop": True})
    clearances.append(checker.segment_clearance(lift, home, relaxed=True))
    # The route was checked move by move as built; check it once more as stored.
    points = [home] + [np.array(w["q_rad"]) for w in route]
    for k, (a, b) in enumerate(itertools.pairwise(points)):
        relaxed = k == 0 or k == len(points) - 2
        if not checker.segment_free(a, b, relaxed=relaxed):
            raise RuntimeError(f"{side} move {k + 1} collides as stored")
    used = [name for name, _, _ in usable]
    return {
        "start_rad": _rounded(home),
        "route": route,
        "views": sum(w["kind"] == "view" for w in route),
        "holdout": sum(w.get("capture") == "holdout" for w in route),
        "views_by_target": {
            name: sum(w.get("target") == name for w in route if w["kind"] == "view")
            for name in used
            if name is not None
        },
        "out_of_view": [name for name, _, _ in pools if name not in used],
        "vias": sum(w["kind"] == "via" for w in route),
        "min_clearance_m": round(float(min(clearances)), 4),
        "largest_joint_travel_rad": round(sum(hop(a, b) for a, b in itertools.pairwise(points)), 4),
    }


def plan_tours(
    urdf: str | Path,
    station_path: str | Path,
    sides=ARMS,
    n_views: int = 12,
    spec: ViewSpec | None = None,
    seed: int = 0,
    n_holdout: int = 0,
    targets=None,
) -> dict:
    """Plan both arms' tours; the result is the `r2s2r.piper_tour/v0` contract the runtime reads.
    The holdout draw has its own seeded generator, so it never changes the views or the routes.
    ``targets``: (board name, table point) pairs the views are shared among (default: the one
    point ``spec.look_at``); each arm takes views of the targets its wrist camera can view."""
    spec = spec or ViewSpec()
    chain = Chain.load(urdf)
    station = Station.load(station_path)
    rng = np.random.default_rng(seed)
    holdout_rng = np.random.default_rng([seed, 1])
    targets = [(name, table_point(point)) for name, point in targets or []]
    if targets:
        spec = replace(spec, look_at=targets[0][1])
    arms = {
        side: plan_arm(chain, station, side, n_views, spec, rng, n_holdout, holdout_rng, targets)
        for side in sides
    }
    return {
        "spec": PLAN_SPEC,
        "source": {
            "urdf_sha256": sha256_file(urdf),
            "station_sha256": sha256_file(station_path),
        },
        "joints": list(chain.joints),
        "limits_rad": [[round(float(x), 7) for x in lim] for lim in chain.limits],
        "params": {
            "views": n_views,
            "holdout": n_holdout,
            "seed": seed,
            "look_at": list(spec.look_at),
            "targets": [{"board": name, "look_at": list(point)} for name, point in targets],
            "distance": list(spec.distance),
            "max_off_axis_deg": spec.max_off_axis_deg,
            "min_down": spec.min_down,
            "spacing": list(spec.spacing),
            "roll_joints_deg": ROLL_JOINTS_DEG,
            "check_step_deg": CHECK_STEP_DEG,
            "limit_margin_deg": LIMIT_MARGIN_DEG,
        },
        "arms": arms,
    }


def _rounded(q) -> list[float]:
    return [round(float(x), 6) for x in q]
