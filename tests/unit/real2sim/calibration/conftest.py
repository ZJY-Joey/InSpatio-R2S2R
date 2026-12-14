"""A synthetic PiPER station for the calibration tests: board, cameras, arms and recordings."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from r2s2r.real2sim.calibration import extrinsics as ex
from r2s2r.real2sim.calibration import tour
from r2s2r.real2sim.calibration.charuco import OBSERVATIONS_SPEC, OBSERVATIONS_V0, Board, BoardSet
from r2s2r.real2sim.calibration.synthetic import SyntheticStation, board_image
from r2s2r.real2sim.calibration.tour import Chain

ROOT = Path(__file__).resolve().parents[4]
URDF = ROOT / "tests/fixtures/piper_like_d435.urdf"
STATION_JSON = ROOT / "stations/piper_dual/station.json"
BOARD_SET = ROOT / "stations/piper_dual/charuco_boards_a4_7x5_36mm.json"
K = [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]
BOARD = {
    "type": "charuco",
    "squares_x": 7,
    "squares_y": 5,
    "square_length_m": 0.036,
    "marker_length_m": 0.026,
    "dictionary": "DICT_4X4_50",
    "thickness_m": 0.0,
}
CAMERA = {
    "width": 640,
    "height": 480,
    "K": K,
    "D": [0.0] * 5,
    "distortion": "distortion.inverse_brown_conrady",
}
Q0 = np.array([0.0, 1.2, -0.9, 0.0, 0.7, 0.0])


look_at = ex.look_at  # world-from-camera optical pose at an eye, looking at a target


class Station:
    """Known front camera, arm bases, hand-eyes and (optionally) joint offsets."""

    def __init__(self, chain: Chain, offsets_deg: dict | None = None, seed: int = 0):
        self.chain, self.rng = chain, np.random.default_rng(seed)
        self.corners = ex.world_corners(BOARD)
        centre = self.corners.mean(axis=0)
        self.front = look_at(centre + np.array([0.03, -0.55, 0.65]), centre)
        body = chain.frames(np.zeros((1, 6)), (chain.wrist, ex.CAMERA_BODY))
        nominal = ex.inverse(body[chain.wrist][0]) @ body[ex.CAMERA_BODY][0]
        nominal = nominal @ ex.make_pose(ex.OPTICAL_IN_BODY, [0.0, 0.015, 0.0])
        self.arms = {}
        for side, dx in (("left", -0.10), ("right", 0.10)):
            wrist_cam = ex.perturb(nominal, [0.02, -0.03, 0.015, 0.004, -0.003, 0.005])
            offsets = np.zeros(6)
            offsets[:] = np.radians((offsets_deg or {}).get(side, np.zeros(6)))
            at_q0 = chain.frames((Q0 + offsets)[None], (chain.wrist,))[chain.wrist][0]
            world_cam = look_at(centre + np.array([dx, -0.22, 0.38]), centre)
            base = world_cam @ ex.inverse(at_q0 @ wrist_cam)
            self.arms[side] = ex.ArmPose(base, wrist_cam, offsets)

    def camera(self, role: str, q) -> np.ndarray:
        if role == "front":
            return self.front
        return self.arms[role].cameras(self.chain, np.asarray(q, float)[None])[0]

    def visible(self, pose, margin: float = 15.0) -> np.ndarray:
        cam = ex.inverse(pose)
        depth = (self.corners @ cam[:3, :3].T + cam[:3, 3])[:, 2]
        px = ex.project(np.array(K), cam, self.corners)
        inside = (px > margin).all(axis=1) & (px[:, 0] < 640 - margin) & (px[:, 1] < 480 - margin)
        return inside & (depth > 0.05)

    def sample_q(self, side: str, spread: float = 0.15, need: int = 20) -> np.ndarray:
        for _ in range(500):
            q = Q0 + self.rng.uniform(-spread, spread, 6)
            if self.visible(self.camera(side, q)).sum() >= need:
                return q
        raise RuntimeError("No view of the board found")

    def captures(self, counts=(("skeleton", 3), ("fit", 9), ("holdout", 3), ("repeat", 4))):
        """Capture rows (arm, id, kind, label, q) for both arms."""
        rows = []
        for side in ex.ARMS:
            for kind, n in counts:
                repeat_q = self.sample_q(side)
                for i in range(n):
                    q = repeat_q + self.rng.normal(0, 2e-4, 6) if kind == "repeat" else None
                    rows.append(
                        {
                            "arm": side,
                            "id": f"{side[0].upper()}-R1" if kind == "repeat" else f"{kind}{i}",
                            "kind": kind,
                            "direction": "+-"[i % 2] if kind == "repeat" else None,
                            "of": "fit0" if kind == "repeat" else None,
                            "label": f"{side}-{kind}-{i:02d}",
                            "q_rad": list(self.sample_q(side) if q is None else q),
                        }
                    )
        return rows

    def observations(self, noise_px: float = 0.0, captures=None) -> dict:
        """The ``observe`` contract for the given captures, without images."""
        views = []
        for row in captures or self.captures():
            for role in ("front", row["arm"]):
                pose = self.camera(role, row["q_rad"])
                seen = np.flatnonzero(self.visible(pose))
                px = ex.project(np.array(K), ex.inverse(pose), self.corners[seen])
                px = px + self.rng.normal(0.0, noise_px, px.shape)
                views.append(
                    {
                        **row,
                        "session": "synthetic",
                        "camera": role,
                        "image": f"frames/{row['label']}/{role}-00-rgb.png",
                        "frames": 1,
                        "corner_ids": seen.tolist(),
                        "pixels": px.tolist(),
                        "jitter_px": [0.0] * len(seen),
                    }
                )
        return {
            "spec": OBSERVATIONS_V0,  # the one-board layout: read as board "A"
            "board": BOARD,
            "board_sha256": "0" * 64,
            "cameras": {role: dict(CAMERA) for role in ex.ROLES},
            "recordings": [{"path": "synthetic", "captures": 0}],
            "min_corners": 6,
            "views": views,
            "skipped": [],
        }

    def write_recording(self, folder: Path, captures) -> Path:
        """A recording directory (``session.json``, ``captures.jsonl``, ``frames/``) with one
        rendered frame per camera per capture."""
        import cv2

        folder.mkdir(parents=True)
        session = {"cameras": {role: {**CAMERA, "serial": "test"} for role in ex.ROLES}}
        (folder / "session.json").write_text(json.dumps(session))
        lines = []
        for row in captures:
            frames = []
            for role in ("front", row["arm"]):
                rgb = f"{row['label']}/{role}-00-rgb.png"
                (folder / "frames" / row["label"]).mkdir(parents=True, exist_ok=True)
                image = render(ex.inverse(self.camera(role, row["q_rad"])))
                cv2.imwrite(str(folder / "frames" / rgb), image)
                frames.append({"camera": role, "sample": 0, "rgb": rgb})
            lines.append(json.dumps({**row, "frames": frames}))
        (folder / "captures.jsonl").write_text("\n".join(lines) + "\n")
        return folder


def render(cam_from_world) -> np.ndarray:
    """A 640x480 grey image of the board seen from ``cam_from_world``."""
    import cv2

    image, affine = board_image(Board.from_record(BOARD))
    cam_from_board = cam_from_world @ ex.T_BOARD_WORLD
    plane = np.array(K) @ cam_from_board[:3][:, [0, 1, 3]]
    warp = plane @ np.linalg.inv(affine)
    return cv2.warpPerspective(image, warp, (640, 480), flags=cv2.INTER_LINEAR, borderValue=110)


def plan_rows(plan: dict) -> list[dict]:
    """The capture rows a run of ``plan`` would record, at the planned joint angles."""
    rows = []
    for arm, planned in plan["arms"].items():
        for w in planned["route"]:
            if w.get("capture"):
                row = {"arm": arm, "id": w["id"], "kind": w["capture"], "direction": None}
                label = f"{len(rows) + 1:03d}-{w['id']}"
                rows.append({**row, "of": None, "label": label, "q_rad": list(w["q_rad"])})
    return rows


def scene_observations(scene: SyntheticStation, rows: list[dict]) -> dict:
    """The ``observe`` contract (v1, without images) of capture rows in a synthetic station: of
    every board the corners that project into the image."""
    width, height = scene.size
    views = []
    for row in rows:
        for role in ("front", row["arm"]):
            cam = ex.inverse(scene.camera_pose(role, row["q_rad"]))
            corners = {}
            for name, points in scene.board_corners.items():
                px = ex.project(scene.kmat, cam, points)
                ok = (points @ cam[2, :3] + cam[2, 3] > 0.05) & (px > 15).all(axis=1)
                ok &= (px[:, 0] < width - 15) & (px[:, 1] < height - 15)
                if ok.sum() >= 6:
                    ids = np.flatnonzero(ok).tolist()
                    seen = {"ids": ids, "pixels": px[ok].tolist(), "jitter_px": [0.0] * len(ids)}
                    corners[name] = seen
            if corners:
                image = f"frames/{row['label']}/{role}-00-rgb.png"
                view = {**row, "session": "scene", "camera": role, "image": image, "frames": 1}
                views.append({**view, "corners": corners})
    return {
        "spec": OBSERVATIONS_SPEC,
        "boards": {name: board.record() for name, board in scene.boards.items()},
        "boards_sha256": "0" * 64,
        "cameras": scene.intrinsics(),
        "recordings": [{"path": "scene", "captures": len(rows)}],
        "min_corners": 6,
        "views": views,
        "skipped": [],
    }


@pytest.fixture(scope="session")
def chain():
    return Chain.load(URDF)


@pytest.fixture(scope="session")
def three_boards(chain):
    """Three boards on the table, planned views of each of them for both arms, and what the
    cameras see of them (corners without noise)."""
    targets = {"A": (0.0, 0.43), "B": (-0.27, 0.50), "C": (0.27, 0.50)}
    plan = tour.plan_tours(
        URDF, STATION_JSON, n_views=12, seed=5, n_holdout=3, targets=list(targets.items())
    )
    scene = SyntheticStation(chain, STATION_JSON, BoardSet.load(BOARD_SET), targets)
    observations = scene_observations(scene, plan_rows(plan))
    return SimpleNamespace(scene=scene, plan=plan, observations=observations, targets=targets)


@pytest.fixture(scope="session")
def synthetic():
    """The synthetic station's parts, for tests to build what they need."""
    return SimpleNamespace(
        K=K,
        BOARD=BOARD,
        CAMERA=CAMERA,
        ROOT=ROOT,
        STATION_JSON=STATION_JSON,
        BOARD_SET=BOARD_SET,
        Station=Station,
        render=render,
        look_at=look_at,
    )
