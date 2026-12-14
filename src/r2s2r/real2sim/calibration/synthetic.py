"""A synthetic station with a known calibration: what each camera sees of the board.

For dry runs and tests of the whole calibration chain without a robot: `r2s2r piper run` without
``--live`` renders the frames of its captures here. The geometry is the station file's: the arm
bases where it puts them, every board flat on the table with its centre on a given point (the
first board's frame is the world, the others are turned by ``HEADINGS_DEG``), the front camera
at the file's nominal mount looking at the middle of the boards, and each wrist camera on the
vendor mount of the description (the D435 colour optical frame of ``camera_link``) moved by a
small known offset, so that a solve has something to find. Images are exact perspective warps of
OpenCV's board image (OpenCV imported lazily), taken from a pyramid level at most about twice as
fine as the view needs, so that shrinking it does not alias; the arms are not drawn, so nothing
is occluded. The cameras are ideal pinholes without distortion.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from r2s2r.real2sim.calibration import extrinsics as ex
from r2s2r.real2sim.calibration.charuco import SINGLE, Board, BoardSet
from r2s2r.real2sim.calibration.tour import ARMS, Chain, Station

SIZE = (640, 480)
FOCAL_PX = 600.0
D435_COLOR_IN_BODY_M = (0.0, 0.015, 0.0)  # realsense2_description, nominal
HAND_EYE_OFFSET = (0.02, -0.03, 0.015, 0.004, -0.003, 0.005)  # rad (rotation vector), m
FRONT_EYE = (0.0, 0.0, 0.73)  # when the station file has no nominal front camera
HEADINGS_DEG = (0.0, 20.0, -20.0, 90.0)  # of the boards on the table, in their order
PX_PER_SQUARE = 200
LEVELS = (25, 50, 100, PX_PER_SQUARE)  # board image pyramid, pixels per square
GREY = 110
_BOARD_IMAGES: dict = {}


def board_image(board: Board, px_per_square: int = PX_PER_SQUARE):
    """OpenCV's image of ``board`` and the affine map (3x3) from board-frame metres to its
    pixels, fitted to the corners OpenCV detects in it; coarser levels are area-averaged. A
    board printed stretched keeps this image: the map stretches it."""
    import cv2

    key = (tuple(board.record().items()), px_per_square)
    if key in _BOARD_IMAGES:
        return _BOARD_IMAGES[key]
    if px_per_square != PX_PER_SQUARE:
        image, affine = board_image(board)
        s = px_per_square / PX_PER_SQUARE
        size = (round(image.shape[1] * s), round(image.shape[0] * s))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        centres = np.array([[s, 0.0, 0.5 * s - 0.5], [0.0, s, 0.5 * s - 0.5], [0.0, 0.0, 1.0]])
        _BOARD_IMAGES[key] = (small, centres @ affine)
    else:
        cv_board = board.cv_board()
        size = (board.squares_x * PX_PER_SQUARE, board.squares_y * PX_PER_SQUARE)
        image = cv_board.generateImage(size, marginSize=0, borderBits=1)
        corners, ids, _, _ = cv2.aruco.CharucoDetector(cv_board).detectBoard(image)
        xy = board.corners()[ids.ravel(), :2]
        design = np.column_stack([xy, np.ones(len(xy))])
        affine = np.linalg.lstsq(design, corners.reshape(-1, 2), rcond=None)[0].T
        _BOARD_IMAGES[key] = (image, np.vstack([affine, [0.0, 0.0, 1.0]]))
    return _BOARD_IMAGES[key]


class SyntheticStation:
    """Known poses of every camera in the world (board table) frame, and their images."""

    def __init__(
        self,
        chain: Chain,
        station_path: str | Path,
        boards,
        targets,
        *,
        hand_eye_offset=HAND_EYE_OFFSET,
        size=SIZE,
        focal_px: float = FOCAL_PX,
    ):
        """``boards``: a ``Board``, a ``BoardSet`` or boards by name; ``targets``: the table
        point (station frame) of the one board, or the points of the boards placed, by name."""
        if isinstance(boards, Board):
            boards = {SINGLE: boards}
        elif isinstance(boards, BoardSet):
            boards = boards.boards
        if not isinstance(targets, dict):
            targets = {next(iter(boards)): targets}
        self.boards = {name: boards[name] for name in targets}
        self.chain, self.size = chain, tuple(size)
        self.board = next(iter(self.boards.values()))  # the board whose frame is the world
        w, h = self.size
        self.kmat = np.array([[focal_px, 0.0, w / 2], [0.0, focal_px, h / 2], [0.0, 0.0, 1.0]])
        station = Station.load(station_path)
        nominal = json.loads(Path(station_path).read_text()).get("front_camera", {})
        # Each board's centre lies on its target, turned by its heading about the table normal.
        placed = {}
        for (name, board), heading in zip(self.boards.items(), HEADINGS_DEG, strict=False):
            turn = ex.rodrigues([0.0, 0.0, np.radians(heading)])
            centre = turn @ ex.world_corners(board.record()).mean(axis=0)
            target = np.array([float(targets[name][0]), float(targets[name][1]), 0.0])
            placed[name] = ex.make_pose(turn, target - [centre[0], centre[1], 0.0])
        if len(placed) != len(self.boards):
            raise ValueError(f"At most {len(HEADINGS_DEG)} boards can be placed")
        self.station_from_world = next(iter(placed.values()))
        world_from_station = ex.inverse(self.station_from_world)
        self.layout = {name: world_from_station @ pose for name, pose in placed.items()}
        self.board_corners = {
            name: ex.world_corners(self.boards[name].record()) @ pose[:3, :3].T + pose[:3, 3]
            for name, pose in self.layout.items()
        }
        self.corners = next(iter(self.board_corners.values()))
        middle = np.mean([np.asarray(targets[name], float)[:2] for name in self.boards], axis=0)
        self.bases = {side: world_from_station @ station.bases[side] for side in ARMS}
        eye = nominal.get("nominal_eye_xyz", FRONT_EYE)
        self.front = world_from_station @ ex.look_at(eye, [middle[0], middle[1], 0.0])
        fk = chain.frames(np.zeros((1, chain.dof)), (chain.wrist, ex.CAMERA_BODY))
        mount = ex.inverse(fk[chain.wrist][0]) @ fk[ex.CAMERA_BODY][0]
        mount = mount @ ex.make_pose(ex.OPTICAL_IN_BODY, D435_COLOR_IN_BODY_M)
        self.hand_eye = ex.perturb(mount, np.asarray(hand_eye_offset, float))

    def intrinsics(self) -> dict[str, dict]:
        w, h = self.size
        camera = {
            "width": w,
            "height": h,
            "K": self.kmat.tolist(),
            "D": [0.0] * 5,
            "distortion": "none (synthetic pinhole)",
        }
        return {role: dict(camera) for role in ex.ROLES}

    def camera_pose(self, role: str, q=None) -> np.ndarray:
        """World-from-camera pose of camera ``role``; a wrist camera at its arm's joints ``q``."""
        if role == "front":
            return self.front
        wrist = self.chain.wrist
        fk = self.chain.frames(np.asarray(q, float)[None], (wrist,))[wrist][0]
        return self.bases[role] @ fk @ self.hand_eye

    def render(self, role: str, q=None) -> np.ndarray:
        """The grey image camera ``role`` sees: every board that lies wholly in front of the
        camera, on plain grey."""
        import cv2

        cam_from_world = ex.inverse(self.camera_pose(role, q))
        canvas = np.full((self.size[1], self.size[0]), GREY, np.uint8)
        for name, board in self.boards.items():
            corners = self.board_corners[name]
            depth = corners @ cam_from_world[2, :3] + cam_from_world[2, 3]
            if depth.min() < 0.05:
                continue
            largest = self.kmat[0, 0] * max(board.pitch) / depth.min()  # px per square, at most
            level = min((p for p in LEVELS if p >= largest), default=PX_PER_SQUARE)
            image, affine = board_image(board, level)
            cam_from_board = cam_from_world @ self.layout[name] @ ex.T_BOARD_WORLD
            warp = self.kmat @ cam_from_board[:3][:, [0, 1, 3]] @ np.linalg.inv(affine)
            seen = cv2.warpPerspective(
                image, warp, self.size, flags=cv2.INTER_LINEAR, borderValue=GREY
            )
            covered = cv2.warpPerspective(np.full(image.shape, 255, np.uint8), warp, self.size)
            canvas = np.where(covered > 0, seen, canvas)
        return canvas

    def truth(self) -> dict:
        """The poses a calibration of this station should recover."""
        return {
            "T_world_front": self.front,
            "T_world_base": dict(self.bases),
            "T_wrist_camera": self.hand_eye,
            "T_station_world": self.station_from_world,
            "layout": dict(self.layout),
        }
