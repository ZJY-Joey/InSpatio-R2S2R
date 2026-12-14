"""Where the calibration boards lie, from front-camera frames (reads images; OpenCV lazily).

Before a capture tour the boards must lie on the table in the front camera's view: a tour
without them records nothing usable. From a few frames of the front camera and its factory
intrinsics this module finds the ChArUco corners of every board of the set (median over the
frames, as `charuco.view` does), each board's pose in the camera frame and, given the camera's
pose in the station frame, its centre on the table: a ``look_at`` of `r2s2r piper plan`. The
camera's station pose comes from an earlier calibration of the same station (its front camera
and both arm bases), or roughly from the nominal front-camera mount in the station file. With a
calibration each board is also checked to lie flat on the table (``TABLE_TILT_DEG``,
``TABLE_HEIGHT_M``: this module's review limits).

That check is coarse, and the limits are set by what it can tell. One board's pose from one view
rests on the factory pinhole intrinsics, which do not describe the lens exactly, and the table
plane is the one an earlier calibration found. On the reference station four boards lying flat
on the table read up to 12 mm above or below it and up to 2 deg tilted, those at the sides of
the image high and those in the middle low. The check therefore catches a board propped up or a
print of a quite wrong size (3 % or more), not a small error; the solver's own checks come
after it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from r2s2r.real2sim.calibration import charuco, extrinsics, validate

TABLE_TILT_DEG = 3.0
TABLE_HEIGHT_M = 0.02
FRAME_MARGIN_PX = 10.0  # outer pattern corners should lie at least this far inside the image


def _image_size(images, camera: dict) -> tuple[int, int] | None:
    if images:
        h, w = np.asarray(images[0]).shape[:2]
        return int(w), int(h)
    if "width" in camera and "height" in camera:
        return int(camera["width"]), int(camera["height"])
    return None


def _outer_pattern_corners(board: charuco.Board) -> np.ndarray:
    """The four outer corners (4, 3) of the printed ChArUco pattern in its table frame (z up)."""
    sx, sy = board.pitch
    outer = np.array(
        [
            [0.0, 0.0, 0.0],
            [board.squares_x * sx, 0.0, 0.0],
            [board.squares_x * sx, board.squares_y * sy, 0.0],
            [0.0, board.squares_y * sy, 0.0],
        ],
        float,
    )
    return outer @ extrinsics.T_BOARD_WORLD[:3, :3].T


def front_from_calibration(path: str | Path) -> np.ndarray:
    """Station-from-camera pose of the front camera in a `r2s2r.piper_station_calibration/v0`."""
    record = json.loads(Path(path).read_text())
    if record.get("spec") != extrinsics.CALIBRATION_SPEC:
        raise ValueError(f"Not a {extrinsics.CALIBRATION_SPEC} file: {path}")
    left, right = (np.array(record["arms"][a]["T_world_base"]["matrix"]) for a in extrinsics.ARMS)
    world_from_front = np.array(record["cameras"]["front"]["T_world_camera"]["matrix"])
    return extrinsics.inverse(validate.station_frame_of(left, right)) @ world_from_front


def front_from_station(path: str | Path) -> np.ndarray | None:
    """Station-from-camera pose of the front camera's nominal mount, if the station file has one."""
    nominal = json.loads(Path(path).read_text()).get("front_camera")
    if not nominal:
        return None
    return extrinsics.look_at(nominal["nominal_eye_xyz"], nominal["nominal_look_at_xyz"])


def locate(
    boards,
    camera: dict,
    images,
    station_from_front: np.ndarray | None = None,
    source: str | None = None,
) -> dict:
    """The boards (a ``BoardSet``, or one ``Board``) seen in ``images`` (one static view) by a
    camera with factory intrinsics ``camera`` (``K``, ``D``); each board's centre in the station
    frame when ``station_from_front`` is given (``source`` says where that pose came from:
    ``calibration`` or ``station nominal``)."""
    if any(float(x) != 0.0 for x in camera["D"]):
        raise ValueError(f"Non-zero distortion {camera['D']} is not modelled")
    if isinstance(boards, charuco.Board):
        boards = charuco.BoardSet({charuco.SINGLE: boards})
    kmat = np.array(camera["K"], float)
    image_size = _image_size(images, camera)
    found = charuco.board_views(boards.detectors(), images)
    out = {
        name: _locate(boards.boards[name], kmat, v, station_from_front, source, image_size)
        for name, v in found.items()
    }
    clipped = [name for name, b in out.items() if b["detected"] and b.get("in_frame") is False]
    return {
        "detected": [name for name, b in out.items() if b["detected"]],
        "clipped": clipped,
        "frames": len(images),
        "min_corners": charuco.MIN_CORNERS,
        "front_pose_source": source if station_from_front is not None else None,
        "review_limits": {
            "tilt_deg": TABLE_TILT_DEG,
            "height_m": TABLE_HEIGHT_M,
            "frame_margin_px": FRAME_MARGIN_PX,
        },
        "boards": out,
    }


def _locate(
    board: charuco.Board,
    kmat,
    seen: dict,
    station_from_front,
    source,
    image_size: tuple[int, int] | None = None,
) -> dict:
    """One board of ``locate``."""
    ids = np.asarray(seen["corner_ids"], int)
    result: dict = {
        "detected": len(ids) >= charuco.MIN_CORNERS,
        "corners": len(ids),
        "plan_look_at": None,
    }
    if not result["detected"]:
        return result
    corners = extrinsics.world_corners(board.record())
    pixels = np.asarray(seen["pixels"], float)
    cam_from_board = extrinsics.view_pose(kmat, corners[ids], pixels, delta=3.0)
    error = np.linalg.norm(extrinsics.project(kmat, cam_from_board, corners[ids]) - pixels, axis=1)
    centre = corners.mean(axis=0)
    in_camera = cam_from_board[:3, :3] @ centre + cam_from_board[:3, 3]
    result.update(
        reprojection_rms_px=round(float(np.sqrt(np.mean(error**2))), 3),
        board_centre_in_camera_m=[round(float(x), 4) for x in in_camera],
        T_camera_board_table=extrinsics.pose_record(cam_from_board),
    )
    if image_size is not None:
        width, height = image_size
        outer_px = extrinsics.project(kmat, cam_from_board, _outer_pattern_corners(board))
        margins = np.concatenate(
            [
                outer_px[:, 0],
                (width - 1) - outer_px[:, 0],
                outer_px[:, 1],
                (height - 1) - outer_px[:, 1],
            ]
        )
        margin_px = float(np.min(margins))
        result.update(
            pattern_corners_px=[[round(float(u), 2), round(float(v), 2)] for u, v in outer_px],
            frame_margin_px=round(margin_px, 2),
            in_frame=bool(margin_px >= 0.0),
            whole_in_frame=bool(margin_px >= FRAME_MARGIN_PX),
        )
    if station_from_front is None:
        return result
    station_from_board = station_from_front @ cam_from_board
    centre_station = station_from_board[:3, :3] @ centre + station_from_board[:3, 3]
    tilt = math.degrees(math.acos(min(1.0, abs(float(station_from_board[2, 2])))))
    on_table = None  # judged only against a calibration; a nominal mount is too rough
    if source == "calibration":
        on_table = bool(tilt <= TABLE_TILT_DEG and abs(centre_station[2]) <= TABLE_HEIGHT_M)
    result.update(
        board_centre_station_m=[round(float(x), 4) for x in centre_station],
        board_tilt_deg=round(tilt, 2),
        on_table=on_table,
        plan_look_at=[round(float(centre_station[0]), 3), round(float(centre_station[1]), 3), 0.0],
    )
    return result
