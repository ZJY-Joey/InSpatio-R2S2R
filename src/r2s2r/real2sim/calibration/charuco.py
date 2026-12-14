"""ChArUco corner observations of calibration recordings (OpenCV imported lazily).

One board or several lie flat on the table. Boards are told apart by their ArUco marker ids: a
board uses the ids ``first_marker_id`` onwards of its dictionary, and the boards of a set must
not share ids. A board set file (``r2s2r.charuco_board_set/v0``) names its boards; a single board
file (``r2s2r.charuco_board/v0``) is a set with the one board ``A``.

Every board has its own frame; corner coordinates follow OpenCV's ``CharucoBoard`` (z = 0 on the
board). A board printed a little stretched has squares of one length along its x axis and of
another along its y axis (``square_length_y_m``); detection does not mind, since a stretch is
part of the mapping from the board to the image, and the corners are placed where they were
printed. For every capture, the corners of every board are detected in each frame of the front
camera and of the moving arm's wrist camera; a corner kept for a view is the per-coordinate
median over the frames that saw it, if at least half of them did, and a board counts in a view
with ``MIN_CORNERS`` corners or more, unless the camera sees it more obliquely than
``MAX_INCIDENCE_DEG`` (a neighbouring board at the edge of a view: its corners are found poorly).
Writes the ``r2s2r.piper_charuco_observations/v1`` contract the solver reads; ``normalise``
reads the one-board ``v0`` files as well.

Detection is OpenCV's ``CharucoDetector`` with its marker refinement on (``REFINE_MARKERS``): a
marker the first pass did not read, because it is small in the image or washed out by glare, is
looked for again where the board's layout and the markers already found put it. Without it the
static front camera, at 640x480, reads a 36 mm board only in part beyond about 0.9 m.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from r2s2r.real2sim.calibration.recordings import load_recordings, sha256_file

OBSERVATIONS_SPEC = "r2s2r.piper_charuco_observations/v1"
OBSERVATIONS_V0 = "r2s2r.piper_charuco_observations/v0"  # one board: board, corner_ids, pixels
BOARD_SPEC = "r2s2r.charuco_board/v0"
BOARD_SET_SPEC = "r2s2r.charuco_board_set/v0"
SINGLE = "A"  # the name of the board of a single board file
MIN_CORNERS = 6  # a board with fewer corners in a view is not used
MAX_INCIDENCE_DEG = 65.0  # nor a board seen more obliquely than this (this module's choice)
REFINE_MARKERS = True  # OpenCV's tryRefineMarkers, with its default RefineParameters


@dataclass(frozen=True)
class Board:
    squares_x: int
    squares_y: int
    square_m: float  # length of a square along the board's x axis
    marker_m: float  # of a marker, along x
    dictionary: str
    first_marker_id: int = 0
    square_y_m: float | None = None  # length of a square along y, if a print is stretched

    @classmethod
    def from_record(cls, d: dict) -> Board:
        if d.get("type", "charuco") != "charuco" or float(d.get("thickness_m", 0.0)) != 0.0:
            raise ValueError("Only flat ChArUco boards (thickness 0) are supported")
        along_y = d.get("square_length_y_m")
        return cls(
            int(d["squares_x"]),
            int(d["squares_y"]),
            float(d["square_length_m"]),
            float(d["marker_length_m"]),
            str(d["dictionary"]),
            int(d.get("first_marker_id", 0)),
            None if along_y is None else float(along_y),
        )

    @classmethod
    def load(cls, path: str | Path) -> Board:
        return cls.from_record(json.loads(Path(path).read_text()))

    def record(self) -> dict:
        out = {
            "type": "charuco",
            "squares_x": self.squares_x,
            "squares_y": self.squares_y,
            "square_length_m": self.square_m,
            "marker_length_m": self.marker_m,
            "dictionary": self.dictionary,
            "first_marker_id": self.first_marker_id,
            "thickness_m": 0.0,
        }
        if self.square_y_m is not None:
            out["square_length_y_m"] = self.square_y_m
        return out

    @property
    def pitch(self) -> tuple[float, float]:
        """The length of a square along the board's x and y axes."""
        return self.square_m, self.square_m if self.square_y_m is None else self.square_y_m

    @property
    def markers(self) -> int:
        """How many ArUco markers the board carries (one in every white square)."""
        return (self.squares_x * self.squares_y) // 2

    def marker_ids(self) -> range:
        return range(self.first_marker_id, self.first_marker_id + self.markers)

    def corners(self) -> np.ndarray:
        """Corner positions (N, 3) in the board frame, by corner id (OpenCV's order)."""
        return self._grid(*self.pitch)

    def _grid(self, along_x: float, along_y: float) -> np.ndarray:
        nx, ny = self.squares_x - 1, self.squares_y - 1
        ids = np.arange(nx * ny)
        return np.column_stack(
            [(1 + ids % nx) * along_x, (1 + ids // nx) * along_y, np.zeros(len(ids))]
        )

    def cv_board(self):
        """OpenCV's board with this board's marker ids. Its squares are square, of the length
        along x: it serves to draw the board and to find it in images, not to place corners."""
        import cv2

        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        size = (self.squares_x, self.squares_y)
        if self.first_marker_id == 0:
            return cv2.aruco.CharucoBoard(size, self.square_m, self.marker_m, dictionary)
        ids = np.array(self.marker_ids(), np.int32)
        if ids[-1] >= len(dictionary.bytesList):
            raise ValueError(f"{self.dictionary} has no marker {ids[-1]}")
        return cv2.aruco.CharucoBoard(size, self.square_m, self.marker_m, dictionary, ids)

    def detector(self):
        """OpenCV's detector of this board, with marker refinement (``REFINE_MARKERS``)."""
        import cv2

        board = self.cv_board()
        if len(board.getIds()) != self.markers:
            raise RuntimeError("OpenCV's marker count differs from Board.markers")
        layout = self._grid(self.square_m, self.square_m)
        if not np.allclose(board.getChessboardCorners(), layout, atol=1e-9):
            raise RuntimeError("OpenCV's corner layout differs from Board.corners")
        params = cv2.aruco.CharucoParameters()
        params.tryRefineMarkers = REFINE_MARKERS
        return cv2.aruco.CharucoDetector(board, params)


@dataclass(frozen=True)
class BoardSet:
    """Named boards that can lie on the table together; the first one seen defines the world."""

    boards: dict[str, Board]

    def __post_init__(self) -> None:
        names = list(self.boards)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                x, y = self.boards[a], self.boards[b]
                same_markers = x.dictionary.rsplit("_", 1)[0] == y.dictionary.rsplit("_", 1)[0]
                if same_markers and set(x.marker_ids()) & set(y.marker_ids()):
                    raise ValueError(f"Boards {a} and {b} share marker ids")

    @classmethod
    def from_record(cls, d: dict) -> BoardSet:
        if d.get("spec") == BOARD_SET_SPEC:
            return cls({str(name): Board.from_record(b) for name, b in d["boards"].items()})
        return cls({SINGLE: Board.from_record(d)})

    @classmethod
    def load(cls, path: str | Path) -> BoardSet:
        return cls.from_record(json.loads(Path(path).read_text()))

    def record(self) -> dict:
        return {name: board.record() for name, board in self.boards.items()}

    def detectors(self) -> dict:
        return {name: board.detector() for name, board in self.boards.items()}


def detect(detector, image) -> tuple[np.ndarray, np.ndarray]:
    """Corner ids (N,) and pixels (N, 2) in one image (empty when none)."""
    corners, ids, _, _ = detector.detectBoard(image)
    if ids is None or len(ids) == 0:
        return np.zeros(0, int), np.zeros((0, 2))
    return ids.ravel().astype(int), corners.reshape(-1, 2).astype(float)


def view(find, images) -> dict:
    """Median corner pixels over the frames of one static view; ``find(image)`` gives the corner
    ids and pixels of one frame.

    A corner is kept when at least half of the frames saw it; ``jitter_px`` is the RMS distance
    of its per-frame detections from the median.
    """
    seen: dict[int, list[np.ndarray]] = {}
    for image in images:
        ids, px = find(image)
        for i, p in zip(ids, px, strict=True):
            seen.setdefault(int(i), []).append(p)
    need = max(1, (len(images) + 1) // 2)
    ids = sorted(i for i, ps in seen.items() if len(ps) >= need)
    found = [np.array(seen[i]) for i in ids]
    medians = [np.median(f, axis=0) for f in found]
    jitter = [
        float(np.sqrt(np.mean(np.sum((f - m) ** 2, axis=1))))
        for f, m in zip(found, medians, strict=True)
    ]
    return {
        "frames": len(images),
        "corner_ids": ids,
        "pixels": [[round(float(u), 4), round(float(v), 4)] for u, v in medians],
        "jitter_px": [round(j, 4) for j in jitter],
    }


def board_views(detectors: dict, images) -> dict[str, dict]:
    """``view`` of every board in the frames of one static view, by board name (every board,
    also those with few corners or none)."""
    found = [{name: detect(d, image) for name, d in detectors.items()} for image in images]
    frames = range(len(images))
    return {name: view(lambda k, name=name: found[k][name], frames) for name in detectors}


def incidence_deg(board: Board, kmat, ids, pixels) -> float:
    """How obliquely a camera sees a board: the angle between the board's normal and the line of
    sight to the middle of the corners seen (0: straight on), from those corners alone."""
    import cv2

    local = board.corners()[np.asarray(ids, int)]
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    flags = cv2.SOLVEPNP_IPPE  # planar points: the better of the two poses that fit them
    found, turn, shift = cv2.solvePnP(local, pixels, np.asarray(kmat, float), None, flags=flags)
    if not found:
        return 90.0
    rot = cv2.Rodrigues(turn)[0]
    middle = rot @ local.mean(axis=0) + shift.ravel()
    return math.degrees(math.acos(min(1.0, abs(rot[:, 2] @ middle) / np.linalg.norm(middle))))


def observe(folders, board_path, frames_per_view: int | None = None) -> dict:
    """Corner observations of every capture's front and moving-arm wrist views."""
    import cv2

    boards = BoardSet.load(board_path)
    detectors = boards.detectors()
    cameras, captures, provenance = load_recordings(folders)
    roots = {Path(f).name: Path(f) for f in folders}
    views, skipped, oblique = [], [], []
    for cap in captures:
        for role in ("front", cap.arm):
            paths = cap.frames.get(role, ())[:frames_per_view]
            if not paths:
                raise FileNotFoundError(f"{cap.session}/{cap.label} has no {role} frames")
            images = [
                cv2.imread(str(roots[cap.session] / "frames" / p), cv2.IMREAD_GRAYSCALE)
                for p in paths
            ]
            if any(img is None for img in images):
                raise FileNotFoundError(f"{cap.session}/{cap.label}: a {role} frame is missing")
            found = board_views(detectors, images)
            where = {"session": cap.session, "label": cap.label, "kind": cap.kind, "camera": role}
            corners = {}
            for name, v in found.items():
                if len(v["corner_ids"]) < MIN_CORNERS:
                    continue
                angle = incidence_deg(
                    boards.boards[name], cameras[role].K, v["corner_ids"], v["pixels"]
                )
                if angle > MAX_INCIDENCE_DEG:
                    seen = {"board": name, "corners": len(v["corner_ids"])}
                    oblique.append({**where, **seen, "incidence_deg": round(angle, 1)})
                    continue
                kept = {"ids": v["corner_ids"], "pixels": v["pixels"], "jitter_px": v["jitter_px"]}
                corners[name] = kept
            record = {
                "session": cap.session,
                "label": cap.label,
                "arm": cap.arm,
                "id": cap.id,
                "kind": cap.kind,
                "direction": cap.direction,
                "of": cap.of,
                "camera": role,
                "q_rad": list(cap.q_rad),
                "image": f"frames/{paths[0]}",
                "frames": len(images),
                "corners": corners,
            }
            if not corners:
                most = max(len(v["corner_ids"]) for v in found.values())
                skipped.append({**where, "corners": most})
                continue
            views.append(record)
    return {
        "spec": OBSERVATIONS_SPEC,
        "boards": boards.record(),
        "boards_sha256": sha256_file(Path(board_path)),
        "cameras": {role: cam.record() for role, cam in cameras.items()},
        "recordings": provenance,
        "min_corners": MIN_CORNERS,
        "max_incidence_deg": MAX_INCIDENCE_DEG,
        "refine_markers": REFINE_MARKERS,
        "views": views,
        "skipped": skipped,
        "oblique": oblique,
    }


def normalise(observations: dict) -> dict:
    """Observations in the current layout (``boards``, and ``corners`` by board in every view);
    a one-board ``v0`` file is read as its board ``A``."""
    spec = observations.get("spec")
    if spec == OBSERVATIONS_SPEC:
        return observations
    if spec != OBSERVATIONS_V0:
        raise ValueError(f"Not a {OBSERVATIONS_SPEC} file")
    old = ("corner_ids", "pixels", "jitter_px")
    views = [
        {
            **{k: x for k, x in v.items() if k not in old},
            "corners": {
                SINGLE: {"ids": v["corner_ids"], "pixels": v["pixels"], "jitter_px": v["jitter_px"]}
            },
        }
        for v in observations["views"]
    ]
    dropped = ("spec", "board", "board_sha256", "views")
    rest = {k: x for k, x in observations.items() if k not in dropped}
    return {
        **rest,
        "spec": OBSERVATIONS_SPEC,
        "boards": {SINGLE: observations["board"]},
        "boards_sha256": observations.get("board_sha256"),
        "views": views,
    }
