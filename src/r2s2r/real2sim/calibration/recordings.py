"""Calibration recordings of a dual-arm station: the disk format, read and checked.

This module defines the recording format (``r2s2r.piper_calibration_capture/v0``). The station
runtime writes it (`r2s2r.real2sim.capture.capture`), but any capture that follows it (teach mode,
teleoperation, another controller) can be calibrated with `r2s2r piper observe` and ``solve``.
Only these three entries of a recording directory are read:

``session.json``
    ``{"spec": "r2s2r.piper_calibration_capture/v0", "cameras": {role: camera}}`` with a camera for
    each role ``front``, ``left``, ``right`` (the static camera and the two wrist cameras):
    ``width``, ``height`` (pixels), ``K`` (3x3) and ``D`` (distortion coefficients) as the device
    reports them (factory calibration, kept exactly as recorded; nothing here estimates or
    changes them), and ``distortion`` (the model's name). ``spec`` may be missing (older
    recordings); other keys are ignored. The solver needs ``D`` all zero.
``captures.jsonl``
    One JSON object per line, one per capture: the arm stood still at a pose and every camera
    took frames. ``label`` (unique in the recording), ``arm`` (``left`` or ``right``: the arm
    that moved there; the other one is parked), ``id`` (the stop), ``kind`` (below), ``q_rad``
    (the arm's measured joint angles in radians, base joint first, as many as the movable joints
    of its URDF from the base link to the wrist camera, and the same number in every capture of
    an arm) and ``frames``: ``[{"camera": role, "sample": k, "rgb": path}]`` with paths relative
    to ``frames/``, at least one of the front camera and one of the moving arm's wrist camera
    (several samples of a camera are combined per corner). Repeat captures may add ``of`` (the
    stop repeated) and ``direction`` (``+`` or ``-``, the side it was approached from). Other
    keys are ignored.
``frames/``
    The images, any format OpenCV reads (the runtime writes PNG).

Capture kinds: ``skeleton`` and ``fit`` captures are fitted; ``holdout`` captures only evaluate
(never fitted, never used to choose a model); ``repeat`` captures (arrivals at one pose) only
measure noise.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

RECORDING_SPEC = "r2s2r.piper_calibration_capture/v0"
ROLES = ("front", "left", "right")
ARMS = ("left", "right")
KINDS = ("skeleton", "fit", "holdout", "repeat")
FIT_KINDS = ("skeleton", "fit")


@dataclass(frozen=True)
class CameraModel:
    """Factory intrinsics of one camera exactly as its recording states them."""

    role: str
    width: int
    height: int
    K: tuple[tuple[float, ...], ...]
    D: tuple[float, ...]
    distortion: str

    def record(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "K": [list(r) for r in self.K],
            "D": list(self.D),
            "distortion": self.distortion,
            "source": "device factory calibration, passed through unchanged",
        }


@dataclass(frozen=True)
class Capture:
    """One stop: the arm that moved there, its measured joint angles and the frames taken."""

    session: str
    label: str
    arm: str
    id: str
    kind: str
    q_rad: tuple[float, ...]
    frames: dict[str, tuple[str, ...]] = field(default_factory=dict)  # role -> rgb paths
    direction: str | None = None
    of: str | None = None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_recording(folder: str | Path) -> tuple[dict[str, CameraModel], list[Capture], dict]:
    """Cameras, captures and provenance of one recording directory."""
    folder = Path(folder)
    session_path, captures_path = folder / "session.json", folder / "captures.jsonl"
    session = json.loads(session_path.read_text())
    if session.get("spec", RECORDING_SPEC) != RECORDING_SPEC:
        raise ValueError(f"{folder}: not a {RECORDING_SPEC} recording")
    cameras = {}
    for role in ROLES:
        c = session["cameras"][role]
        kmat = tuple(tuple(float(x) for x in row) for row in c["K"])
        if len(kmat) != 3 or any(len(r) != 3 for r in kmat):
            raise ValueError(f"{folder}: {role} K is not 3x3")
        cameras[role] = CameraModel(
            role,
            int(c["width"]),
            int(c["height"]),
            kmat,
            tuple(float(x) for x in c["D"]),
            str(c["distortion"]),
        )
    captures = []
    dof: dict[str, int] = {}
    for line in captures_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        q = tuple(float(x) for x in row["q_rad"])
        if row["arm"] not in ARMS or row["kind"] not in KINDS:
            raise ValueError(f"{folder}: {row.get('label')} has an unknown arm or kind")
        if not q or dof.setdefault(row["arm"], len(q)) != len(q) or not all(map(math.isfinite, q)):
            raise ValueError(f"{folder}: {row.get('label')} has invalid joint angles")
        frames: dict[str, list[str]] = {}
        for f in sorted(row["frames"], key=lambda f: (f["camera"], f["sample"])):
            frames.setdefault(f["camera"], []).append(f["rgb"])
        captures.append(
            Capture(
                folder.name,
                row["label"],
                row["arm"],
                row["id"],
                row["kind"],
                q,
                {k: tuple(v) for k, v in frames.items()},
                row.get("direction"),
                row.get("of"),
            )
        )
    provenance = {
        "path": str(folder),
        "session_sha256": sha256_file(session_path),
        "captures_sha256": sha256_file(captures_path),
        "captures": len(captures),
    }
    return cameras, captures, provenance


def load_recordings(folders) -> tuple[dict[str, CameraModel], list[Capture], list[dict]]:
    """Several recordings of one station; every camera's intrinsics must agree across them."""
    cameras: dict[str, CameraModel] = {}
    captures, provenance = [], []
    for folder in folders:
        cams, caps, prov = load_recording(folder)
        for role, cam in cams.items():
            if role in cameras and cameras[role] != cam:
                raise ValueError(f"{folder}: {role} intrinsics differ from an earlier recording")
            cameras.setdefault(role, cam)
        captures += caps
        provenance.append(prov)
    labels = [(c.session, c.label) for c in captures]
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate capture labels")
    return cameras, captures, provenance
