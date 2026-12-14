"""Calibration recordings written during a tour: every camera's frames at each capture stop.

A recording directory is the hand-off from the station to `r2s2r.real2sim.calibration`, which
reads it (`recordings.py` there states the format and checks it); anyone can write one, with or
without this runtime:

    session.json      {"spec": "r2s2r.piper_calibration_capture/v0", "cameras": {role: intrinsics}}
    captures.jsonl    one row per capture: label, arm, stop id, kind, joint angles, frames
    frames/<label>/<camera>-<k>-rgb.png

``CaptureSession`` writes it for `r2s2r.real2sim.capture.js_motion` (it is that module's
``Capturer``). Frames come from a ``FrameSource``: the station's cameras
(`r2s2r.hardware.piper.direct.cameras`) or simulated ones (`sim_cameras.py`). The intrinsics are
written exactly as the cameras report them (factory calibration); camera serial numbers are never
written. A capture row is written only once its frames are on disk and the executor found the arm
at rest throughout, so a stopped run still leaves a valid, shorter recording.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

RECORDING_SPEC = "r2s2r.piper_calibration_capture/v0"  # read by real2sim.calibration.recordings
ROLES = ("front", "left", "right")
INTRINSIC_KEYS = ("width", "height", "K", "D", "distortion")


class FrameSource(Protocol):
    """Cameras that save frames on request without blocking the caller."""

    def intrinsics(self) -> dict[str, dict]:
        """Per camera role: width, height, K, D and distortion (model name) as reported."""

    def request(self, folder: Path, label: str, samples: int) -> None:
        """Start saving the next ``samples`` frames of every camera as
        ``folder/<label>/<camera>-<k>-rgb.png``; returns at once."""

    def poll(self) -> dict | None:
        """None while a request is in progress; then ``{"label", "frames": [{"camera", "sample",
        "rgb", "t"}]}`` (``rgb`` relative to ``folder``) or ``{"label", "error"}``."""


def camera_record(intrinsics: dict) -> dict:
    """The recording's entry for one camera: its factory intrinsics and nothing else."""
    c = dict(intrinsics)
    if "distortion" not in c and "model" in c:
        c["distortion"] = c["model"]
    missing = [k for k in INTRINSIC_KEYS if k not in c]
    if missing:
        raise ValueError(f"Camera intrinsics without {missing}")
    k = [[float(x) for x in row] for row in c["K"]]
    if len(k) != 3 or any(len(row) != 3 for row in k):
        raise ValueError("K must be 3x3")
    return {
        "width": int(c["width"]),
        "height": int(c["height"]),
        "K": k,
        "D": [float(x) for x in c["D"]],
        "distortion": str(c["distortion"]),
        "source": "device factory calibration, as reported by the camera",
    }


class CaptureSession:
    """Writes one recording directory, capture by capture."""

    def __init__(
        self,
        folder: str | Path,
        source: FrameSource,
        *,
        samples: int = 6,
        notes: dict | None = None,
    ):
        if not 1 <= samples <= 30:
            raise ValueError("Frames per capture must be between 1 and 30")
        cameras = source.intrinsics()
        missing = [role for role in ROLES if role not in cameras]
        if missing:
            raise ValueError(f"No intrinsics for the cameras {missing}")
        records = {role: camera_record(cameras[role]) for role in ROLES}
        self.folder, self.source, self.samples = Path(folder), source, samples
        self.folder.mkdir(parents=True, exist_ok=False)
        (self.folder / "frames").mkdir()
        session = {
            "spec": RECORDING_SPEC,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cameras": records,
            "frames_per_capture": samples,
            **(notes or {}),
        }
        (self.folder / "session.json").write_text(json.dumps(session, indent=2))
        (self.folder / "captures.jsonl").touch()
        self.taken: list[dict] = []
        self.skipped: list[dict] = []
        self.retried: list[dict] = []
        self.pending: str | None = None
        self.count = 0

    def begin(self, side: str, stop: dict) -> str:
        self.count += 1
        label = f"{self.count:03d}-{stop['id']}"
        self.pending = label
        self.source.request(self.folder / "frames", label, self.samples)
        return label

    def poll(self) -> dict | None:
        """The pending capture's frames or error; replies to earlier, abandoned requests are
        dropped (a source error without a label applies to the pending one)."""
        while True:
            reply = self.source.poll()
            if reply is None or reply.get("label") in (self.pending, None):
                return reply

    def commit(self, label: str, side: str, stop: dict, q, frames, extra: dict) -> dict:
        if label != self.pending:
            raise RuntimeError(f"Capture {label} is not the pending one")
        roles = {f["camera"] for f in frames}
        if not set(ROLES) <= roles:
            raise ValueError(f"Capture {label} lacks frames of {sorted(set(ROLES) - roles)}")
        row = {
            "label": label,
            "arm": side,
            "id": stop["id"],
            "kind": stop["capture"],
            "q_rad": [round(float(x), 9) for x in q],
            "frames": frames,
            **extra,
        }
        with (self.folder / "captures.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        self.taken.append({"label": label, "arm": side, "kind": stop["capture"]})
        self.pending = None
        return row

    def discard(self, label: str | None, stop: dict, reason: str, again: bool = False) -> None:
        """A capture that is not recorded; frames already saved for it are moved out of
        ``frames/`` into ``frames_discarded/`` so ``frames/`` holds only committed captures.
        ``again``: the stop is tried once more, so it does not count as skipped."""
        if label is not None:
            saved = self.folder / "frames" / label
            if saved.exists():
                quarantine = self.folder / "frames_discarded"
                quarantine.mkdir(exist_ok=True)
                shutil.move(str(saved), str(quarantine / label))
        entry = {"label": label, "id": stop.get("id"), "reason": reason}
        (self.retried if again else self.skipped).append(entry)
        if label == self.pending:
            self.pending = None

    def summary(self) -> dict:
        counts = Counter((c["arm"], c["kind"]) for c in self.taken)
        by_arm: dict = {}
        for (arm, kind), n in sorted(counts.items()):
            by_arm.setdefault(arm, {})[kind] = n
        return {
            "folder": str(self.folder),
            "captures": len(self.taken),
            "by_arm": by_arm,
            "skipped": self.skipped,
            "retried": self.retried,
        }
