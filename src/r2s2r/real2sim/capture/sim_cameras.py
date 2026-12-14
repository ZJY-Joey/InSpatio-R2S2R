"""Simulated station cameras for dry runs and tests (OpenCV imported lazily, to write PNGs).

A ``FrameSource`` (`r2s2r.real2sim.capture.capture`) whose images come from an injected renderer:
``render(role)`` returns the image the camera of that role would see now (for example the
calibration board seen from the simulated arms' poses). A request's frames are ready ``delay_s``
after it on the injected clock, as real cameras take a moment, and are all the same image: the
arm is at rest while they are taken.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

ROLES = ("front", "left", "right")


class SimCameras:
    def __init__(
        self,
        intrinsics: dict[str, dict],
        render: Callable[[str], object],
        clock: Callable[[], float],
        *,
        delay_s: float = 0.2,
    ):
        self._intrinsics = {role: dict(intrinsics[role]) for role in ROLES}
        self.render, self.clock, self.delay_s = render, clock, delay_s
        self._pending: tuple[Path, str, int, float] | None = None
        self.requests = 0

    def intrinsics(self) -> dict[str, dict]:
        return {role: dict(c) for role, c in self._intrinsics.items()}

    def request(self, folder: Path, label: str, samples: int) -> None:
        self._pending = (Path(folder), label, int(samples), self.clock() + self.delay_s)
        self.requests += 1

    def poll(self) -> dict | None:
        if self._pending is None or self.clock() < self._pending[3]:
            return None
        import cv2

        folder, label, samples, _ = self._pending
        self._pending = None
        frames = []
        for role in ROLES:
            image = self.render(role)
            (folder / label).mkdir(parents=True, exist_ok=True)
            for k in range(samples):
                rgb = f"{label}/{role}-{k:02d}-rgb.png"
                if not cv2.imwrite(str(folder / rgb), image):
                    return {"label": label, "error": f"could not write {rgb}"}
                frames.append(
                    {"camera": role, "sample": k, "rgb": rgb, "t": round(self.clock(), 6)}
                )
        return {"label": label, "frames": frames}
