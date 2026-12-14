"""Live view on the robot PC's own screen: the three camera views while an arm moves.

The camera process (`r2s2r.hardware.piper.direct.cameras`) sends MJPEG frames to a viewer
command; this module chooses that command: ``ffplay`` on the local X display, always on top,
closing when its input ends. It opens nothing itself.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

WIDTH_PX = 1800
FRAME_RATIO = 388 / 1440  # height / width of the camera mosaic


def local_display() -> tuple[str, str | None]:
    """The X display to draw on and its authority file: the environment's, else the first local
    display socket and the desktop session's authority file."""
    display = os.environ.get("DISPLAY")
    if not display:
        sockets = sorted(Path("/tmp/.X11-unix").glob("X*"))
        display = f":{sockets[0].name[1:]}" if sockets else ":0"
    authority = os.environ.get("XAUTHORITY")
    if not authority:
        for candidate in (
            Path(f"/run/user/{os.getuid()}/gdm/Xauthority"),
            Path.home() / ".Xauthority",
        ):
            if candidate.exists():
                authority = str(candidate)
                break
    return display, authority


def viewer_command(title: str, width: int = WIDTH_PX) -> tuple[list[str], dict[str, str]]:
    """``ffplay`` reading MJPEG on standard input, and its environment."""
    ffplay = shutil.which("ffplay")
    if ffplay is None:
        raise RuntimeError("ffplay is not installed: no live view")
    display, authority = local_display()
    env = {**os.environ, "DISPLAY": display}
    if authority:
        env["XAUTHORITY"] = authority
    height = round(width * FRAME_RATIO)
    argv = [
        ffplay,
        "-hide_banner",
        "-loglevel",
        "error",
        "-fflags",
        "nobuffer",
        "-flags",
        "low_delay",
        "-framedrop",
        "-probesize",
        "32",
        "-analyzeduration",
        "0",
        "-f",
        "mjpeg",
        "-framerate",
        "10",
        "-alwaysontop",
        "-left",
        "40",
        "-top",
        "60",
        "-x",
        str(width),
        "-y",
        str(height),
        "-window_title",
        title,
        "-autoexit",
        "pipe:0",
    ]
    return argv, env
