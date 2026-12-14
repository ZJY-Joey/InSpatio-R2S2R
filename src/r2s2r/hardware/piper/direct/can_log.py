"""Independent CAN bus log of a run: commands and feedback with kernel receive timestamps.

A child process listens on raw CAN sockets (it never sends). Each socket asks for a deep receive
queue (``RECEIVE_BUFFER_BYTES``, capped by ``net.core.rmem_max``), kernel filters keep only the
PiPER command frames (0x150-0x15F) and feedback frames (0x2A0-0x2AF), and the kernel's count of
frames dropped for a full queue (SO_RXQ_OVFL) is recorded rather than ending the log.

Records are fixed-size little-endian ``FRAME`` structs in ``can_frames.bin``: receive time (s),
channel index, CAN id, data length and eight data bytes. ``can_log.json`` summarises the log.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import select
import socket
import struct
import time
from pathlib import Path

RECEIVE_BUFFER_BYTES = 4 * 1024 * 1024
FRAME = struct.Struct("<dBIB8s")
_CAN_FRAME = struct.Struct("=IB3x8s")
_SO_TIMESTAMPNS, _SO_RXQ_OVFL = 35, 40  # Linux socket options
FILTERS = ((0x150, 0x7F0), (0x2A0, 0x7F0))


def _record(channels, folder, stop, ready) -> None:
    summary = {
        "channels": list(channels),
        "frames": [0] * len(channels),
        "dropped": 0,
        "receive_buffer_bytes": [],
        "error": None,
    }
    out = Path(folder)
    try:
        with contextlib.ExitStack() as stack:
            socks = {}
            for k, name in enumerate(channels):
                s = stack.enter_context(
                    socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
                )
                s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, RECEIVE_BUFFER_BYTES)
                summary["receive_buffer_bytes"].append(
                    s.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
                )
                s.setsockopt(socket.SOL_SOCKET, _SO_TIMESTAMPNS, 1)
                s.setsockopt(socket.SOL_SOCKET, _SO_RXQ_OVFL, 1)
                packed = b"".join(struct.pack("=II", i, m) for i, m in FILTERS)
                s.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, packed)
                s.bind((name,))
                s.setblocking(False)
                socks[s] = k
            frames = stack.enter_context((out / "can_frames.bin").open("wb"))
            last_drop = dict.fromkeys(socks, 0)
            ready.set()
            while not stop.is_set():
                for s in select.select(list(socks), [], [], 0.05)[0]:
                    data, ancillary, _, _ = s.recvmsg(_CAN_FRAME.size, 128)
                    cid, dlc, payload = _CAN_FRAME.unpack(data)
                    t = None
                    for level, kind, value in ancillary:
                        if level == socket.SOL_SOCKET and kind == _SO_TIMESTAMPNS:
                            sec, nsec = struct.unpack_from("@ll", value)
                            t = sec + nsec * 1e-9
                        elif level == socket.SOL_SOCKET and kind == _SO_RXQ_OVFL:
                            count = struct.unpack_from("=I", value)[0]
                            summary["dropped"] += max(0, count - last_drop[s])
                            last_drop[s] = count
                    frames.write(
                        FRAME.pack(
                            t if t is not None else time.time(),
                            socks[s],
                            cid & 0x1FFFFFFF,
                            dlc,
                            payload,
                        )
                    )
                    summary["frames"][socks[s]] += 1
    except Exception as exc:
        summary["error"] = repr(exc)
    finally:
        ready.set()
        (out / "can_log.json").write_text(json.dumps(summary, indent=2))


class CanLog:
    def __init__(self, channels, folder: Path):
        self.channels, self.folder = list(channels), Path(folder)
        ctx = multiprocessing.get_context("spawn")
        self._stop, self._ready = ctx.Event(), ctx.Event()
        self._proc = ctx.Process(
            target=_record,
            args=(self.channels, str(self.folder), self._stop, self._ready),
            daemon=True,
        )

    def start(self, timeout: float = 10.0) -> None:
        self._proc.start()
        if not self._ready.wait(timeout):
            raise TimeoutError("The CAN log did not start")

    def stop(self) -> dict:
        self._stop.set()
        self._proc.join(timeout=10.0)
        if self._proc.is_alive():
            self._proc.terminate()
        path = self.folder / "can_log.json"
        summary = json.loads(path.read_text()) if path.exists() else {"error": "no summary"}
        summary["complete"] = summary.get("error") is None and summary.get("dropped", 1) == 0
        return summary
