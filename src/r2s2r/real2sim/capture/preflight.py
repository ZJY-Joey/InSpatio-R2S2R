"""Read-only checks of the robot PC before an arm may move.

Nothing here opens a CAN socket, a camera or the arm. A run refuses to move when another program
holds the CAN interfaces or the cameras (for example a ROS bridge), when a transmit queue is too
short for the stream's bursts, or when the GPU runs a simulator job (Isaac). The operator may
allow light simulator jobs (``allow_light_sim_jobs``): they are then only warnings while the GPU
stays below ``HEAVY_GPU_UTILIZATION`` and the load average below ``BUSY_CPU_FRACTION`` of the
CPUs, and still refuse a busier host. A calibration run does not use the GPU; a stalled control
loop still stops the run and holds the arm. GPU utilisation and CPU load are reported as
warnings.

The names of CAN interfaces (``can0``, ``can1``, ...) follow the order in which their adapters
were attached, so they can change when the PC restarts: the name that was the left arm may then
be another arm. An arm is therefore best bound by the USB serial of its CAN adapter
(``resolve_channels``), which stays with the adapter.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

# The ROS 2 station node and its camera publisher hold the CAN interfaces and the cameras
# (src/r2s2r/hardware/piper/ros2/; older checkouts ran them from other module paths).
BLOCKING_PROGRAMS = ("piper_ros2_bridge", "piper.ros2.node", "piper.ros2.cameras")
HEAVY_GPU_PROGRAMS = ("isaac", "kit", "omni")
MIN_TX_QUEUE = 32
HEAVY_GPU_UTILIZATION = 50  # percent
BUSY_CPU_FRACTION = 0.8  # one-minute load average per CPU


def _processes() -> list[tuple[int, str]]:
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (
                (entry / "cmdline")
                .read_bytes()
                .replace(b"\0", b" ")
                .decode(errors="replace")
                .strip()
            )
        except OSError:
            continue
        if cmd:
            out.append((int(entry.name), cmd))
    return out


def blocking_programs(processes=None) -> list[str]:
    processes = _processes() if processes is None else processes
    return [
        f"{pid}: {cmd[:120]}" for pid, cmd in processes if any(p in cmd for p in BLOCKING_PROGRAMS)
    ]


def camera_users(proc: Path = Path("/proc")) -> list[int]:
    """Processes, other than this one, with a video device open."""
    users = set()
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            for fd in (entry / "fd").iterdir():
                if str(fd.readlink()).startswith("/dev/video"):
                    users.add(int(entry.name))
                    break
        except OSError:
            continue
    return sorted(users)


def can_receivers(channels, text: str | None = None) -> list[str]:
    """Lines of /proc/net/can/rcvlist_all registering a receiver on one of ``channels``."""
    if text is None:
        try:
            text = Path("/proc/net/can/rcvlist_all").read_text()
        except OSError:
            return []
    found = []
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0] in channels and "no entry" not in line:
            found.append(line.strip())
    return found


def can_adapters(root: Path = Path("/sys/class/net")) -> dict[str, str]:
    """The USB serial of the adapter behind every CAN interface that has one, by interface."""
    found = {}
    for entry in sorted(root.iterdir()):
        try:
            if (entry / "type").read_text().strip() != "280":  # ARPHRD_CAN
                continue
            serial = ((entry / "device").resolve().parent / "serial").read_text().strip()
        except OSError:
            continue
        if serial:
            found[entry.name] = serial
    return found


def resolve_channels(arms: dict, adapters: dict[str, str] | None = None) -> dict[str, dict]:
    """The CAN interface of every arm of the station bindings, with its adapter's USB serial.

    An arm bound by ``usb_serial`` gets the interface that adapter has now. An arm bound by
    ``channel`` (or ``interface``) alone keeps that name, whatever is behind it. With both, the
    named interface must be that adapter's: a restart that renamed the interfaces is refused.
    """
    adapters = can_adapters() if adapters is None else adapters
    out = {}
    for side, arm in arms.items():
        channel, serial = arm.get("channel") or arm.get("interface"), arm.get("usb_serial")
        if serial is not None:
            now = [name for name, found in adapters.items() if found == serial]
            if len(now) != 1:
                raise ValueError(
                    f"{side} arm: {len(now)} CAN adapters with the USB serial of its bindings "
                    f"are attached ({sorted(adapters)} are)"
                )
            if channel is not None and channel != now[0]:
                raise ValueError(
                    f"{side} arm: its adapter is {now[0]} now, not {channel}; interface names "
                    "change when the PC restarts"
                )
            channel = now[0]
        if channel is None:
            raise ValueError(f"{side} arm: the bindings need its usb_serial or its channel")
        out[side] = {"channel": channel, "usb_serial": adapters.get(channel)}
    if len({a["channel"] for a in out.values()}) != len(out):
        raise ValueError(f"Two arms on one CAN interface: {out}")
    return out


def tx_queue_len(channel: str) -> int | None:
    try:
        return int(Path(f"/sys/class/net/{channel}/tx_queue_len").read_text())
    except (OSError, ValueError):
        return None


def gpu_jobs() -> dict:
    """GPU utilisation and compute processes (empty when nvidia-smi is missing)."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return {"available": False}

    def query(args):
        result = subprocess.run(
            [smi, *args, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]

    utilization = [
        int(x.split(",")[0])
        for x in query(["--query-gpu=utilization.gpu"])
        if x.split(",")[0].strip().isdigit()
    ]
    apps = query(["--query-compute-apps=pid,process_name,used_memory"])
    return {"available": True, "utilization": utilization, "apps": apps}


def simulator_load(
    gpu: dict, load: float, cpus: int, allow_light: bool = False
) -> tuple[list[str], list[str]]:
    """Problems and warnings from simulator jobs on the GPU and the host's load: any simulator
    job is a problem unless ``allow_light``; then only on a busy GPU or a busy host."""
    problems, warnings = [], []
    busy_gpu = any(u >= HEAVY_GPU_UTILIZATION for u in gpu.get("utilization", []))
    busy_cpu = load >= BUSY_CPU_FRACTION * cpus
    sims = [a for a in gpu.get("apps", []) if any(p in a.lower() for p in HEAVY_GPU_PROGRAMS)]
    if sims and not allow_light:
        problems.append(f"simulator jobs on the GPU: {sims}")
    elif sims and (busy_gpu or busy_cpu):
        problems.append(f"simulator jobs on a busy host: {sims}")
    elif sims:
        warnings.append(f"light simulator jobs on the GPU, allowed by the operator: {sims}")
    if busy_gpu:
        warnings.append(f"GPU utilisation {gpu['utilization']} %")
    if busy_cpu:
        warnings.append(f"CPU load {load:.1f} on {cpus} CPUs")
    return problems, warnings


def preflight(channels, allow_light_sim_jobs: bool = False) -> dict:
    """Read-only station check; ``ok`` is False with the reasons in ``problems``."""
    problems = []
    blocking = blocking_programs()
    if blocking:
        problems.append(f"programs that use the arms are running: {blocking}")
    cams = camera_users()
    if cams:
        problems.append(f"processes hold a camera: {cams}")
    receivers = can_receivers(channels)
    if receivers:
        problems.append(f"CAN receivers already open on {list(channels)}: {receivers[:4]}")
    queues = {c: tx_queue_len(c) for c in channels}
    for c, n in queues.items():
        if n is None or n < MIN_TX_QUEUE:
            problems.append(f"{c} transmit queue {n} < {MIN_TX_QUEUE}")
    gpu = gpu_jobs()
    load, cpus = os.getloadavg(), os.cpu_count() or 1
    sim_problems, warnings = simulator_load(gpu, load[0], cpus, allow_light_sim_jobs)
    problems += sim_problems
    try:
        rmem_max = int(Path("/proc/sys/net/core/rmem_max").read_text())
    except (OSError, ValueError):
        rmem_max = None
    return {
        "ok": not problems,
        "problems": problems,
        "warnings": warnings,
        "tx_queue_len": queues,
        "rmem_max": rmem_max,
        "gpu": gpu,
        "load_average": list(load),
        "cpus": cpus,
        "allow_light_sim_jobs": allow_light_sim_jobs,
    }
