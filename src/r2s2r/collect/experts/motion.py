"""Join several joint paths into one smooth motion: no stop between segments, smooth speed
transitions, zero speed only at the start and end of the whole motion.

Each segment is a dense joint path (progress 0 to 1). Each moves at its own constant speed, with
smooth acceleration and deceleration over ramp_s seconds at its ends;
the acceleration of a segment overlaps in time with the deceleration of the previous one and their
displacements add, so the speed never drops to zero at a junction:
- the velocity is a weighted sum of the two segment velocities, the weight moving smoothly from the
  first to the second, and no joint is faster than either segment allows;
- outside the overlap window the joints are exactly on the later segment's own path, so straight
  approaches and straight lowerings end straight and reach their end exactly;
- acceleration is continuous (the speed profile is a smoothstep).
Depends only on numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Segment:
    path: np.ndarray  # (M, n) dense joint path; row 0 is the start, the last row the end
    speed: float  # progress per second (constant part), from path_speed() and the speed limits
    name: str = ""  # phase name, saved with the data


def path_speed(
    path: np.ndarray,
    joint_speed: float,
    tcp_length_m: float = 0.0,
    tcp_speed: float = np.inf,
    turn_rad: float = 0.0,
    turn_speed: float = np.inf,
) -> float:
    """The constant progress speed (per second) this segment allows: the fastest joint stays within
    joint_speed and the TCP translation and rotation within their limits."""
    progress = np.linspace(0.0, 1.0, len(path))
    slope = np.abs(np.diff(path, axis=0)).max(1) / np.diff(
        progress
    )  # largest joint change per unit progress
    limits = [joint_speed / max(float(slope.max()), 1e-9)]
    if tcp_length_m > 0:
        limits.append(tcp_speed / tcp_length_m)
    if turn_rad > 0:
        limits.append(turn_speed / turn_rad)
    return float(min(limits))


def _progress(tau: np.ndarray, speed: float, ramp: float, duration: float) -> np.ndarray:
    """Progress profile with constant speed `speed` and smoothstep ramps of `ramp` seconds at both
    ends; duration = 1/speed + ramp."""
    tau = np.clip(tau, 0.0, duration)
    up = tau / ramp
    down = (duration - tau) / ramp
    p = np.where(
        tau < ramp, speed * ramp * (up**3 - up**4 / 2), speed * ramp / 2 + speed * (tau - ramp)
    )
    return np.where(tau > duration - ramp, 1.0 - speed * ramp * (down**3 - down**4 / 2), p)


def blend(
    segments: list[Segment], dt: float, ramp_s: float = 0.3
) -> tuple[np.ndarray, list[str], list[float]]:
    """Returns (joint targets per row, phase name per row, end time of each segment). The first row
    is the target dt after the start; the last row is exactly the end."""
    starts, durations, speeds = [], [], []
    t = 0.0
    for segment in segments:
        speed = min(segment.speed, 1.0 / ramp_s)  # very short segment: no constant part, only ramps
        duration = 1.0 / speed + ramp_s
        starts.append(t)
        durations.append(duration)
        speeds.append(speed)
        t += duration - ramp_s  # the next segment's acceleration overlaps this one's deceleration
    total = starts[-1] + durations[-1]
    rows = max(1, int(np.ceil(total / dt - 1e-9)))
    times = np.minimum(np.arange(1, rows + 1) * dt, total)
    q = np.repeat(segments[0].path[:1], rows, axis=0).astype(float)
    for segment, start, duration, speed in zip(segments, starts, durations, speeds, strict=False):
        p = _progress(times - start, speed, ramp_s, duration)
        grid = np.linspace(0.0, 1.0, len(segment.path))
        for joint in range(segment.path.shape[1]):
            q[:, joint] += np.interp(p, grid, segment.path[:, joint]) - segment.path[0, joint]
    phases = []
    for time in times:
        index = max(i for i, s in enumerate(starts) if s <= time - 1e-9) if time > 0 else 0
        phases.append(segments[index].name)
    ends = [s + d for s, d in zip(starts, durations, strict=False)]
    return q, phases, ends


def joint_path(q_from, q_to, samples: int = 60) -> np.ndarray:
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    return q_from + (q_to - q_from) * np.linspace(0.0, 1.0, samples)[:, None]
