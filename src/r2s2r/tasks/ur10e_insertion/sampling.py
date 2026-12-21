"""Deterministic joint XY/yaw samples. Angles measured from +Y, modulo 180 deg."""

import numpy as np


def pick(k, config, priors):
    if k < 0 or len(config["bands"]) != 4:
        raise ValueError("Expected a nonnegative index and three X bands")
    band = k % 3
    lo, hi = config["bands"][band : band + 2]
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], int(k)]))
    samples = [
        r
        for r in priors
        if lo - config["jitter_mm_deg"][0] <= r["x_mm"] < hi + config["jitter_mm_deg"][0]
    ]
    if not samples:
        raise ValueError(f"No training poses in X band {band}")
    for trial in range(500):
        a = samples[int(rng.integers(len(samples)))]
        delta = rng.uniform(-1.0, 1.0, 3) * config["jitter_mm_deg"]
        v = np.array([a["x_mm"], a["y_mm"], a["yaw_from_y_deg"]]) + delta
        x, y, yaw = v
        if not lo <= x < hi or not all(
            mn <= u <= mx for u, (mn, mx) in zip(v, config["window"], strict=True)
        ):
            continue
        b = np.deg2rad(yaw)
        ex = abs(12.15 * np.cos(b)) + abs(14.85 * np.sin(b))
        if x + ex > 1027:
            continue
        return {
            "id": f"p{k:04d}",
            "seed": config["seed"],
            "index": k,
            "band": band,
            "trial": trial,
            "source_train": a["id"],
            "delta": delta.tolist(),
            "x_mm": x,
            "y_mm": y,
            "yaw_from_y_deg": yaw,
        }
    raise RuntimeError("No candidate after 500 trials")
