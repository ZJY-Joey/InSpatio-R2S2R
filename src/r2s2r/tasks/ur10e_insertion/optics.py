"""Standalone simulation RGB transform. Inputs are a profile, RGB8 image and seed only."""

import json
from pathlib import Path

import numpy as np


class Camera:
    def __init__(self, profile):
        p = self.profile = (
            profile if isinstance(profile, dict) else json.loads(Path(profile).read_text())
        )
        self.offset = np.array(p["tone_delta_LUT_rgb"], "f").reshape(256, 1, 3)
        self.mix = np.array(p["chroma_delta_matrix"], "f")
        self.profile_field = p.get("illumination_poly", [0.0, 0.0, 0.0])
        self.field = np.clip(
            np.polyval(self.profile_field, np.linspace(-1, 1, 480)), -21, 13
        ).astype("f")[:, None]
        self.taper = np.interp(
            np.arange(256), [0, 45, 110, 145, 255], [0, 0.15, 1.0, 1.0, 0]
        ).astype("f")
        self.k = float(p["detail_gain"])
        self.color = np.array(p["noise"]["root"], "f")
        self.scale = np.array(p["noise"]["scale_LUT"], "f")
        self.taps = np.array(p["noise"]["taps"], "f")

    def clear(self, rgb):
        import cv2 as cv

        assert rgb.ndim == 3 and rgb.shape[-1] == 3 and rgb.dtype == np.uint8
        y = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        y3 = cv.merge([y, y, y])
        delta = cv.LUT(y3, self.offset)
        x = cv.transform(rgb.astype("f"), self.mix + np.eye(3, dtype="f")) + delta
        if any(self.profile_field):
            delta_y = cv.LUT(y, self.taper) * self.field
            x += cv.merge([delta_y] * 3)
        if self.k:
            soft = cv.GaussianBlur(x, (5, 5), 0.85)
            x = cv.addWeighted(x, 1.0 + self.k, soft, -self.k, 0)
        return np.clip(np.rint(x), 0, 255).astype("uint8")

    def sensor(self, clean, seed):
        import cv2 as cv

        y = cv.cvtColor(clean, cv.COLOR_RGB2GRAY)
        sr = cv.LUT(y, self.scale)
        noise = np.random.default_rng(seed).standard_normal(clean.shape, dtype=np.float32)
        noise = cv.transform(noise, self.color)
        bands = []
        for band, a in zip(cv.split(noise), self.taps, strict=True):
            f = np.array([a, 1, a], "f") / np.sqrt(1.0 + 2.0 * a * a)
            bands.append(cv.sepFilter2D(band, -1, f, f))
        n = cv.merge(bands)
        return cv.add(clean, cv.multiply(n, cv.merge([sr, sr, sr])), dtype=cv.CV_8U)

    def __call__(self, rgb, seed):
        return self.sensor(self.clear(rgb), seed)
