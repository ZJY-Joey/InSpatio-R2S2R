"""Colour management and bounded relative shading estimates for annotated JPEG carton faces."""

from __future__ import annotations

import hashlib
import io

import numpy as np


def read_srgb_jpeg(path, bgr):
    """Convert the already oriented RGB camera samples using the embedded ICC profile."""
    from PIL import Image, ImageCms

    with Image.open(path) as photo:
        if photo.format != "JPEG" or photo.mode != "RGB":
            raise ValueError(f"expected an RGB JPEG for material estimation: {path.name}")
        icc = photo.info.get("icc_profile")
    if not icc:
        return bgr, {
            "input_profile": "assumed sRGB (untagged)",
            "icc_sha256": None,
            "output_profile": "sRGB",
        }

    profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    converted = ImageCms.profileToProfile(
        Image.fromarray(bgr[:, :, ::-1]),
        profile,
        ImageCms.createProfile("sRGB"),
        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
        outputMode="RGB",
    )
    return np.asarray(converted)[:, :, ::-1].copy(), {
        "input_profile": ImageCms.getProfileDescription(profile).strip(),
        "icc_sha256": hashlib.sha256(icc).hexdigest(),
        "output_profile": "sRGB",
        "intent": "relative_colorimetric",
        "littlecms_version": ImageCms.core.littlecms_version,
    }


def _linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def _encoded(linear):
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def _surround_samples(image, quad, horizontal):
    """Four parallel strips on the explicitly identified common surface outside the face."""
    import cv2

    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    to_image = cv2.getPerspectiveTransform(unit, np.asarray(quad, np.float32))
    along = (np.arange(24 * 12) + 0.5) / (24 * 12)
    centers = (-0.35, 1.35, -0.70, 1.70)
    strips = []
    polygons = []
    for center in centers:
        u, v = np.meshgrid(along, np.linspace(center - 0.09, center + 0.09, 11))
        uv = np.stack((u, v) if horizontal else (v, u), axis=-1).astype(np.float32)
        xy = cv2.perspectiveTransform(uv, to_image)
        polygons.append(xy[[0, 0, -1, -1], [0, -1, -1, 0]].tolist())
        if np.any(xy < 0) or np.any(xy >= np.array(image.shape[1::-1]) - 1):
            return None, polygons
        pixels = cv2.remap(image, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)
        luminance = _linear(pixels.astype(float) / 255) @ [0.0722, 0.7152, 0.2126]
        strips.append(np.median(luminance.reshape(11, 24, 12), axis=(0, 2)))
    return np.asarray(strips), polygons


def _slope(x, y):
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    take = dx > 0.2
    return float(np.median(dy[take] / dx[take]))


def _scatter(values):
    return np.mean(np.abs(values - np.median(values)))


def _estimate(stations):
    # Fit the two inner strips. Both untouched outer strips must also become flatter.
    x = (np.arange(24) + 0.5) / 24 - 0.5
    if np.any(stations <= 0.01) or np.any(stations >= 0.97):
        return 0.0, {"decision": "reference_outside_usable_range"}
    logs = np.log2(stations)
    slopes = [_slope(x, row) for row in logs]
    a, b = slopes[:2]
    proposed = float(np.clip((a + b) / 2, -0.30, 0.30))
    errors = [[float(_scatter(row)), float(_scatter(row - proposed * x))] for row in logs[2:]]
    info = {
        "strip_slopes_ev": slopes,
        "proposed_end_to_end_ev": proposed,
        "heldout_spread_ev_before_after": errors,
    }
    if a * b <= 0 or abs(a - b) > 0.04 + 0.35 * abs((a + b) / 2):
        return 0.0, {**info, "decision": "opposite_sides_disagree"}
    if abs(proposed) < 0.08:
        return 0.0, {**info, "decision": "small_reference_gradient"}
    if any(after >= 0.9 * before for before, after in errors):
        return 0.0, {**info, "decision": "heldout_reference_did_not_improve"}
    return proposed, {**info, "decision": "applied"}


def correct_relative_shading(image, quad, panel):
    """Transfer only a supported long-axis luminance gradient, anchored at the face center."""
    height, width = panel.shape[:2]
    horizontal = width >= height
    samples, polygons = _surround_samples(image, quad, horizontal)
    info = {
        "reference_polygons_px": polygons,
        "axis": "u" if horizontal else "v",
        "source": "estimated",
        "cross_light_validation": False,
    }
    if samples is None:
        return panel, {**info, "decision": "reference_outside_photo", "applied_end_to_end_ev": 0.0}
    slope, result = _estimate(samples)
    info.update(result, applied_end_to_end_ev=slope, strip_linear_luma=samples.tolist())
    if slope == 0:
        return panel, info
    gain = 2.0 ** (-slope * np.linspace(-0.5, 0.5, width if horizontal else height))
    gain = gain[None, :, None] if horizontal else gain[:, None, None]
    linear = _linear(panel.astype(float) / 255)
    ceiling = 1 / np.maximum(linear.max(axis=2, keepdims=True), 1e-12)
    info["gain_limited_texels"] = int(np.sum(gain > ceiling))
    corrected = linear * np.minimum(gain, ceiling)
    return np.rint(255 * np.clip(_encoded(corrected), 0, 1)).astype(np.uint8), info


def _ink_sample(panel, rect):
    import cv2

    uv = np.asarray(rect, float)
    if (
        uv.shape != (4,)
        or not np.isfinite(uv).all()
        or np.any(uv < 0)
        or np.any(uv > 1)
        or np.any(uv[2:] <= uv[:2])
    ):
        raise ValueError("neutral ink regions need normalized [u0,v0,u1,v1] coordinates")
    h, w = panel.shape[:2]
    x0, y0, x1, y1 = np.rint(uv * [w, h, w, h]).astype(int)
    patch = panel[y0:y1, x0:x1]
    if min(patch.shape[:2]) < 3:
        return None, 0
    low, high = patch.min(axis=2), patch.max(axis=2)
    usable = (low >= 128) & (high < 250) & (high - low <= 55)
    interior = cv2.erode(
        usable.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    count = int(interior.sum())
    if count < 18:
        return None, count
    return _linear(np.median(patch[interior], axis=0) / 255), count


def correct_ink_cast(panel, rectangles):
    """Fit one assumed neutral print region and check the estimate on at least two others."""
    if len(rectangles) < 3:
        raise ValueError("supply one neutral ink fit region and at least two review regions")
    bounds = [np.asarray(r, float) for r in rectangles]
    samples, counts = zip(*(_ink_sample(panel, r) for r in bounds), strict=True)
    for i, a in enumerate(bounds):
        for b in bounds[:i]:
            if np.all(np.maximum(a[:2], b[:2]) < np.minimum(a[2:], b[2:])):
                raise ValueError("neutral ink fit and review regions must be disjoint")
    info = {
        "applied": False,
        "assumption": "annotated white print is neutral",
        "regions_uv": rectangles,
        "usable_pixels_per_region": list(counts),
    }
    if any(p is None for p in samples):
        return panel, {**info, "decision": "insufficient_unclipped_ink"}
    ref = samples[0]
    gain_ev = np.log2((ref @ [0.0722, 0.7152, 0.2126]) / ref)
    gains = 2 ** (gain_ev * min(1.0, 0.20 / max(1e-12, float(np.abs(gain_ev).max()))))
    errors = [[float(np.ptp(np.log2(p))), float(np.ptp(np.log2(p * gains)))] for p in samples[1:]]
    info.update(proposed_gains_rgb=gains[::-1].tolist(), heldout_chroma_spread_ev=errors)
    if float(np.ptp(gain_ev)) < 0.04:
        return panel, {**info, "decision": "small_ink_cast"}
    if any(after >= before * 0.8 for before, after in errors):
        return panel, {**info, "decision": "heldout_inks_disagree"}
    corrected = _linear(panel.astype(float) / 255) * gains
    peak = corrected.max(axis=2, keepdims=True)
    info.update(applied=True, decision="applied", gain_limited_texels=int(np.sum(peak > 1)))
    corrected /= np.maximum(1, peak)
    return np.rint(255 * _encoded(corrected)).astype(np.uint8), info


def estimate_panel_material(photo, image, quad, transform, size, options):
    """Prepare an sRGB texture and a source-specific receipt without synthesizing any print."""
    import cv2

    if not isinstance(options, dict) or options.keys() - {"adjacent_surface", "neutral_ink_uv"}:
        raise ValueError("jpeg_material accepts adjacent_surface and neutral_ink_uv")
    adjacent = options.get("adjacent_surface", False)
    if not isinstance(adjacent, bool):
        raise ValueError("adjacent_surface must be a boolean")
    managed, color = read_srgb_jpeg(photo, image)
    panel = cv2.warpPerspective(managed, transform, size)
    result = {
        "source": "estimated",
        "color_management": color,
        "cross_light_validation": False,
        "specular_separation": "unresolved_single_view",
    }
    if adjacent:
        panel, result["relative_shading"] = correct_relative_shading(managed, quad, panel)
    if "neutral_ink_uv" in options:
        panel, result["white_balance"] = correct_ink_cast(panel, options["neutral_ink_uv"])
    return panel, result
