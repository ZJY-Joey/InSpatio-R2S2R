"""Compare an exported handle against its baseline under the same photographic observations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from r2s2r.real2sim.importers.station_rig import sha256_file


def exterior_iou(observed, expected):
    """Fill through-holes before comparing the outer silhouette."""
    import cv2

    contours, _ = cv2.findContours(
        observed.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled = np.zeros_like(expected, dtype=np.uint8)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return float((filled & expected).sum() / max(1, (filled | expected).sum()))


def label_sensitivity(before, after, reference, tolerance):
    """Score both renders against the same shifted, eroded and dilated reference masks."""
    import cv2

    step = int(np.ceil(tolerance))
    y, x = np.where(before | after | reference)
    crop = np.s_[
        max(0, y.min() - step - 1) : y.max() + step + 2,
        max(0, x.min() - step - 1) : x.max() + step + 2,
    ]
    before, after, reference = before[crop], after[crop], reference[crop].astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * step + 1, 2 * step + 1))
    labels = {
        "original": reference,
        "eroded": cv2.erode(reference, kernel),
        "dilated": cv2.dilate(reference, kernel),
    }
    for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
        labels[f"shift_{dx}_{dy}"] = cv2.warpAffine(
            reference, np.float32([[1, 0, dx], [0, 1, dy]]), reference.shape[::-1]
        )
    scores = {}
    for key, mask in labels.items():
        if not mask.any():
            raise ValueError("annotation uncertainty removes the entire reference")
        old = float((before & mask).sum() / (before | mask).sum())
        new = float((after & mask).sum() / (after | mask).sum())
        scores[key] = {"baseline_iou": old, "candidate_iou": new, "gain": new - old}
    return scores


def compare_handles(baseline: Path, candidate: dict, directory: Path, checks: dict) -> dict:
    """Compare paired native receipts and their actual PNGs; unrelated station checks stay separate."""
    import cv2

    old = json.loads(baseline.read_text())
    if not checks or old.get("aperture_protocol_sha256") != candidate["aperture_protocol_sha256"]:
        raise ValueError(
            "paired handle review requires identical annotations, cameras, placement and scale"
        )
    results, exterior_losses = [], {}
    for view, rows in candidate["photo_metrics"].items():
        for name in {key[1] for key in checks}:
            exterior_losses[f"{view}/{name}"] = (
                old["photo_metrics"][view][name]["exterior_iou"] - rows[name]["exterior_iou"]
            )
    for (view, name, feature), (_, tolerance, _) in checks.items():
        stem = f"{view}-{name}-{feature}"
        masks = []
        for folder, report in ((baseline.parent, old), (directory, candidate)):
            path = folder / f"{stem}-render.png"
            values = report["photo_metrics"][view][name]["apertures"][feature]
            if sha256_file(path) != values["render_mask_sha256"]:
                raise ValueError("aperture render mask digest mismatch")
            masks.append(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) != 0)
        ref = directory / f"{stem}-phone.png"
        if sha256_file(ref) != sha256_file(baseline.parent / ref.name):
            raise ValueError("paired reference masks differ")
        scores = label_sensitivity(
            *masks, cv2.imread(str(ref), cv2.IMREAD_GRAYSCALE) != 0, tolerance
        )
        results.append(
            {
                "view": view,
                "asset": name,
                "feature": feature,
                "label_perturbations": scores,
                "improved": all(v["gain"] > 0 for v in scores.values()),
            }
        )
    return {
        "baseline_receipt_sha256": sha256_file(baseline),
        "openings": results,
        "exterior_iou_losses": exterior_losses,
        "max_allowed_exterior_iou_loss": 0.001,
        "passed": all(row["improved"] for row in results)
        and max(exterior_losses.values()) <= 0.001,
    }
