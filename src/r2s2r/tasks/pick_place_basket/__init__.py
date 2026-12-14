"""Task `pick_place_basket`: single-object pick-and-place into a basket.

See README.md in this directory for what belongs here.
"""


# Shared with offline importers, which run without Isaac Lab.
def _skus(*numbers: int) -> tuple[str, ...]:
    return tuple(f"Capture_RI_{number:03d}" for number in numbers)


TRAIN_SMALL_SKUS = _skus(3, 6, 8, 9, 20, 23)
TRAIN_SKUS = TRAIN_SMALL_SKUS + _skus(1, 2, 4, 5, 11, 12, 14, 15, 17, 18, 19, 21, 24, 25, 26, 27)
OBJECT_OOD_SKUS = (
    "Capture_RI_010",
    "Capture_RI_016",
    "RT-0013562610013",
    "RT-0030772094037",
    "RT-5028420009484",
    "RT-5028420009590",
    "RT-8413626010247",
    "YH03-coconut-palm",
    "YH2-W-087",
    "YH2-W-090",
)
